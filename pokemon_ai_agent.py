"""
Pokemon AI Agent
Conversational agent backed by Ollama (llama3.2) with a proper tool-calling loop.
The agent calls the Pokemon MCP Server's REST API to retrieve live data.

Start the MCP server first:
    python pokemon_mcp_server.py          # port 8001

Then start this agent:
    python pokemon_ai_agent.py            # port 8002
"""

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

import httpx
import ollama
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MCP_SERVER_BASE = "http://localhost:8001"
OLLAMA_MODEL = "llama3.2"

# HTTP client for MCP server calls

_http_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(base_url=MCP_SERVER_BASE, timeout=15.0)
    return _http_client


# Tool definitions exposed to the LLM
# These must mirror what the MCP server actually provides.

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_pokemon",
            "description": (
                "Retrieve base stats, types, abilities, height, and weight for a Pokemon."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pokemon_name_or_id": {
                        "type": "string",
                        "description": "Pokemon name (e.g. 'pikachu') or Pokedex number ('25').",
                    }
                },
                "required": ["pokemon_name_or_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_pokemon_species",
            "description": (
                "Retrieve Pokedex flavor text, habitat, generation, "
                "and legendary/mythical status for a Pokemon."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pokemon_name_or_id": {
                        "type": "string",
                        "description": "Pokemon name or Pokedex number.",
                    }
                },
                "required": ["pokemon_name_or_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_type",
            "description": (
                "Get damage relations for a type — what it is strong/weak/immune against."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type_name_or_id": {
                        "type": "string",
                        "description": "Type name (e.g. 'fire', 'water') or numeric ID.",
                    }
                },
                "required": ["type_name_or_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ability",
            "description": "Get the in-game description and effect of a Pokemon ability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ability_name_or_id": {
                        "type": "string",
                        "description": "Ability name (e.g. 'intimidate') or numeric ID.",
                    }
                },
                "required": ["ability_name_or_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pokemon_by_type",
            "description": "List all Pokemon that have a given type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "type_name": {
                        "type": "string",
                        "description": "Type name, e.g. 'electric', 'dragon'.",
                    }
                },
                "required": ["type_name"],
            },
        },
    },
]

# MCP Server REST client
#
# The agent speaks to the MCP server over HTTP rather than the MCP stdio
# protocol. This is intentional: stdio transport is designed for
# host-to-server IPC (e.g. Claude Desktop ↔ a local server), not for
# service-to-service calls inside a running application. The MCP server
# exposes the same data through its REST layer, so calling that is the
# correct pattern here.


async def call_mcp_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a tool call to the MCP server's REST API."""
    client = get_http_client()
    route_map = {
        "get_pokemon": "/pokemon/{pokemon_name_or_id}",
        "get_pokemon_species": "/species/{pokemon_name_or_id}",
        "get_type": "/type/{type_name_or_id}",
        "get_ability": "/ability/{ability_name_or_id}",
        "search_pokemon_by_type": "/search/type/{type_name}",
    }

    template = route_map.get(name)
    if template is None:
        return {"error": f"Unknown tool: {name}"}

    path = template
    for key, value in arguments.items():
        path = path.replace(f"{{{key}}}", str(value))

    try:
        resp = await client.get(path)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as exc:
        return {"error": f"MCP server returned {exc.response.status_code} for '{path}'"}
    except Exception as exc:
        return {"error": str(exc)}


def _summarize_pokemon(data: dict) -> dict:
    """
    Strip the raw PokeAPI Pokemon payload down to what the LLM actually needs.
    The full payload can exceed 200 KB (moves, sprites, version-specific data).
    """
    return {
        "id": data.get("id"),
        "name": data.get("name"),
        "height_dm": data.get("height"),   # decimetres
        "weight_hg": data.get("weight"),   # hectograms
        "types": [t["type"]["name"] for t in data.get("types", [])],
        "abilities": [
            {"name": a["ability"]["name"], "hidden": a["is_hidden"]}
            for a in data.get("abilities", [])
        ],
        "base_stats": {
            s["stat"]["name"]: s["base_stat"] for s in data.get("stats", [])
        },
    }


def _summarize_species(data: dict) -> dict:
    # Keep only the first English flavor text entry — the full list has one per
    # game version and can be very long.
    english_entries = [
        e["flavor_text"].replace("\n", " ").replace("\f", " ")
        for e in data.get("flavor_text_entries", [])
        if e.get("language", {}).get("name") == "en"
    ]
    return {
        "name": data.get("name"),
        "generation": data.get("generation", {}).get("name"),
        "habitat": (data.get("habitat") or {}).get("name"),
        "is_legendary": data.get("is_legendary"),
        "is_mythical": data.get("is_mythical"),
        "flavor_text": english_entries[0] if english_entries else None,
    }


def _summarize_type(data: dict) -> dict:
    dr = data.get("damage_relations", {})
    return {
        "name": data.get("name"),
        "damage_relations": {
            "double_damage_to": [t["name"] for t in dr.get("double_damage_to", [])],
            "half_damage_to": [t["name"] for t in dr.get("half_damage_to", [])],
            "no_damage_to": [t["name"] for t in dr.get("no_damage_to", [])],
            "double_damage_from": [t["name"] for t in dr.get("double_damage_from", [])],
            "half_damage_from": [t["name"] for t in dr.get("half_damage_from", [])],
            "no_damage_from": [t["name"] for t in dr.get("no_damage_from", [])],
        },
    }


def _summarize_ability(data: dict) -> dict:
    en_effects = [
        e for e in data.get("effect_entries", [])
        if e.get("language", {}).get("name") == "en"
    ]
    return {
        "name": data.get("name"),
        "effect": en_effects[0]["effect"] if en_effects else None,
        "short_effect": en_effects[0]["short_effect"] if en_effects else None,
    }


def summarize_tool_result(tool_name: str, result: dict) -> dict:
    """Reduce verbose PokeAPI payloads before sending to the LLM."""
    if "error" in result:
        return result
    summarizers = {
        "get_pokemon": _summarize_pokemon,
        "get_pokemon_species": _summarize_species,
        "get_type": _summarize_type,
        "get_ability": _summarize_ability,
    }
    fn = summarizers.get(tool_name)
    return fn(result) if fn else result


# Conversation memory

class Message:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content
        self.timestamp = datetime.utcnow()


class Thread:
    def __init__(self, thread_id: str):
        self.thread_id = thread_id
        self.created_at = datetime.utcnow()
        self.updated_at = datetime.utcnow()
        # ollama-format message history: list of {"role": ..., "content": ...}
        self.history: list[dict] = []
        # Human-readable log (role + content only)
        self.messages: list[Message] = []

    def add_user(self, text: str):
        self.history.append({"role": "user", "content": text})
        self.messages.append(Message("user", text))
        self.updated_at = datetime.utcnow()

    def add_assistant(self, text: str):
        self.history.append({"role": "assistant", "content": text})
        self.messages.append(Message("assistant", text))
        self.updated_at = datetime.utcnow()

    def add_tool_result(self, tool_name: str, result: str):
        """Inject a tool result so the model can see what the tool returned."""
        self.history.append({"role": "tool", "content": result, "name": tool_name})

    def recent_history(self, max_turns: int = 10) -> list[dict]:
        """Return the system prompt plus up to max_turns of recent messages."""
        system = {
            "role": "system",
            "content": (
                "You are an enthusiastic, knowledgeable Pokemon assistant. "
                "Use the available tools to look up accurate data before answering. "
                "Be conversational and friendly. When you don't know something, say so."
            ),
        }
        # Keep the full history for tool messages (they must stay paired with calls),
        # but limit total turns to avoid ballooning context.
        cutoff = max(0, len(self.history) - max_turns * 2)
        return [system] + self.history[cutoff:]


# In-memory store — replace with a DB for production
_threads: dict[str, Thread] = {}


def get_or_create_thread(thread_id: str | None) -> Thread:
    tid = thread_id or str(uuid.uuid4())
    if tid not in _threads:
        _threads[tid] = Thread(tid)
    return _threads[tid]


# Agentic tool-calling loop

MAX_TOOL_ROUNDS = 5  # prevent runaway loops if the model keeps requesting tools


async def run_agent(thread: Thread, user_message: str) -> str:
    """
    Core agentic loop:
      1. Add the user message.
      2. Ask the LLM (with tools available).
      3. If the model requests tool calls, execute them and feed results back.
      4. Repeat until the model produces a plain text response or we hit the limit.
    """
    thread.add_user(user_message)

    for _ in range(MAX_TOOL_ROUNDS):
        messages = thread.recent_history()

        # ollama.chat is synchronous — wrap it to avoid blocking the event loop
        response = await asyncio.to_thread(
            ollama.chat,
            model=OLLAMA_MODEL,
            messages=messages,
            tools=TOOLS,
        )

        msg = response.message

        if not msg.tool_calls:
            # Model produced a final answer
            reply = msg.content or ""
            thread.add_assistant(reply)
            return reply

        # Process tool calls the model requested
        # Append the assistant's (tool-calling) message first
        thread.history.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
            {"function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ]})

        for tool_call in msg.tool_calls:
            name = tool_call.function.name
            args = tool_call.function.arguments

            logger.info("Tool call: %s(%s)", name, args)
            raw_result = await call_mcp_tool(name, args)
            summarized = summarize_tool_result(name, raw_result)
            result_str = json.dumps(summarized, ensure_ascii=False)

            logger.info("Tool result (%s): %s chars", name, len(result_str))
            thread.add_tool_result(name, result_str)

    # Fallback if we exhausted tool rounds without a text response
    fallback = "I gathered the data but ran into trouble formulating a response. Please try rephrasing your question."
    thread.add_assistant(fallback)
    return fallback


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_http_client()
    logger.info("Pokemon AI Agent ready")
    yield
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
    logger.info("Pokemon AI Agent shut down")


app = FastAPI(title="Pokemon AI Agent", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response models ---


class ConversationRequest(BaseModel):
    message: str = Field(..., min_length=1)
    thread_id: str | None = None


class ConversationResponse(BaseModel):
    response: str
    thread_id: str
    message_count: int


# Endpoints


@app.post("/conversation", response_model=ConversationResponse)
async def conversation(req: ConversationRequest):
    thread = get_or_create_thread(req.thread_id)
    try:
        reply = await run_agent(thread, req.message)
    except Exception as exc:
        logger.exception("Agent error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ConversationResponse(
        response=reply,
        thread_id=thread.thread_id,
        message_count=len(thread.messages),
    )


@app.get("/threads")
async def list_threads():
    threads = sorted(_threads.values(), key=lambda t: t.updated_at, reverse=True)
    return {
        "threads": [
            {
                "thread_id": t.thread_id,
                "created_at": t.created_at.isoformat(),
                "updated_at": t.updated_at.isoformat(),
                "message_count": len(t.messages),
            }
            for t in threads
        ],
        "total": len(threads),
    }


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str):
    thread = _threads.get(thread_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {
        "thread_id": thread.thread_id,
        "created_at": thread.created_at.isoformat(),
        "updated_at": thread.updated_at.isoformat(),
        "messages": [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp.isoformat()}
            for m in thread.messages
        ],
    }


@app.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str):
    if thread_id not in _threads:
        raise HTTPException(status_code=404, detail="Thread not found")
    del _threads[thread_id]
    return {"deleted": thread_id}


@app.websocket("/ws/{thread_id}")
async def ws_endpoint(websocket: WebSocket, thread_id: str):
    await websocket.accept()
    thread = get_or_create_thread(thread_id)
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            message = payload.get("message", "")
            if not message:
                continue
            reply = await run_agent(thread, message)
            await websocket.send_text(
                json.dumps(
                    {
                        "response": reply,
                        "thread_id": thread.thread_id,
                        "message_count": len(thread.messages),
                    }
                )
            )
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: %s", thread_id)
    except Exception as exc:
        logger.exception("WebSocket error")
        await websocket.send_text(json.dumps({"error": str(exc)}))


@app.get("/health")
async def health():
    client = get_http_client()
    try:
        resp = await client.get("/health", timeout=3.0)
        mcp_ok = resp.status_code == 200
    except Exception:
        mcp_ok = False
    return {"status": "ok", "mcp_server": "reachable" if mcp_ok else "unreachable"}


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Pokemon AI Agent",
        "model": OLLAMA_MODEL,
        "endpoints": {
            "conversation": "POST /conversation",
            "threads": "GET /threads",
            "thread": "GET /threads/{id}",
            "delete_thread": "DELETE /threads/{id}",
            "websocket": "WS /ws/{thread_id}",
            "docs": "/docs",
        },
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002, log_level="info")
