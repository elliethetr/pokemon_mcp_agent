"""
Pokemon MCP Server
Exposes Pokemon data through the Model Context Protocol using PokeAPI.

Run as HTTP/REST server:
    python pokemon_mcp_server.py

"""

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastmcp import FastMCP

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

POKEAPI_BASE_URL = "https://pokeapi.co/api/v2"
REQUEST_TIMEOUT = 10.0

# Shared HTTP client — one instance reused across all requests

_http_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
    return _http_client


async def close_http_client() -> None:
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()


# Core data-fetching helpers
# These raise plain ValueError/RuntimeError — no FastAPI concerns here.

async def _fetch(endpoint: str) -> dict[str, Any]:
    """Fetch a PokeAPI endpoint and return the parsed JSON."""
    url = f"{POKEAPI_BASE_URL}/{endpoint}"
    try:
        response = await get_http_client().get(url)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise ValueError(f"PokeAPI returned {status} for '{endpoint}'") from exc
    except httpx.TimeoutException:
        raise RuntimeError(f"Request timed out fetching '{endpoint}'")
    except Exception as exc:
        raise RuntimeError(f"Unexpected error fetching '{endpoint}': {exc}") from exc


async def _get_pokemon(name_or_id: str) -> dict[str, Any]:
    return await _fetch(f"pokemon/{name_or_id.lower().strip()}")


async def _get_species(name_or_id: str) -> dict[str, Any]:
    return await _fetch(f"pokemon-species/{name_or_id.lower().strip()}")


async def _get_type(name_or_id: str) -> dict[str, Any]:
    return await _fetch(f"type/{name_or_id.lower().strip()}")


async def _get_ability(name_or_id: str) -> dict[str, Any]:
    return await _fetch(f"ability/{name_or_id.lower().strip()}")


async def _list_pokemon(limit: int = 20, offset: int = 0) -> dict[str, Any]:
    limit = max(1, min(limit, 200))  # cap at 200; callers should paginate
    return await _fetch(f"pokemon?limit={limit}&offset={offset}")


async def _search_by_type(type_name: str) -> dict[str, Any]:
    """Return the list of Pokemon that have a given type."""
    data = await _get_type(type_name)
    # PokeAPI embeds the full pokemon list inside the type resource
    return {
        "type": data["name"],
        "pokemon_count": len(data.get("pokemon", [])),
        "pokemon": [entry["pokemon"]["name"] for entry in data.get("pokemon", [])],
    }


# MCP tool definitions (fastmcp decorator style)

mcp = FastMCP("pokemon-mcp-server")


@mcp.tool()
async def get_pokemon(pokemon_name_or_id: str) -> dict[str, Any]:
    """
    Get detailed information about a specific Pokemon.
    Includes types, base stats, abilities, height, and weight.

    Args:
        pokemon_name_or_id: Pokemon name (e.g. 'pikachu') or Pokedex number (e.g. '25').
    """
    return await _get_pokemon(pokemon_name_or_id)


@mcp.tool()
async def get_pokemon_species(pokemon_name_or_id: str) -> dict[str, Any]:
    """
    Get species-level data for a Pokemon: Pokedex flavor text, habitat,
    whether it is legendary or mythical, and its generation.

    Args:
        pokemon_name_or_id: Pokemon name or Pokedex number.
    """
    return await _get_species(pokemon_name_or_id)


@mcp.tool()
async def get_type(type_name_or_id: str) -> dict[str, Any]:
    """
    Get type data including damage relations (what the type is
    strong/weak/immune against and from).

    Args:
        type_name_or_id: Type name (e.g. 'fire') or numeric ID.
    """
    return await _get_type(type_name_or_id)


@mcp.tool()
async def get_ability(ability_name_or_id: str) -> dict[str, Any]:
    """
    Get information about a Pokemon ability including its in-game effect.

    Args:
        ability_name_or_id: Ability name (e.g. 'intimidate') or numeric ID.
    """
    return await _get_ability(ability_name_or_id)


@mcp.tool()
async def list_pokemon(limit: int = 20, offset: int = 0) -> dict[str, Any]:
    """
    List Pokemon names with pagination.

    Args:
        limit:  Number of results to return (1–200, default 20).
        offset: Number of results to skip for pagination (default 0).
    """
    return await _list_pokemon(limit, offset)


@mcp.tool()
async def search_pokemon_by_type(type_name: str) -> dict[str, Any]:
    """
    Find all Pokemon that have a given type.

    Args:
        type_name: Type name, e.g. 'electric', 'dragon', 'ghost'.
    """
    return await _search_by_type(type_name)


# FastAPI REST layer
# Gives the AI agent (and developers) a straightforward HTTP interface.
# Internally it delegates to the same helpers used by the MCP tools above.

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the shared client on startup
    get_http_client()
    logger.info("Pokemon MCP Server ready")
    yield
    await close_http_client()
    logger.info("Pokemon MCP Server shut down")


rest_app = FastAPI(title="Pokemon MCP Server", version="1.0.0", lifespan=lifespan)


@rest_app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@rest_app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@rest_app.get("/health")
async def health():
    return {"status": "ok"}


@rest_app.get("/pokemon/{name_or_id}", summary="Get Pokemon details")
async def get_pokemon_endpoint(name_or_id: str):
    return await _get_pokemon(name_or_id)


@rest_app.get("/species/{name_or_id}", summary="Get Pokemon species info")
async def get_species_endpoint(name_or_id: str):
    return await _get_species(name_or_id)


@rest_app.get("/type/{name_or_id}", summary="Get type info and damage relations")
async def get_type_endpoint(name_or_id: str):
    return await _get_type(name_or_id)


@rest_app.get("/ability/{name_or_id}", summary="Get ability details")
async def get_ability_endpoint(name_or_id: str):
    return await _get_ability(name_or_id)


@rest_app.get("/pokemon", summary="List Pokemon (paginated)")
async def list_pokemon_endpoint(limit: int = 20, offset: int = 0):
    return await _list_pokemon(limit, offset)


@rest_app.get("/search/type/{type_name}", summary="Search Pokemon by type")
async def search_by_type_endpoint(type_name: str):
    return await _search_by_type(type_name)


@rest_app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Pokemon MCP Server",
        "mcp_tools": [t.name for t in mcp._tool_manager.list_tools()],
        "rest_docs": "/docs",
    }


# Entrypoint

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mcp":
        # Stdio transport — for use with MCP hosts like Claude Desktop
        mcp.run()
    else:
        # HTTP REST server — for use by the AI agent and local development
        uvicorn.run(rest_app, host="0.0.0.0", port=8001, log_level="info")
