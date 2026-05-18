# Pokemon MCP Server and AI Agent

A Pokemon data system combining an MCP server with a conversational AI agent that uses tool-calling to retrieve accurate data.

## Overview

- **Pokemon MCP Server** (Port 8001) - Exposes Pokemon data via REST API and MCP protocol
- **Pokemon AI Agent** (Port 8002) - Conversational agent with agentic tool-calling loop using Ollama (llama3.2)

## Architecture

```
┌─────────────────────────┐    HTTP    ┌──────────────────┐    HTTP    ┌─────────────┐
│   Pokemon AI Agent      │ ◄──────────► │   MCP Server     │ ◄──────────► │  PokeAPI    │
│   (Port 8002)           │             │   (Port 8001)    │             │             │
│  - Agentic Loop         │             │  - REST API      │             │             │
│  - Thread Memory        │             │  - MCP Tools     │             │             │
│  - Ollama (llama3.2)    │             │  - FastAPI       │             │             │
└─────────────────────────┘             └──────────────────┘             └─────────────┘
```

## Key Features

### MCP Server
- 6 data retrieval tools: `get_pokemon`, `get_pokemon_species`, `get_type`, `get_ability`, `list_pokemon`, `search_pokemon_by_type`
- REST API and MCP stdio transport modes
- Proper error handling and health checks

### AI Agent  
- **Agentic Loop**: Tool evaluation → execution → LLM response (max 5 rounds)
- **Conversation Memory**: Thread-based persistent context
- **Data Summarization**: ~95% reduction in token usage
- **REST + WebSocket**: Multiple interface options
- **Thread Management**: Create, list, retrieve, delete

## Quick Start

### Setup

```bash
# 1. Install Ollama from https://ollama.com/download
# Then pull the model:
ollama pull llama3.2

# 2. Install dependencies
pip install -r requirements.txt
```

### Run

```bash
# Terminal 1: Ollama
ollama serve

# Terminal 2: MCP Server
python pokemon_mcp_server.py

# Terminal 3: AI Agent
python pokemon_ai_agent.py
```

### Test

**Option 1: Interactive**
- Open `http://localhost:8002/docs` in your browser
- Click "Try it out" on `/conversation` endpoint
- Type your message and tread id, and send

**Option 2: Command Line**
```powershell
$body = @{message = "Tell me about Pikachu"; thread_id = "test-1"} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8002/conversation" -Method Post `
  -ContentType "application/json" -Body $body
```

**Option 3: Command Line (Bash)**
```bash
curl http://localhost:8002/health
curl http://localhost:8002/threads
```

## API Endpoints

### MCP Server (Port 8001)
| Endpoint | Description |
|----------|-------------|
| `GET /pokemon/{name_or_id}` | Get Pokemon details |
| `GET /species/{name_or_id}` | Get species info |
| `GET /type/{name_or_id}` | Get type damage relations |
| `GET /ability/{name_or_id}` | Get ability effects |
| `GET /pokemon` | List Pokemon (paginated) |
| `GET /search/type/{type_name}` | Find Pokemon by type |
| `GET /health` | Health check |
| `GET /docs` | Interactive API docs |

### AI Agent (Port 8002)
| Endpoint | Description |
|----------|-------------|
| `POST /conversation` | Send message, get response |
| `GET /threads` | List all threads |
| `GET /threads/{id}` | Get thread history |
| `DELETE /threads/{id}` | Delete thread |
| `WS /ws/{id}` | WebSocket conversation |
| `GET /health` | Health check |
| `GET /docs` | Interactive API docs |

**Request Format:**
```json
{
  "message": "Tell me about Charizard",
  "thread_id": "optional-id"
}
```

**Response:**
```json
{
  "response": "Charizard is a Fire/Flying type Pokemon...",
  "thread_id": "optional-id",
  "message_count": 4
}
```

## How It Works

1. User sends message via REST or WebSocket
2. Agent evaluates if Pokemon data lookup is needed
3. Calls MCP server endpoints if needed
4. Summarizes responses (~95% size reduction) for token efficiency
5. LLM generates response with context
6. Repeats up to 5 rounds for complex queries

**Memory:** Thread-based persistent context. Each thread stores full message history and last 10 turns are sent to LLM.

## Project Structure

```
.
├── pokemon_mcp_server.py    # MCP server (REST + stdio modes)
├── pokemon_ai_agent.py      # AI agent with agentic loop
├── requirements.txt         # Dependencies
└── README.md
```

## Implementation Details

- **HTTP Client**: Singleton `httpx.AsyncClient` for connection pooling
- **Data Optimization**: Summarizes PokeAPI responses before LLM processing
- **Error Handling**: ValueError → 404, RuntimeError → 502
- **Tool Limit**: MAX_TOOL_ROUNDS = 5 prevents infinite loops
- **Memory**: In-memory thread storage (replace with DB for production)

## MCP Server Modes

```bash
python pokemon_mcp_server.py        # REST/HTTP (default)
python pokemon_mcp_server.py mcp    # Stdio transport (Claude Desktop)
```

## Production Deployment

### Required Changes
- **Database**: Replace in-memory `_threads` dict with PostgreSQL/MongoDB
- **Authentication**: Add API key validation
- **Rate Limiting**: Implement per-user/IP limits
- **Security**: Use HTTPS/TLS, input validation

### Configuration
```bash
MCP_SERVER_BASE="http://localhost:8001"    # MCP server URL
OLLAMA_MODEL="llama3.2"                    # LLM to use
AI_AGENT_PORT="8002"                       # Agent port
MCP_SERVER_PORT="8001"                     # Server port
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| MCP server unreachable | Check `python pokemon_mcp_server.py` is running on port 8001 |
| Ollama not found | Download from https://ollama.com/download, restart terminal |
| Model not found | Run `ollama pull llama3.2` |
| Agent hangs | Ensure `ollama serve` running, check RAM usage |
| PowerShell curl errors | Use `Invoke-RestMethod` instead of curl |

## License

MIT
