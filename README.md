# opencode-openai-proxy

A lightweight Rust HTTP wrapper around the `opencode` CLI that exposes an OpenAI-compatible API (`/v1/models`, `/v1/chat/completions`, streaming & non-streaming) so you can use OpenCode directly from **n8n** (or any other OpenAI-compatible client).

## Features

- `GET /v1/models` (and `/models`) — lists your configured OpenCode models (cached for 60s)
- `POST /v1/chat/completions` (and `/chat/completions`) — supports both standard JSON responses and `stream: true` Server-Sent Events (SSE)
- `GET /health` — health check endpoint
- Optional Bearer token authentication (`--api-key` / `OPENCODE_PROXY_API_KEY`)
- Automatically runs `opencode run --format json --archived --auto` so automated n8n calls don't clutter your interactive sessions or hang on permission prompts

## Build & Run

```bash
cd opencode-openai-proxy
cargo build --release

# Run locally (default: 127.0.0.1:8080)
./target/release/opencode-openai-proxy

# Bind to all interfaces (needed if n8n runs in Docker) with an API key
./target/release/opencode-openai-proxy --host 0.0.0.0 --port 8080 --api-key my-secret-key
```

### Configuration Options

| Flag | Env Var | Default | Description |
| --- | --- | --- | --- |
| `--host` | `HOST` | `127.0.0.1` | Bind address (use `0.0.0.0` for Docker n8n) |
| `--port` | `PORT` | `8080` | Port to listen on |
| `--api-key` | `OPENCODE_PROXY_API_KEY` | *(none)* | If set, requires `Authorization: Bearer <key>` |
| `--opencode-bin` | `OPENCODE_BIN` | `opencode` | Path to the `opencode` binary |
| `--workdir` | `OPENCODE_WORKDIR` | *(none)* | Working directory for `opencode run` |
| `--agent` | `OPENCODE_AGENT` | *(none)* | Default OpenCode agent |
| `--server` | `OPENCODE_SERVER` | *(none)* | Connect to a running OpenCode server URL |
| `--auto-approve` | `OPENCODE_AUTO_APPROVE` | `true` | Pass `--auto` to `opencode run` |

## Connecting n8n

1. In n8n, create a new **OpenAI** credential:
   - **API Key**: your `--api-key` value (or any dummy string like `opencode` if no `--api-key` is set)
   - **Base URL**:
     - If n8n runs on the same host: `http://127.0.0.1:8080/v1`
     - If n8n runs in Docker: `http://host.docker.internal:8080/v1` (with `--host 0.0.0.0`)
2. In your **OpenAI Chat Model** or **OpenAI** node, pick any model from the dropdown (e.g. `opencode/big-pickle`, `claude-agent/sonnet`, etc.) or use `default` to use OpenCode's default model.
