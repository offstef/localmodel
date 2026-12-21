# localmodel

Run open language models on your own machine. Pick a model from a curated list, download it once, then use it offline from the terminal or through an OpenAI-compatible API.

- **Runtime:** llama.cpp (GGUF models), via `llama-cpp-python`
- **Platforms (v0.1):** Linux, macOS, Windows, with Python 3.10+
- **License:** Apache-2.0
- **Models:** only models whose license allows commercial use are listed.

## Quick start

```bash
uv sync --extra dev
uv run localmodel recommend          # what fits this machine
uv run localmodel pull qwen2.5-1.5b-instruct   # needs internet once
uv run localmodel run qwen2.5-1.5b-instruct    # chat in the terminal, fully offline
uv run localmodel serve --port 8000  # OpenAI-compatible API
```

Use it from any OpenAI client:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-1.5b-instruct","messages":[{"role":"user","content":"Hi"}]}'
```

Models are stored in `~/.localmodel/models` (override with `LOCALMODEL_HOME`).

## Scope

In:
- Curated GGUF LLMs, downloaded from Hugging Face
- Terminal chat, and an OpenAI-compatible `/v1/models` and `/v1/chat/completions` (with streaming)

Not yet:
- Native desktop app (Tauri), planned next on top of the same Python core
- Mobile (iOS and Android). It needs a native core, because Python can't run inside a mobile app.
- `/v1/embeddings`, audio, and image endpoints
- Models outside the curated list. The app doesn't promise that any Hugging Face model works.

## Design

```
cli.py ──┐
         ├── runner.py  (llama-cpp-python: load GGUF, chat, stream)
server.py┘
            store.py     (download via huggingface_hub, local file layout)
            registry.py  (models.json: id, repo, file, license, RAM needs)
```

Network use is limited to `pull`. `run` and `serve` never call out.

## Status

Early (v0.1). Verified so far on macOS:
- `pull`, `run` (terminal chat), `serve` (`/v1/models`, `/v1/chat/completions`), and `recommend` all work end to end with `qwen2.5-0.5b-instruct`.
- All four curated repos and GGUF filenames exist on Hugging Face, and each reports a commercial-friendly license. The three larger models have not been pulled and chatted with yet.
- Not yet tested on Linux or Windows, or with streaming through an external client.
