# local-llm-server

Local LLM inference server with an OpenAI-compatible API and a mock model for offline testing.

> Pilot project — mock model, no GPU or model download required to run the tests.

## Endpoints

| Endpoint | Description |
| --- | --- |
| `GET /v1/models` | List available models |
| `POST /v1/chat/completions` | Generate a chat completion |

## Install

```bash
pip install -e .
```

## Run the server

```bash
python -m local_llm_server.server
# or
uvicorn local_llm_server.server:app --port 8000
```

Then:
```bash
curl http://127.0.0.1:8000/v1/models
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mock-model","messages":[{"role":"user","content":"Hi"}]}'
```

## Run tests

```bash
pip install pytest fastapi httpx
pytest
```

## Roadmap

- Real backend: llama.cpp / ctransformers / vLLM
- Model loading from Hugging Face Hub
- Streaming responses (SSE)
- Token counting and batching
- API key auth and rate limiting
