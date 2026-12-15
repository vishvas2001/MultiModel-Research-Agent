# MultiModel Research Agent · Private-Pulse

A Python research assistant that answers questions from PDFs or web search and shows the passages behind each answer. It helps readers check a claim without searching an entire document or guessing which source the model used.

**Example** · “After how many days do travel claims expire?” → “Travel claims expire after 14 days.” [Demo policy, page 1](eval/demo-policy.pdf)

- **Traceable answers.** The model selects numbered passages. The server attaches the original text and page or URL, and abstains if the references are missing or invalid.
- **Persistent retrieval.** Duplicate uploads are detected by content. A single snapshot keeps vectors and page metadata consistent across restarts.
- **Observable routing.** The UI shows graph progress. The evaluation records retrieval, routing, answers and citations separately so a failed answer can be traced to a specific step.

> **Privacy** · Web fallback sends the full question to DDGS, including when a private PDF matches poorly. Use public demo material.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/), then start Ollama. From the repository root, run the following in PowerShell. The project pins Python 3.12. The demo uses local lexical retrieval and needs only one Ollama model.

```powershell
uv sync --locked
ollama list
# If qwen3:1.7b is missing, download it once
# ollama pull qwen3:1.7b
uv run --env-file .env.example uvicorn api.main:app --port 8000
```

In a second terminal at the repository root, start the UI.

```powershell
uv run --env-file .env.example streamlit run ui/app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501), upload `eval/demo-policy.pdf`, select **Index PDF** and try the example above. Ask “What is the Python programming language?” to exercise live search. [FastAPI docs](http://127.0.0.1:8000/docs) are available while the API runs.

### Configuration

Copy [.env.example](.env.example) to `.env` for custom settings and use `--env-file .env` in both commands. Restart after changes.

| Variable | Demo value | Purpose |
|---|---|---|
| `ANSWER_MODEL` | `qwen3:1.7b` | Installed Ollama model for JSON answers |
| `EMBED_MODEL` | `hashing-4096` | scikit-learn lexical encoder from the default uv dev group, or an installed Ollama embedding model |
| `PDF_DISTANCE_THRESHOLD` | `1.0` | Nearest squared L2 distance must be below this value for the PDF route |
| `RESEARCH_DATA` | `.demo-data` | Directory for extracted text, vectors and hashes |
| `RESEARCH_API` | `http://127.0.0.1:8000` | Backend address for Streamlit |

Without the example file, the backend defaults to `data/` and requires `qwen3-embedding:8b` for PDF retrieval. Use a fresh directory and re-upload documents when changing encoders. Keep your originals because the upload endpoint only persists extracted data.

## How a request works

```mermaid
flowchart LR
    UI[Streamlit] --> API[FastAPI]
    API -->|PDF| P[pypdf and encoder] --> I[(FAISS index)]
    API -->|Question| R[LangGraph router]
    I -->|Top 3 and distances| R
    R -->|Close match| D[PDF] --> C[Critic]
    R -->|Weak or absent| W[DDGS search]
    C -->|Empty text| W
    C -->|Text present| A[Responder]
    W --> A
    A -->|Ollama JSON| V[Validate IDs or abstain]
    V -->|SSE via API| UI
```

1. **Ingest.** pypdf extracts text page by page. Windows of 500 characters overlap by 50 to preserve context near boundaries. SHA-256 detects duplicate bytes. A file lock serializes updates and atomic replacement saves a NumPy snapshot without pickle.
2. **Retrieve and route.** FAISS `IndexFlatL2` ranks normalized vectors exactly. The nearest score determines the route. The critic checks only for nonempty PDF text. Web fallback replaces the context with up to five snippets.
3. **Answer.** LangChain sends the question and numbered passages to Ollama. Python checks one-based integer IDs, removes duplicates and resolves citations. Empty context bypasses generation. A valid reference can still support the wrong claim.
4. **Display.** FastAPI streams node updates and one validated answer. Streamlit retains conversation history for display. Each graph invocation uses only the current question.

| Directory | Responsibility |
|---|---|
| `api/` · `ui/` | FastAPI endpoints, Pydantic input validation and Streamlit client |
| `app/rag/` | PDF parsing, encoders, persistence and FAISS search |
| `app/graph/` · `app/nodes/` | Typed state, conditional transitions and response validation |
| `app/llm/` · `app/tools/` | Ollama client, evidence prompt and DDGS adapter |
| `test/` · `eval/` | pytest suite, labeled fixtures, scoring scripts and reports |

## API examples

**POST `/api/upload`** accepts multipart field `file` with a plain PDF filename, up to 20 MiB.

```powershell
curl.exe -F "file=@eval/demo-policy.pdf" http://127.0.0.1:8000/api/upload
```

```json
{"status":"indexed","chunks_added":10}
```

Identical bytes return `already_indexed` with zero additions. Invalid input returns 422, oversized files 413 and unavailable indexing 503.

**POST `/api/chat/stream`** accepts JSON and returns server-sent events. The example omits intermediate `log` events.

```json
{"query":"After how many days do travel claims expire?"}
```

```text
data: {"type":"token","content":"Travel claims expire after 14 days.","citations":[{"text":"Travel claims expire after 14 days.","source":"demo-policy.pdf","page":1,"title":"demo-policy.pdf"}]}

data: {"type":"done"}
```

Clients must handle a terminal `error` even after HTTP 200. The single `token` event contains the full answer so citations can be checked before display.

## Tests and evaluation

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
uv run python -m eval.run --output research-report.json

# Optional live generation and integration test
uv run --env-file .env.example python -m eval.run --mode ollama --output ollama-report.json
$env:RUN_OLLAMA_SMOKE="1"
uv run --env-file .env.example pytest -q
Remove-Item Env:RUN_OLLAMA_SMOKE
```

The offline suite passed **34 tests** using provider doubles with real PDF parsing, FAISS and graph execution. One opt-in test was skipped. With local Ollama enabled, **35/35 passed**. A separate HTTP smoke test verified the PDF and live DDGS routes.

Both [30-question](eval/cases.json) runs used the ten-page demo, 4,096 lexical features, a 1.0 threshold and [ten frozen web snippets](eval/web.json). Only the answer generator changed.

| Measure | [Offline extractor](eval/offline-results.json) | [Local Qwen3 1.7B](eval/ollama-results.json) |
|---|---:|---:|
| Correct initial route | 19/25 | 19/25 |
| Expected PDF page in top three | 12/15 | 12/15 |
| Expected phrase in answer | 19/25 | 19/25 |
| Expected phrase in citation from labeled page or URL | 19/25 | 19/25 |
| Both answer and citation checks passed | 19/25 | 19/25 |
| Correct abstention without citations | 2/5 | 5/5 |
| Median graph invocation | 10.11 ms | 969.21 ms |

**What failed?** All five PDF paraphrases went to web search. Qwen abstained more often on unsupported questions but could not recover missing evidence. Phrase checks can miss equivalent wording or overlook extra errors. These small, single-machine runs exclude indexing, HTTP and UI time, include skipped generation and do not measure live search quality.

## Limits and security

- Exact search scales linearly and updates rewrite the snapshot. The design suits small local collections.
- Keep both services on loopback. There is no authentication or per-user isolation. Extracted text is unencrypted.
- Use trusted PDFs. The size check follows multipart parsing and cannot bound decompressed memory. Scanned documents need OCR.

**Author** · [@vishvas2001](https://github.com/vishvas2001) · [Engineering notes and interview guide](INTERVIEW_GUIDE.md)
