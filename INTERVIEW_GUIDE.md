# Private-Pulse interview guide

## 60-second explanation

“I built a research assistant to answer questions and show the passage behind each answer. FastAPI accepts PDFs, extracts overlapping chunks with page numbers, and indexes their vectors in FAISS. LangGraph checks the nearest match for each question. It uses PDF evidence for close matches and searches the web for weak ones. A local Ollama model returns an answer and numbered references. Python checks those numbers and attaches the original passages, so users can inspect the evidence in Streamlit.

I tested the pipeline offline and then ran a local Qwen model against the same 30 labeled examples. With lexical retrieval, 19 of 25 answerable questions passed both the answer and citation checks. Qwen abstained on all five unsupported cases. The most useful finding was that all five PDF paraphrases went to the web. I’d evaluate semantic embeddings on fresh questions before changing the threshold.”

## Walk through a request

1. `ui/app.py` submits a multipart upload. `api/main.py` rejects path-like names, wrong extensions and oversized files. A synchronous endpoint keeps parsing off the event loop.
2. `app/rag/retriever.py` caches the configured store. `vectorstore.py` locks it, refreshes from disk and checks the SHA-256 digest and filename. `ingest.py` normalizes page whitespace and slices 500 characters at a stride of 450.
3. The lexical encoder in `lexical.py` hashes terms into 4,096 features for the demo. Alternatively Ollama embeds text. The store normalizes float32 rows, writes vectors, hashes, model and evidence together, atomically replaces the snapshot and rebuilds FAISS.
4. For chat, Pydantic strips whitespace and rejects empty questions. The API iterates LangGraph updates asynchronously. `graph/state.py` describes the shared state and evidence dictionaries. `graph/builder.py` defines the directed edges.
5. `nodes/router.py` searches once and saves the top three in `retrieved`. For a close match, `pdf_node.py` labels the source and `critic.py` checks for text. Otherwise `web_node.py` replaces context using `tools/web_search.py`. A critic retry also goes to web, with no edge back.
6. `llm/prompts.py` serializes the question and numbered passages. `llm/model.py` caches the Ollama client. `nodes/responder.py` parses JSON, checks IDs, removes duplicates in order and resolves metadata. Empty or malformed support triggers abstention.
7. The API sends node names, a single answer event and completion, or a terminal error. Streamlit saves completed messages in session state. History never enters the next graph invocation.
8. `test/` exercises these boundaries. `eval/run.py` creates a temporary index and scores labeled requests. `eval/offline.py` supplies replay search, extraction and optional MiniLM.

## Twenty questions to rehearse

1. **Why retrieval-augmented generation?** It lets users change the reference material by uploading a document and inspect the relevant passage without retraining the model.
2. **Why LangGraph?** Conditional edges expose the fallback path and node progress. Plain functions would also work for a flow this small.
3. **What data structures matter?** A TypedDict describes state, a list maps vector positions to evidence, a set tracks document hashes and a float32 matrix stores vectors. Pydantic validates HTTP input at runtime.
4. **Why overlap?** A sentence crossing a chunk boundary may survive in the next window. Overlap adds repeated text and cannot bridge pages.
5. **How does ranking work?** FAISS returns the smallest squared Euclidean distances. For normalized vectors, `||x-y||² = 2 - 2 cos θ`. A distance below one means cosine above 0.5.
6. **What does exact search cost?** Scanning N vectors of dimension D costs O(ND) distance work and roughly 4ND bytes for one float32 matrix. FAISS and NumPy both hold data. Approximate indexes trade recall for speed.
7. **Why hash terms?** It is deterministic, needs no trained weights and supports offline tests. Collisions and vocabulary mismatch hurt paraphrases.
8. **How would you tune routing?** Plot nearest distances by expected source, choose a threshold on development data and report errors on held-out examples. Include the privacy cost of unnecessary web calls.
9. **What does the critic verify?** Only that some text exists. It does not judge whether a passage answers the question.
10. **Can the graph loop?** No. The only retry leads to web, then responder and termination.
11. **Why separate retrieved evidence from context?** Web fallback replaces the prompt context. Keeping original hits lets evaluation measure PDF retrieval independently.
12. **Can the model invent a citation?** Out-of-range, boolean and malformed IDs are rejected. A valid ID can still point to unrelated text. Inspect support separately.
13. **How is abstention different from failure?** Missing support returns a normal answer with no citations. A provider exception ends the stream with an error so clients can distinguish an outage.
14. **Why SSE?** The browser needs one-way progress. Holding the answer until validation finishes prevents displaying unverified partial JSON. A WebSocket would add bidirectional session management.
15. **How do simultaneous uploads behave?** The lock serializes refresh and mutation. The second writer sees the committed digest. This also delays queries during slow embeddings.
16. **What if writing fails?** A temporary file protects the previous snapshot until replacement. A failed response after replacement can be retried because duplicate bytes are detected.
17. **Why avoid pickle?** Loading untrusted pickle can execute code. The snapshot stores JSON metadata and numeric arrays loaded with pickle disabled.
18. **What remains private?** With local Ollama, PDF processing stays on the host. Web fallback sends the question externally. Local users share unencrypted indexed passages.
19. **What did the evaluation isolate?** Holding lexical retrieval and replay search fixed, Qwen improved abstentions from 2/5 to 5/5 in one run. Both achieved 19/25 grounded matches. Five examples are too few for a reliability claim.
20. **What would you improve first?** Investigate the five misrouted paraphrases with a semantic encoder. Compare hit rate, routing, grounded accuracy and latency on fresh labels before adopting it.

## Debugging during a demo

| Symptom | First checks |
|---|---|
| Import error | Run `uv sync --locked` and `uv run pytest -v` from the repository root. Check the displayed pytest configuration path. |
| Upload returns 422 or 413 | Check filename, file size, selectable text and duplicate names. Scans need OCR. |
| Upload returns 503 | Inspect server logs, storage permissions and embedding model. A chat model may lack embedding support. Switch to the example environment with fresh storage. |
| Unexpected web route | Inspect the nearest score and threshold, confirm the data directory and compare with the exact document wording. |
| Missing answer | Inspect SSE for `error`, incomplete delivery or abstention. Check `ollama list`, DDGS availability and JSON source IDs. |
| Wrong citation | Compare retrieved page, final context, selected ID and actual proposition. Reproduce with a labeled regression case. |

## Resume bullets

- Built a Python research assistant with FastAPI, LangGraph, FAISS and Streamlit that returns inspectable PDF passages or web citations.
- Implemented content-based deduplication, atomic index updates and source-ID validation, with regression coverage for concurrent writes and provider failures.
- Evaluated a local Qwen model with lexical retrieval on 30 labeled questions, recording 19/25 grounded phrase matches and 5/5 correct abstentions with frozen web evidence.
