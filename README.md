# eliza-rag

A minimal RAG chatbot over a local document folder. Claude (via tool use) drives retrieval against a from-scratch vector store; embeddings are computed locally with `fastembed`.

## Stack

- **Embeddings**: `fastembed` running `sentence-transformers/all-MiniLM-L6-v2` (ONNX, local, no PyTorch) → 384-dim vectors
- **Vector store**: hand-rolled — `numpy` matrix on disk (`vectors.npy`) for embeddings, `sqlite3` (stdlib) for metadata. Cosine similarity via normalized dot-product, top-k via `np.argpartition`.
- **LLM**: Anthropic `claude-sonnet-4-5` with tool use, calling our `search_documents` tool
- **Runtime**: Python 3.12, managed by `uv`

## Setup

```bash
uv sync
```

Create a `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
HF_TOKEN=hf_...          # optional: silences HF rate-limit warning
```

Drop `.txt` / `.md` files into `./docs/`.

## Run

```bash
uv run main.py            # indexes ./docs then answers the demo question
uv run test_main.py       # self-contained smoke test (temp corpus + DB)
```

First run downloads the embedding model (~90 MB) into `./.fastembed_cache/`. Subsequent runs are offline for embeddings.

## Use as a library

```python
from main import ElizaRAG

eliza = ElizaRAG()
eliza.load_and_index_documents("docs")        # idempotent; safe to re-run

# Raw retrieval
hits = eliza.search_documents("What is Fusion?", k=5)

# Agentic chat (Claude decides when to call search_documents)
answer = eliza.chat("How does Fusion differ from Flow?", verbose=True)
```

## How retrieval works

No vector DB framework — everything is in ~45 lines of `VectorStore`:

- **Insert**: embed chunk → store row `(chunk_id, source, chunk_index, text)` in sqlite, append vector to `vectors.npy`. `chunk_id` is `sha256(text)[:16]` with a UNIQUE constraint, so re-indexing identical text is a no-op.
- **Query**: embed query → L2-normalize both query and store → `scores = V @ q` → `argpartition` for top-k → join back to sqlite rows by row id. Returns `distance = 1 - cosine_similarity` (lower = more similar).

Fast enough for tens of thousands of chunks on one laptop; swap in HNSW if you outgrow it.

## Adding more tools

Edit `build_default_tools()` in `main.py` and append another `Tool(...)`:

```python
Tool(
    name="get_current_time",
    description="Return the current UTC timestamp in ISO-8601.",
    input_schema={"type": "object", "properties": {}},
    handler=lambda: datetime.now(timezone.utc).isoformat(),
),
```

The `ToolRegistry` handles dispatch, JSON serialization, and per-call error isolation. No changes to `chat()` needed.

## Layout

```
main.py              ElizaRAG + VectorStore + Tool / ToolRegistry + agent loop
test_main.py         smoke test (3 capital-cities docs, asserts Paris wins)
docs/                your corpus
rag.db               sqlite metadata (git-ignore)
vectors.npy          numpy embeddings matrix (git-ignore)
.fastembed_cache/    downloaded ONNX model (git-ignore)
```
