# eliza-rag

A tiny RAG chatbot over a folder of docs. Claude picks when to search, a hand-rolled vector store does the retrieval. No LangChain, no Chroma, no PyTorch.

## What's in the box

- Embeddings via `fastembed` (ONNX runtime, local, ~90 MB one-time download).
- Vector store is about 45 lines: a numpy matrix on disk for the vectors, sqlite for the metadata. Cosine similarity is just `V @ q` on L2-normalized rows.
- The LLM is Claude (`claude-sonnet-4-5`) using tool use. One tool, `search_documents`, pointed at our store.
- Python 3.12, managed with `uv`.

## Setup

```bash
uv sync
```

Create a `.env` with your key:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Drop any `.txt` or `.md` files you want to chat with into `./docs/`.

## Run

```bash
uv run main.py        # indexes ./docs, then answers the demo question
uv run test_main.py   # quick smoke test in a temp directory
```

The first run downloads the embedding model into `.fastembed_cache/`. Everything after that is offline for embeddings — only the Anthropic call hits the network.

Re-running `main.py` is cheap: each chunk is keyed by `sha256(text)`, so unchanged docs get skipped instead of re-embedded.

## Using it from Python

```python
from main import ElizaRAG

eliza = ElizaRAG()
eliza.load_and_index_documents("docs")

# Just retrieval
hits = eliza.search_documents("What is Fusion?", k=5)

# Full chat — Claude decides if/when to call search_documents
print(eliza.chat("How does Fusion differ from Flow?"))
```

`chat()` runs a short tool-use loop: Claude may call `search_documents` a few times (often in parallel), we hand results back, it answers. Capped at `max_iters=3` by default so it can't loop forever.

## Files

```
main.py              everything — ElizaRAG, VectorStore, the chat loop
test_main.py         tiny end-to-end test (3 capital-cities docs)
docs/                your corpus
```

`rag.db`, `vectors.npy`, and `.fastembed_cache/` are all local and gitignored — delete any of them to force a clean rebuild.
