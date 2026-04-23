import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = (Path(__file__).parent / ".fastembed_cache").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("FASTEMBED_CACHE_PATH", str(CACHE_DIR))

import numpy as np  # noqa: E402
from anthropic import Anthropic  # noqa: E402
from fastembed import TextEmbedding  # noqa: E402  -- must import after env var

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
LLM_MODEL = "claude-sonnet-4-5"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant with access to Eliza's internal knowledge "
    "base via the search_documents tool. Use the tool whenever a question "
    "might be answered by internal documents — prefer grounded answers over "
    "your own prior knowledge. Cite your sources by naming the file(s) you "
    "drew from. If the knowledge base does not contain the answer, say so "
    "explicitly rather than guessing."
)

SEARCH_TOOL = {
    "name": "search_documents",
    "description": (
        "Search Eliza's internal knowledge base by semantic similarity. "
        "Returns the top-k most relevant document chunks with source file "
        "and distance (lower = more similar). Use this for any question "
        "that might be answered by internal documentation."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language search query.",
            },
            "k": {
                "type": "integer",
                "description": "Number of chunks to return.",
                "default": 3,
            },
        },
        "required": ["query"],
    },
}


# --------------------------------------------------------------------------
# Vector store: numpy on disk for embeddings, sqlite for metadata.
# If a document hasn’t changed, it won’t get re-added to the index. 
# Only new or updated content is processed.
# --------------------------------------------------------------------------


class VectorStore:
    def __init__(
        self,
        db_path: str = "rag.db",
        vec_path: str = "vectors.npy",
        dim: int = EMBEDDING_DIM,
    ):
        self.db_path = db_path
        self.vec_path = vec_path
        self.dim = dim
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        self.conn.commit()
        self.vectors = self._load_vectors()

    def _load_vectors(self) -> np.ndarray:
        if Path(self.vec_path).exists():
            vecs = np.load(self.vec_path)
            if vecs.ndim == 2 and vecs.shape[1] != self.dim:
                raise RuntimeError(
                    f"{self.vec_path} has dim {vecs.shape[1]} but "
                    f"VectorStore expects {self.dim}. Delete the db + npy "
                    "and re-index."
                )
            return vecs.astype(np.float32)
        return np.zeros((0, self.dim), dtype=np.float32)

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def upsert(self, chunks: List[dict], embeddings: List[List[float]]) -> int:
        """Insert new chunks; skip content already indexed. Returns count added."""
        new_vecs: List[List[float]] = []
        added = 0
        with self.conn:
            for chunk, emb in zip(chunks, embeddings):
                chunk_id = self._hash(chunk["text"])
                try:
                    self.conn.execute(
                        "INSERT INTO chunks (chunk_id, source, chunk_index, text) "
                        "VALUES (?, ?, ?, ?)",
                        (
                            chunk_id,
                            chunk["source"],
                            chunk["chunk_index"],
                            chunk["text"],
                        ),
                    )
                    new_vecs.append(emb)
                    added += 1
                except sqlite3.IntegrityError:
                    pass
        if new_vecs:
            self.vectors = np.vstack(
                [self.vectors, np.array(new_vecs, dtype=np.float32)]
            )
            np.save(self.vec_path, self.vectors)
        return added

    def search(self, query_vec: List[float], k: int = 3) -> List[dict]:
        """Cosine similarity via dot-product of L2-normalized vectors.

        Returns up to `k` hits with `distance = 1 - cosine_similarity`
        (lower = more similar), matching the shape callers already expect.
        """
        if self.vectors.shape[0] == 0: 
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        V = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-9)
        scores = V @ q

        k = min(k, len(scores))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        rowids = [int(i) + 1 for i in top_idx]
        placeholders = ",".join("?" * len(rowids))
        rows = self.conn.execute(
            f"SELECT id, source, chunk_index, text FROM chunks "
            f"WHERE id IN ({placeholders})",
            rowids,
        ).fetchall()
        by_rowid = {r[0]: r for r in rows}

        results = []
        for idx in top_idx:
            row = by_rowid.get(int(idx) + 1)
            if row is None:
                continue
            results.append(
                {
                    "document": row[3],
                    "distance": float(1.0 - scores[idx]),
                    "metadata": {"source": row[1], "chunk_index": row[2]},
                }
            )
        return results


class ElizaRAG:
    def __init__(
        self,
        db_path: str = "rag.db",
        vec_path: str = "vectors.npy",
    ):
        self.anthropic = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.store = VectorStore(db_path=db_path, vec_path=vec_path, dim=EMBEDDING_DIM)
        self.embedding_model = TextEmbedding(
            model_name=EMBEDDING_MODEL,
            cache_dir=str(CACHE_DIR),
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return [v.tolist() for v in self.embedding_model.embed(texts)]

    def chunk_text(
        self, text: str, chunk_size: int = 500, overlap: int = 50
    ) -> List[str]:
        chunks = []
        start_index = 0
        while start_index < len(text):
            end_index = min(start_index + chunk_size, len(text))
            chunks.append(text[start_index:end_index])
            if end_index == len(text):
                break
            start_index = end_index - overlap
        return chunks

    def load_and_index_documents(self, documents_path: str) -> None:
        docs_dir = Path(documents_path)
        if not docs_dir.exists():
            raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

        indexed_documents_count = 0
        indexed_chunks_count = 0
        for file_path in docs_dir.glob("*"):
            if not (file_path.is_file() and file_path.suffix in {".txt", ".md"}):
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
                chunks = self.chunk_text(content)
                embeddings = self._embed(chunks)

                chunk_records = [
                    {
                        "source": str(file_path),
                        "chunk_index": i,
                        "text": chunks[i],
                    }
                    for i in range(len(chunks))
                ]
                added = self.store.upsert(chunk_records, embeddings)

                indexed_documents_count += 1
                indexed_chunks_count += added
                print(
                    f"Indexed {indexed_documents_count} documents "
                    f"({file_path.name}: {added}/{len(chunks)} new chunks, "
                    f"{indexed_chunks_count} total)"
                )
            except Exception as e:
                print(f"Error loading and indexing document {file_path}: {e}")
                continue

    def search_documents(self, query: str, k: int = 5) -> List[dict]:
        query_vec = self._embed([query])[0]
        return self.store.search(query_vec, k=k)

    def chat(
        self,
        user_message: str,
        model: str = LLM_MODEL,
        system: str = DEFAULT_SYSTEM_PROMPT,
        max_iters: int = 3,
        max_tokens: int = 1024,
        verbose: bool = True,
    ) -> str:
        """Chat with Claude, giving it access to search_documents.

        Runs the agentic tool-use loop: the model decides when to call the
        tool, we execute it and return the result, repeat until it produces
        a final answer (or we hit `max_iters` — a safety cap).
        """
        messages: List[dict] = [{"role": "user", "content": user_message}]
        response = None

        for _ in range(max_iters):
            response = self.anthropic.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                tools=[SEARCH_TOOL],
                messages=messages,
            )
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                inputs = dict(block.input)
                if verbose:
                    print(f"  [tool] {block.name}({inputs})")
                try:
                    hits = self.search_documents(
                        query=inputs["query"], k=inputs.get("k", 5)
                    )
                    content = json.dumps({"results": hits}, default=str)
                except Exception as e:
                    content = json.dumps({"error": f"{type(e).__name__}: {e}"})
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": content,
                    }
                )
            messages.append({"role": "user", "content": tool_results})
        else:
            if verbose:
                print(f"  [warn] hit max_iters={max_iters}, returning last response")

        if response is None:
            return ""
        texts = [
            b.text for b in response.content if getattr(b, "type", None) == "text"
        ]
        return "\n".join(texts).strip()


def main():
    eliza = ElizaRAG()
    eliza.load_and_index_documents("docs")

    question = "What does Eliza Fusion offer, and Forge, and do they differ from Flow?"
    print(f"\n>>> {question}\n")
    answer = eliza.chat(question, verbose=True)
    print("\n" + "=" * 72)
    print(answer)


if __name__ == "__main__":
    main()
