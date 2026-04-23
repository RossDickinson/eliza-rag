"""Smoke test for ElizaRAG.

Creates a throwaway corpus + vector store in a temp directory, indexes three
tiny documents about world capitals, and verifies that querying for
"What is the capital of France?" returns the Paris chunk as the top hit.

Run: `uv run test_main.py`
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from main import ElizaRAG


def run() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="eliza-test-"))
    docs_dir = tmp / "docs"
    docs_dir.mkdir()

    (docs_dir / "france.txt").write_text(
        "Paris is the capital and most populous city of France. "
        "It sits on the river Seine in northern France and has been one of "
        "Europe's major centres of finance, diplomacy, commerce, and culture."
    )
    (docs_dir / "japan.md").write_text(
        "# Japan\n\n"
        "Tokyo is the capital of Japan. It is the largest metropolitan area "
        "in the world and the political, economic, and cultural centre of the country."
    )
    (docs_dir / "germany.txt").write_text(
        "Berlin is the capital and largest city of Germany. "
        "It is known for its history, art scene, and modern architecture."
    )

    try:
        eliza = ElizaRAG(
            db_path=str(tmp / "rag.db"),
            vec_path=str(tmp / "vectors.npy"),
        )

        print("--- indexing ---")
        eliza.load_and_index_documents(str(docs_dir))

        print("\n--- searching ---")
        results = eliza.search_documents("What is the capital of France?", k=3)

        assert len(results) > 0, "no results returned"
        top = results[0]
        assert "Paris" in top["document"], (
            f"expected 'Paris' in top result, got: {top['document']!r}"
        )

        print("\nPASS: top result mentions Paris.")
        for i, r in enumerate(results, 1):
            snippet = r["document"][:70].replace("\n", " ")
            print(f"  {i}. dist={r['distance']:.4f}  {snippet!r}")
        return 0
    except AssertionError as e:
        print(f"\nFAIL: {e}")
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run())
