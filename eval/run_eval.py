"""Reproducible 30-query RAG retrieval benchmark: Lexical vs Hybrid RRF (Dense + BM25).

Usage:
    python eval/run_eval.py                  # compares lexical vs hybrid_rrf (fastembed)
    python eval/run_eval.py --mode lexical   # fast CI mode (zero model downloads)
"""

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.db.sqlite import init_db
from app.ingestion.chunker import chunk_text
from app.ingestion.loader import load_document_text
from app.ingestion.vector_store import LocalSQLiteVectorStore

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "eval" / "eval_dataset.json"
RUNBOOKS_DIR = ROOT / "data" / "sample_runbooks"
REPORT_PATH = ROOT / "eval" / "latest_report.json"


async def evaluate_mode(mode: str, dataset: list[dict[str, str]]) -> dict[str, Any]:
    enable_dense = mode == "hybrid_rrf"
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / f"eval_{mode}.db"
        await init_db(db_path)
        store = LocalSQLiteVectorStore(db_path, enable_dense=enable_dense)
        for path in sorted(RUNBOOKS_DIR.glob("*.md")):
            doc_id = str(uuid4())
            chunks = chunk_text(
                load_document_text(path),
                doc_id=doc_id,
                source_name=path.name,
                chunk_size=1000,
                chunk_overlap=200,
            )
            await store.upsert_chunks(doc_id, chunks)

        def _score_bucket(items: list[dict[str, Any]]) -> dict[str, float]:
            n = len(items)
            if not n:
                return {"recall@1": 0.0, "recall@3": 0.0, "mrr": 0.0}
            return {
                "recall@1": round(sum(1 for x in items if x["rank"] == 1) / n, 3),
                "recall@3": round(sum(1 for x in items if x["rank"] and x["rank"] <= 3) / n, 3),
                "mrr": round(sum((1.0 / x["rank"]) if x["rank"] else 0.0 for x in items) / n, 3),
            }

        per_query: list[dict[str, Any]] = []
        for row in dataset:
            hits = await store.search(row["query"], top_k=3)
            sources = [h["source"] for h in hits]
            expected = row["expected_source"]
            rank = sources.index(expected) + 1 if expected in sources else None
            per_query.append(
                {
                    "id": row["id"],
                    "kind": row["kind"],
                    "expected": expected,
                    "top_sources": sources,
                    "rank": rank,
                }
            )

        exact = [q for q in per_query if q["kind"] == "exact"]
        para = [q for q in per_query if q["kind"] == "paraphrase"]
        return {
            "mode": store.backend_name,
            "total_queries": len(per_query),
            "overall": _score_bucket(per_query),
            "exact": _score_bucket(exact),
            "paraphrase": _score_bucket(para),
            "misses": [q for q in per_query if q["rank"] != 1],
        }


async def run(mode: str) -> None:
    dataset: list[dict[str, str]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    modes = ["lexical", "hybrid_rrf"] if mode == "compare" else [mode]
    reports = [await evaluate_mode(m, dataset) for m in modes]

    print("| Mode | Overall R@1 | Overall R@3 | Overall MRR | Exact R@1 | Paraphrase R@1 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for rep in reports:
        ov, ex, pa = rep["overall"], rep["exact"], rep["paraphrase"]
        print(
            f"| `{rep['mode']}` | {ov['recall@1']:.3f} | {ov['recall@3']:.3f} | "
            f"{ov['mrr']:.3f} | {ex['recall@1']:.3f} | {pa['recall@1']:.3f} |"
        )
        if rep["misses"]:
            miss_ids = ", ".join(m["id"] for m in rep["misses"])
            print(f"  - Non-#1 queries ({rep['mode']}): {miss_ids}")

    REPORT_PATH.write_text(json.dumps(reports, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Local Hybrid RAG retrieval quality.")
    parser.add_argument(
        "--mode",
        choices=("compare", "lexical", "hybrid_rrf"),
        default="compare",
        help="Evaluation mode (use `lexical` in fast CI without model download).",
    )
    args = parser.parse_args()
    asyncio.run(run(args.mode))


if __name__ == "__main__":
    main()
