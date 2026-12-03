"""Compare vector-only and graph-expanded retrieval on a seeded PubMedQA sample."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sci_graphrag.config import get_settings
from sci_graphrag.generation import AnswerGenerator
from sci_graphrag.io import read_jsonl
from sci_graphrag.logging import configure_logging
from sci_graphrag.retrieval import (
    RetrievalComparison,
    compare_retrieval,
    configured_retriever,
    select_pubmedqa_questions,
)


def _serialize_comparison(comparison: RetrievalComparison) -> dict[str, Any]:
    result = asdict(comparison)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate answers for both evidence sets using the configured provider.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path for a JSON report. No evaluation answers or labels are included.",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings)
    evaluation_records = list(read_jsonl(settings.paths.evaluation_dir / "pubmedqa_eval.jsonl"))
    article_ids = {
        f"pmid:{record['pmid']}"
        for record in read_jsonl(settings.paths.processed_data_dir / "articles_chunkable.jsonl")
        if isinstance(record.get("pmid"), (int, str))
    }
    questions = select_pubmedqa_questions(
        evaluation_records,
        article_ids,
        sample_size=args.sample_size,
        seed=args.seed,
    )

    with configured_retriever(settings) as retriever:
        answer_service = AnswerGenerator(settings) if args.generate else None
        comparisons = compare_retrieval(
            questions,
            retriever,
            top_k=args.top_k,
            answer_service=answer_service,
        )

    report = {
        "sample_seed": args.seed,
        "sample_size": len(comparisons),
        "top_k": args.top_k,
        "generation_enabled": args.generate,
        "comparisons": [_serialize_comparison(item) for item in comparisons],
        "retrieval_target_article_hits": {
            "vector_only": sum(item.vector_target_hit for item in comparisons),
            "graph_expanded": sum(item.expanded_target_hit for item in comparisons),
        },
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
