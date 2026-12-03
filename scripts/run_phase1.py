"""Run the approved Phase 1 ingestion, chunking, and embedding pipeline."""

from __future__ import annotations

import argparse
import json

from sci_graphrag.config import get_settings
from sci_graphrag.logging import configure_logging
from sci_graphrag.pipeline import run_phase1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Generate chunks and semantic diagnostics without writing chunk embeddings.",
    )
    parser.add_argument(
        "--semantic-diagnostic-articles",
        type=int,
        default=5,
        help="Number of articles used for sentence-cluster visualizations.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.log_level:
        settings.app.log_level = args.log_level
    configure_logging(settings)
    summary = run_phase1(
        settings,
        skip_embeddings=args.skip_embeddings,
        semantic_diagnostic_articles=args.semantic_diagnostic_articles,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
