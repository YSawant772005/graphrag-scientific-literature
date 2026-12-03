"""Build the Phase 2 Neo4j knowledge graph from existing Phase 1 artifacts."""

from __future__ import annotations

import argparse
import json

from sci_graphrag.config import get_settings
from sci_graphrag.graph import run_phase2
from sci_graphrag.logging import configure_logging


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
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
    summary = run_phase2(settings)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
