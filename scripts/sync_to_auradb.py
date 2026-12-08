"""Copy the local Neo4j knowledge graph cleanly to a Neo4j AuraDB instance.

Unlike ``scripts/run_phase2.py``, this script transfers pre-built entities and
``SEMANTIC_SIMILAR`` edges directly in batches so it works on Neo4j AuraDB Free
(which limits instances to 200k nodes / 400k relationships and excludes GDS).

Usage:
    python scripts/sync_to_auradb.py --target-uri neo4j+s://<id>.databases.neo4j.io
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterator, Sequence
from getpass import getpass
from pathlib import Path
from typing import Any

from pydantic import SecretStr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _batched(rows: Iterator[dict[str, Any]], batch_size: int) -> Iterator[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _stream_query(connection: Any, query: str) -> Iterator[dict[str, Any]]:
    with connection.read_session() as session:
        result = session.run(query)
        for record in result:
            yield record.data()


def _write_batched(
    rows: Iterator[dict[str, Any]],
    *,
    batch_size: int,
    writer: Any,
    label: str,
) -> int:
    total = 0
    for index, batch in enumerate(_batched(rows, batch_size), start=1):
        written = int(writer(batch))
        total += written
        print(f"  [{label}] batch={index} total={total}", flush=True)
    return total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-uri",
        default=os.getenv("AURADB_URI", ""),
        help="Target Neo4j AuraDB URI (e.g. neo4j+s://<id>.databases.neo4j.io).",
    )
    parser.add_argument(
        "--target-user",
        default=os.getenv("AURADB_USER", "neo4j"),
        help="Target AuraDB username (default: neo4j).",
    )
    parser.add_argument(
        "--target-password",
        default=os.getenv("AURADB_PASSWORD", ""),
        help="Target AuraDB password (reads AURADB_PASSWORD or prompts if omitted).",
    )
    parser.add_argument(
        "--target-database",
        default=os.getenv("AURADB_DATABASE", "neo4j"),
        help="Target AuraDB database name (default: neo4j).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=400,
        help="Batch size for AuraDB writes (default: 400).",
    )
    args = parser.parse_args(argv)

    if not args.target_uri.strip():
        raise SystemExit("Provide --target-uri or set AURADB_URI.")
    target_password = args.target_password or getpass("Target AuraDB password: ")
    if not target_password:
        raise SystemExit("A non-empty AuraDB password is required.")

    from sci_graphrag.config import get_settings
    from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore
    from sci_graphrag.logging import configure_logging

    settings = get_settings()
    configure_logging(settings)

    source_conn = Neo4jConnection(settings.graph)
    target_settings = settings.graph.model_copy(
        update={
            "uri": args.target_uri.strip(),
            "user": args.target_user.strip(),
            "password": SecretStr(target_password),
            "database": args.target_database.strip(),
        }
    )
    target_conn = Neo4jConnection(target_settings)

    print("Connecting to source Neo4j and target AuraDB...", flush=True)
    source_conn.connect()
    target_conn.connect()
    try:
        target_store = Neo4jGraphStore(target_conn, target_settings)
        target_store.ensure_schema()

        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (a:Article) RETURN a.article_id AS article_id, "
                "coalesce(a.title, '') AS title, coalesce(a.pub_date, '') AS pub_date",
            ),
            batch_size=args.batch_size,
            writer=target_store.upsert_articles,
            label="articles",
        )
        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (c:Chunk) RETURN c.chunk_id AS chunk_id, c.article_id AS article_id, "
                "c.text AS text, c.embedding AS embedding",
            ),
            batch_size=min(args.batch_size, 250),
            writer=target_store.upsert_chunks,
            label="chunks",
        )
        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk) "
                "RETURN a.article_id AS article_id, c.chunk_id AS chunk_id",
            ),
            batch_size=args.batch_size,
            writer=target_store.link_articles_to_chunks,
            label="has_chunk",
        )
        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (e:Entity) RETURN e.name AS name, e.type AS type",
            ),
            batch_size=args.batch_size,
            writer=target_store.upsert_entities,
            label="entities",
        )
        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) "
                "RETURN c.chunk_id AS chunk_id, e.name AS name, e.type AS type",
            ),
            batch_size=args.batch_size,
            writer=target_store.link_chunks_to_entities,
            label="mentions",
        )
        _write_batched(
            _stream_query(
                source_conn,
                "MATCH (s:Chunk)-[r:SEMANTIC_SIMILAR]->(t:Chunk) "
                "RETURN s.chunk_id AS source_id, t.chunk_id AS target_id, "
                "r.cosine_similarity AS cosine_similarity",
            ),
            batch_size=args.batch_size,
            writer=target_store.link_similar_chunks,
            label="semantic_similar",
        )

        vector_index = target_store.ensure_vector_index()
        counts = dict(target_store.graph_counts())
        print(
            json.dumps({"counts": counts, "vector_index": dict(vector_index)}, indent=2),
            flush=True,
        )
    finally:
        source_conn.close()
        target_conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
