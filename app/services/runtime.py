"""Long-lived application runtime and lightweight service reachability checks."""

from __future__ import annotations

import socket
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from app.services.generation_service import ProviderStatus, check_provider_availability
from app.utils.config import safe_endpoint
from sci_graphrag.config import Settings
from sci_graphrag.embeddings import SentenceTransformerEncoder
from sci_graphrag.graph.neo4j import Neo4jConnection, Neo4jGraphStore
from sci_graphrag.retrieval import GraphRAGRetriever

EndpointProbe = Callable[[str, int, float], None]


@dataclass(frozen=True)
class Neo4jStatus:
    """Lightweight Neo4j endpoint status for the sidebar."""

    available: bool
    endpoint: str
    message: str


@dataclass
class AppRuntime:
    """A cached retriever and its connection, shared across Streamlit reruns."""

    settings: Settings
    connection: Neo4jConnection
    retriever: GraphRAGRetriever

    def close(self) -> None:
        self.connection.close()


def _tcp_probe(host: str, port: int, timeout: float) -> None:
    with socket.create_connection((host, port), timeout=timeout):
        return None


def create_runtime(settings: Settings) -> AppRuntime:
    """Build the production retriever over one verified Neo4j connection.

    The encoder is lazy, so this call validates connectivity without loading the
    embedding model. The model loads on the first search and stays cached by Streamlit.
    """
    connection = Neo4jConnection(settings.graph)
    try:
        connection.connect()
        store = Neo4jGraphStore(connection, settings.graph)
        retriever = GraphRAGRetriever(settings, SentenceTransformerEncoder(settings), store)
    except Exception:
        connection.close()
        raise
    return AppRuntime(settings=settings, connection=connection, retriever=retriever)


def probe_neo4j(
    settings: Settings,
    *,
    timeout: float = 0.75,
    probe: EndpointProbe | None = None,
) -> Neo4jStatus:
    """Check TCP reachability of the configured Bolt endpoint without opening a driver.

    This is a fast sidebar hint only. Credentials and graph contents are validated by
    the real retriever when a search runs.
    """
    uri = settings.graph.uri
    display_endpoint = safe_endpoint(uri)
    try:
        parsed = urlsplit(uri)
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        host = None
        port = None
    if not host or parsed.scheme not in {
        "bolt",
        "bolt+s",
        "bolt+ssc",
        "neo4j",
        "neo4j+s",
        "neo4j+ssc",
    }:
        return Neo4jStatus(
            available=False,
            endpoint=display_endpoint,
            message="The configured Neo4j URI is not a valid Bolt endpoint.",
        )
    if port is None:
        port = 7687
    active_probe = probe or _tcp_probe
    try:
        active_probe(host, port, timeout)
    except OSError:
        return Neo4jStatus(
            available=False,
            endpoint=display_endpoint,
            message=(
                f"Neo4j is not reachable at {display_endpoint}. Start the database with "
                "Docker Compose and verify the Bolt port."
            ),
        )
    return Neo4jStatus(
        available=True,
        endpoint=display_endpoint,
        message=(
            f"Neo4j endpoint {display_endpoint} is reachable. Credentials and graph data are "
            "verified "
            "when you run a search."
        ),
    )


__all__ = [
    "AppRuntime",
    "EndpointProbe",
    "Neo4jStatus",
    "ProviderStatus",
    "check_provider_availability",
    "create_runtime",
    "probe_neo4j",
]
