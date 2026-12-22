from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class Settings:
    backend: str = "memory"
    qdrant_url: str = ""
    qdrant_path: str = ".data/qdrant"
    qdrant_collection: str = "contextflow_chunks"
    embedding_backend: str = "sentence-transformer"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 128

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        return cls(
            backend=os.getenv("CONTEXTFLOW_BACKEND", "memory").strip().lower(),
            qdrant_url=os.getenv("QDRANT_URL", "").strip(),
            qdrant_path=os.getenv("QDRANT_PATH", ".data/qdrant"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "contextflow_chunks"),
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformer").strip().lower(),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            embedding_dimensions=int(os.getenv("EMBEDDING_DIMENSIONS", "128")),
        )


def create_knowledge_service(settings: Settings | None = None):
    from app.retrieval import (
        HashingEmbeddings,
        InMemoryVectorIndex,
        KnowledgeService,
        QdrantVectorIndex,
        SentenceTransformerEmbeddings,
    )

    configured = settings or Settings.from_env()
    if configured.backend == "memory":
        return KnowledgeService(HashingEmbeddings(configured.embedding_dimensions), InMemoryVectorIndex())
    if configured.backend != "qdrant":
        raise ValueError("CONTEXTFLOW_BACKEND must be 'memory' or 'qdrant'")
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:
        raise RuntimeError("Install `pip install -e '.[phase1]'` to enable the Qdrant backend") from exc
    if configured.embedding_backend == "hashing":
        embeddings = HashingEmbeddings(configured.embedding_dimensions)
    elif configured.embedding_backend == "sentence-transformer":
        embeddings = SentenceTransformerEmbeddings(configured.embedding_model)
    else:
        raise ValueError("EMBEDDING_BACKEND must be 'hashing' or 'sentence-transformer'")
    client = (
        QdrantClient(url=configured.qdrant_url)
        if configured.qdrant_url
        else QdrantClient(path=configured.qdrant_path)
    )
    index = QdrantVectorIndex(client, configured.qdrant_collection, embeddings)
    return KnowledgeService(embeddings, index)
