"""
Vector Store — Qdrant (persistent local) + bge-base-en-v1.5 embeddings via LlamaIndex.
"""
import logging
from typing import List, Dict, Any, Optional

from qdrant_client import QdrantClient, models
from llama_index.core import Document, VectorStoreIndex, StorageContext
from llama_index.core.settings import Settings
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from config import (
    COLLECTION_NAME,
    EMBED_MODEL_NAME,
    QDRANT_URL,
)

logger = logging.getLogger(__name__)

# ── Module-level singletons ────────────────────────────
_qdrant_client: Optional[QdrantClient] = None
_vector_store: Optional[QdrantVectorStore] = None
_embed_model: Optional[HuggingFaceEmbedding] = None
_index: Optional[VectorStoreIndex] = None


def initialise() -> None:
    """
    Initialise the embedding model, Qdrant client, and vector store.
    """
    global _qdrant_client, _vector_store, _embed_model, _index

    logger.info("Initializing Vector Store Service...")
    
    logger.info("Loading HuggingFace embedding model: %s", EMBED_MODEL_NAME)
    _embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    Settings.embed_model = _embed_model
    logger.debug("Embedding model loaded successfully.")

    logger.info("Connecting to Qdrant at %s...", QDRANT_URL)
    _qdrant_client = QdrantClient(url=QDRANT_URL)
    logger.debug("Qdrant client instance created.")

    logger.info("Configuring Qdrant collection: '%s'", COLLECTION_NAME)
    _vector_store = QdrantVectorStore(
        client=_qdrant_client,
        collection_name=COLLECTION_NAME,
    )

    # Try to load an existing index if the collection already has data
    try:
        logger.debug("Checking for existing vectors in Qdrant collection...")
        _index = VectorStoreIndex.from_vector_store(
            vector_store=_vector_store,
            embed_model=_embed_model,
        )
        logger.info("✔ Successfully loaded existing vector index from Qdrant.")
    except Exception as e:
        _index = None
        logger.info("No existing index found; will initialize on first ingestion. (Reason: %s)", e)

def check_health() -> bool:
    """Verify Qdrant connectivity."""
    global _qdrant_client
    try:
        if not _qdrant_client:
            return False
        _qdrant_client.get_collections()
        return True
    except Exception as e:
        logger.error("Qdrant health check failed: %s", e)
        return False


def ingest_chunks(chunks: List[Dict[str, Any]]) -> int:
    """
    Convert chunk dicts into LlamaIndex Documents and index them.
    Returns the number of chunks ingested.
    """
    global _index

    if not chunks:
        logger.warning("Ingestion requested with empty chunk list. Aborting.")
        return 0

    logger.info("Starting ingestion of %d chunks into Vector DB.", len(chunks))
    
    documents: List[Document] = []
    for chunk in chunks:
        doc = Document(
            text=chunk["text"],
            metadata={
                "source": chunk["metadata"].get("source"),
                "page": chunk["metadata"].get("page"),
            },
        )
        documents.append(doc)
    logger.debug("Converted %d chunks to LlamaIndex Documents.", len(documents))

    storage_context = StorageContext.from_defaults(vector_store=_vector_store)

    if _index is None:
        logger.info("Initializing NEW VectorStoreIndex with %d docs.", len(documents))
        _index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            embed_model=_embed_model,
        )
        logger.info("New index created successfully.")
    else:
        logger.info("Inserting %d docs into EXISTING index.", len(documents))
        for doc in documents:
            _index.insert(doc)
        logger.info("Insertion complete.")

    return len(documents)


def get_index() -> Optional[VectorStoreIndex]:
    """Return the current VectorStoreIndex (or None if nothing ingested yet)."""
    return _index


def get_vector_documents() -> List[Dict[str, Any]]:
    """
    Scroll the entire Qdrant collection and group points by metadata.source.
    """
    if _qdrant_client is None:
        logger.error("Vector store not initialised; cannot list vector documents.")
        return []

    logger.info("Scrolling Qdrant collection '%s' to list stored documents...", COLLECTION_NAME)
    aggregated: Dict[str, Dict[str, Any]] = {}

    try:
        offset = None
        page_count = 0
        while True:
            # Scroll in pages of 100 points
            results, offset = _qdrant_client.scroll(
                collection_name=COLLECTION_NAME,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            page_count += 1
            logger.debug("Fetched scroll page %d (%d points).", page_count, len(results))

            for point in results:
                payload = point.payload or {}
                meta = payload.get("metadata") or payload
                source = meta.get("source", "unknown")
                text = meta.get("text", "") or payload.get("_node_content", "")

                if source not in aggregated:
                    aggregated[source] = {"source": source, "chunks": 0, "samples": []}

                aggregated[source]["chunks"] += 1
                if len(aggregated[source]["samples"]) < 3 and text:
                    snippet = str(text)[:200] + ("…" if len(str(text)) > 200 else "")
                    aggregated[source]["samples"].append(snippet)

            if offset is None:
                logger.debug("Scroll terminal reached.")
                break

        docs = list(aggregated.values())
        logger.info("Vector DB contains %d source(s) across all chunks.", len(docs))
        return docs

    except Exception:
        logger.exception("Failed to scroll vector documents.")
        return []


def delete_by_source(source_name: str) -> int:
    """
    Delete all vectors belonging to a specific document (by source filename).
    """
    global _qdrant_client, _index

    if _qdrant_client is None:
        logger.error("Vector store not initialised; cannot delete vectors for '%s'.", source_name)
        return 0

    try:
        logger.info("Deleting vectors for source: '%s' from collection '%s'.", source_name, COLLECTION_NAME)

        _qdrant_client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    should=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source_name),
                        ),
                        models.FieldCondition(
                            key="metadata.source",
                            match=models.MatchValue(value=source_name),
                        ),
                    ]
                )
            ),
        )

        logger.info("Successfully deleted vectors for source: '%s'.", source_name)
        
        # Reset in-memory index 
        _index = None
        logger.info("In-memory index reset to None (will reload on next query).")

        return 1

    except Exception:
        logger.exception(" Failed to delete vectors for source: '%s'.", source_name)
        raise
