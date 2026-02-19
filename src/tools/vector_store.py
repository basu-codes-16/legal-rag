"""
Chroma vector store manager.

Responsibilities:
  - Initialise or load a persistent Chroma collection.
  - Embed and index Chunk objects in configurable batches.
  - Expose similarity search with optional metadata filtering.
  - Support full rebuild (wipe + recreate) without manual filesystem cleanup.

Embeddings are produced by a local HuggingFace sentence-transformer model and
cached under <chroma_dir>/embedding_cache so subsequent runs skip re-encoding.
"""

import logging
import shutil
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages a persistent Chroma vector store for the legal RAG corpus.

    Args:
        persist_dir:       Root directory for Chroma data and embedding cache.
        collection_name:   Chroma collection name.
        embedding_model:   HuggingFace model ID (e.g. 'sentence-transformers/all-MiniLM-L6-v2').
        embedding_device:  Torch device string ('cpu', 'cuda', 'mps').
    """

    def __init__(
        self,
        persist_dir: Path,
        collection_name: str,
        embedding_model: str,
        embedding_device: str = "cpu",
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        cache_dir = persist_dir / "embedding_cache"
        self._embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": embedding_device},
            encode_kwargs={"normalize_embeddings": True},
            cache_folder=str(cache_dir),
        )
        self._store: Optional[Chroma] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def load_or_create(self) -> "VectorStoreManager":
        """Load an existing collection, or create an empty one if absent."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(self.persist_dir),
        )
        count = self._collection_count()
        logger.info(
            "Loaded collection '%s' with %d existing documents",
            self.collection_name,
            count,
        )
        return self

    def rebuild(self) -> "VectorStoreManager":
        """
        Wipe all stored vectors and recreate an empty collection.
        Embedding model weights in the cache are preserved.
        """
        chroma_data_dir = self.persist_dir / self.collection_name
        if chroma_data_dir.exists():
            shutil.rmtree(chroma_data_dir)
            logger.info("Removed existing collection data at %s", chroma_data_dir)

        # Also remove the top-level sqlite artefacts Chroma writes to persist_dir
        for sqlite_file in self.persist_dir.glob("*.sqlite3"):
            sqlite_file.unlink()
            logger.debug("Removed %s", sqlite_file)

        return self.load_or_create()

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk], batch_size: int = 64) -> None:
        """
        Embed and index a list of Chunk objects.

        Chunks are processed in batches to stay within memory and API limits.
        Duplicate chunk_ids are silently ignored by Chroma.
        """
        self._assert_ready()
        if not chunks:
            logger.warning("add_chunks called with empty list — nothing to index")
            return

        docs = [
            Document(
                page_content=chunk.text,
                metadata=chunk.metadata.to_chroma_dict(),
            )
            for chunk in chunks
        ]
        ids = [chunk.metadata.chunk_id for chunk in chunks]

        total_batches = (len(docs) + batch_size - 1) // batch_size
        for batch_idx in range(total_batches):
            start = batch_idx * batch_size
            end = start + batch_size
            self._store.add_documents(docs[start:end], ids=ids[start:end])  # type: ignore[union-attr]
            logger.debug(
                "Indexed batch %d/%d (%d chunks)",
                batch_idx + 1,
                total_batches,
                len(docs[start:end]),
            )

        logger.info("Indexed %d chunks into '%s'", len(chunks), self.collection_name)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 6,
        filter: Optional[dict] = None,
    ) -> list[Document]:
        """
        Return the top-k most similar documents for *query*.

        Args:
            query:   Natural language query string.
            k:       Number of results to return.
            filter:  Optional Chroma metadata filter dict, e.g.
                     ``{"document_type": "scotus_opinion"}``.
        """
        self._assert_ready()
        return self._store.similarity_search(query, k=k, filter=filter)  # type: ignore[union-attr]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 6,
        filter: Optional[dict] = None,
    ) -> list[tuple[Document, float]]:
        """Like similarity_search but also returns cosine-distance scores."""
        self._assert_ready()
        return self._store.similarity_search_with_score(query, k=k, filter=filter)  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        """Total number of indexed chunks."""
        return self._collection_count()

    @property
    def is_populated(self) -> bool:
        return self._collection_count() > 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _assert_ready(self) -> None:
        if self._store is None:
            raise RuntimeError(
                "VectorStoreManager is not initialised. "
                "Call load_or_create() or rebuild() first."
            )

    def _collection_count(self) -> int:
        if self._store is None:
            return 0
        try:
            return self._store._collection.count()
        except Exception:
            return 0
