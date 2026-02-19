"""
main.py — entry point for the Legal RAG pipeline.

Phase 1 (ingestion):
    python main.py ingest            # index all PDFs (skip already-indexed)
    python main.py ingest --rebuild  # wipe + reindex from scratch

Phase 2 (query) — full multi-agent LangGraph pipeline:
    python main.py query "What is the holding in Macquarie v. Moab Partners?"
"""

import argparse
import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap logging before any project imports so config warnings surface
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

from src.graph.graph import compiled_graph
from src.graph.nodes import init_nodes
from src.ingestion.chunker import LegalChunker
from src.ingestion.pdf_parser import PDFParser
from src.tools.vector_store import VectorStoreManager
from src.utils.config import settings


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def run_ingestion(rebuild: bool = False) -> VectorStoreManager:
    """
    Parse every PDF in settings.data_dir, chunk, and index into Chroma.

    Args:
        rebuild: When True, existing vectors are wiped before indexing.

    Returns:
        The initialised VectorStoreManager (ready for queries).
    """
    data_dir: Path = settings.data_dir
    if not data_dir.exists():
        logger.error("Data directory not found: %s", data_dir.resolve())
        sys.exit(1)

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        logger.error("No PDF files found in %s", data_dir.resolve())
        sys.exit(1)

    logger.info("Found %d PDF(s) in %s", len(pdf_files), data_dir.resolve())

    # Initialise vector store
    store = VectorStoreManager(
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
        embedding_device=settings.embedding_device,
    )

    if rebuild:
        logger.info("--rebuild requested: wiping existing collection")
        store.rebuild()
    else:
        store.load_or_create()
        if store.is_populated:
            logger.info(
                "Collection already contains %d chunks. "
                "Pass --rebuild to reindex from scratch.",
                store.count,
            )
            return store

    # Parse + chunk + index
    parser = PDFParser()
    chunker = LegalChunker(
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )

    total_chunks = 0
    for pdf_path in pdf_files:
        logger.info("── Processing %s", pdf_path.name)
        try:
            doc = parser.parse(pdf_path)
            chunks = chunker.chunk_document(doc)
            store.add_chunks(chunks)
            total_chunks += len(chunks)
            logger.info(
                "   %s → %d sections, %d chunks",
                pdf_path.name,
                len(doc.non_empty_sections),
                len(chunks),
            )
        except Exception:
            logger.exception("Failed to process %s — skipping", pdf_path.name)

    logger.info(
        "Ingestion complete. Total chunks indexed: %d  |  Collection size: %d",
        total_chunks,
        store.count,
    )
    return store


# ---------------------------------------------------------------------------
# Query — full multi-agent LangGraph pipeline
# ---------------------------------------------------------------------------

def run_query(question: str) -> None:
    store = VectorStoreManager(
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
        embedding_device=settings.embedding_device,
    ).load_or_create()

    if not store.is_populated:
        logger.error("Index is empty. Run `python main.py ingest` first.")
        sys.exit(1)

    logger.info("Initialising agents…")
    init_nodes(store)

    logger.info("Invoking RAG pipeline for: %r", question)
    state = compiled_graph.invoke({"user_query": question})

    width = 72
    print(f"\n{'─' * width}")
    print(f"  Query: {question}")
    print(f"{'─' * width}")
    print()
    print(state.get("final_answer", "(no answer returned)"))

    citations: list[dict] = state.get("citations", [])
    if citations:
        print(f"\n{'─' * width}")
        print("  Citations:")
        for i, c in enumerate(citations, start=1):
            print(
                f"  [{i}] {c.get('source', '?')} — {c.get('case_name', '?')}"
                f"  pp.{c.get('page_start', '?')}–{c.get('page_end', '?')}"
                f"  §{str(c.get('section', ''))[:50]}"
            )

    print(f"\n{'─' * width}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        description="Legal RAG pipeline — ingestion and query interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = root.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Parse PDFs and populate the vector index")
    ingest_p.add_argument(
        "--rebuild",
        action="store_true",
        help="Wipe existing index and reindex from scratch",
    )

    query_p = sub.add_parser("query", help="Run the full multi-agent RAG pipeline")
    query_p.add_argument("question", nargs="+", help="Question to ask")

    return root


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "ingest":
        run_ingestion(rebuild=args.rebuild)
    elif args.command == "query":
        run_query(" ".join(args.question))


if __name__ == "__main__":
    main()
