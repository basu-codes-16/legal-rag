"""
RetrieverAgent — direct LangChain tool-calling, no DeepAgents.

WHY NOT DeepAgents here:
  create_deep_agent injects 6 built-in tools (write_todos, ls, read_file,
  write_file, execute, task) whose schemas fail Gemini's function-call
  validator (confirmed: github.com/langchain-ai/deepagents/issues/417).
  This manifests as finish_reason=STOP, output_tokens=0, tool_calls=[].
  DeepAgents is used in the Orchestrator and Synthesizer agents where its
  planning/filesystem capabilities add value.  The Retriever makes one
  deterministic tool call — it needs none of that overhead.

Design:
  1. Build LLM via init_chat_model.
  2. Bind vector_search as the only tool with tool_choice="required" so the
     model is forced to call it regardless of provider defaults.
  3. Single-shot invocation — no agent loop.  The RetrieverAgent is
     stateless and idempotent.

Usage (standalone):
    python -m src.agents.retriever "What is the materiality standard?"

Usage (programmatic):
    store  = VectorStoreManager(...).load_or_create()
    agent  = build_retriever_agent(store)
    result = agent.retrieve("What did the court hold in Macquarie?")
    # or use the module-level helper:
    result = retrieve(agent, "What did the court hold in Macquarie?")
"""

import json
import logging
import os
import sys
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from src.tools.vector_store import VectorStoreManager
from src.utils.config import settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the RetrieverAgent in a legal document RAG system.
You have one tool: `vector_search`.
When given a query, you MUST call `vector_search` with the query text.
After the tool returns, report the results to the user verbatim.
"""

# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass
class RetrievedChunk:
    rank: int
    distance: float          # Chroma L2 distance — lower means more similar
    source: str
    chunk_id: str
    case_name: str
    court: str
    year: int
    section: str
    page_start: int
    page_end: int
    legal_concepts: list[str]
    is_holding: bool
    excerpt: str             # first 400 chars of chunk text


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    raw_tool_output: str = ""      # raw JSON string from vector_search

    @property
    def top_chunk(self) -> RetrievedChunk | None:
        return self.chunks[0] if self.chunks else None


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class RetrieverAgent:
    """
    Thin wrapper around a tool-bound LLM.

    The LLM is bound with tool_choice="required" so it always invokes
    vector_search, regardless of whether the provider defaults to "auto".
    """

    def __init__(self, llm_with_tools, vector_search_tool, model_str: str) -> None:
        self._llm = llm_with_tools
        self._tool = vector_search_tool
        self._model_str = model_str

    def retrieve(self, query: str) -> RetrievalResult:
        """Execute a single retrieval cycle for the given query."""
        logger.info("RetrieverAgent.retrieve — model=%s  query=%r", self._model_str, query)

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=query),
        ]

        # Step 1: LLM decides which tool to call (always vector_search due to tool_choice)
        response = self._llm.invoke(messages)

        if not response.tool_calls:
            logger.error(
                "Model did not produce a tool call. "
                "finish_reason=%s  output_tokens=%s",
                response.response_metadata.get("finish_reason"),
                response.usage_metadata.get("output_tokens") if response.usage_metadata else "?",
            )
            return RetrievalResult(query=query)

        # Step 2: Execute the tool call locally (no round-trip to LLM needed)
        tool_call = response.tool_calls[0]
        logger.debug("Tool call: name=%s  args=%s", tool_call["name"], tool_call["args"])

        raw_json: str = self._tool.invoke(tool_call["args"])

        # Step 3: Parse into typed objects
        chunks = _parse_chunks(raw_json)
        return RetrievalResult(
            query=query,
            chunks=chunks,
            raw_tool_output=raw_json,
        )

    # Make it duck-type compatible with LangChain runnables
    def invoke(self, query: str) -> RetrievalResult:
        return self.retrieve(query)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_retriever_agent(
    store: VectorStoreManager,
    model: str | None = None,
    top_k: int = 5,
) -> RetrieverAgent:
    """
    Construct a RetrieverAgent backed by the given VectorStoreManager.

    Args:
        store:   Populated VectorStoreManager (call load_or_create first).
        model:   LangChain init_chat_model string, e.g. "groq:llama-3.1-8b-instant"
                 or "google_genai:gemini-2.5-flash".
                 Defaults to settings.retriever_model, then auto-detects from keys.
        top_k:   Number of chunks to return per query (1–10).

    Returns:
        RetrieverAgent with .retrieve(query) and .invoke(query) methods.
    """
    llm_model = model or _resolve_model()
    _configure_api_env(llm_model)
    top_k = max(1, min(top_k, 10))

    logger.info("Building RetrieverAgent — model=%s  top_k=%d", llm_model, top_k)

    # ---- Tool definition (closure over store and top_k) ----
    # Deliberately simple schema: only `query` is exposed.
    # Hiding `k` avoids potential schema issues with providers that are strict
    # about default values, and makes the tool unambiguous to call.

    @tool
    def vector_search(query: str) -> str:
        """
        Search the legal document corpus for the most semantically relevant chunks.

        Args:
            query: Natural language query. Legal terminology is understood.

        Returns:
            JSON array of ranked document chunks with metadata and a text excerpt.
        """
        results = store.similarity_search_with_score(query, k=top_k)

        payload = []
        for rank, (doc, distance) in enumerate(results, start=1):
            meta = doc.metadata
            payload.append(
                {
                    "rank": rank,
                    "distance": round(float(distance), 6),
                    "source": meta.get("source", ""),
                    "chunk_id": meta.get("chunk_id", ""),
                    "case_name": meta.get("case_name", ""),
                    "court": meta.get("court", ""),
                    "year": meta.get("year", 0),
                    "section": meta.get("section", ""),
                    "page_start": meta.get("page_start", 0),
                    "page_end": meta.get("page_end", 0),
                    "legal_concepts": meta.get("legal_concepts", ""),
                    "is_holding": meta.get("is_holding", False),
                    "excerpt": doc.page_content[:400],
                }
            )

        logger.debug("vector_search('%s') → %d results", query, len(payload))
        return json.dumps(payload, indent=2)

    # ---- Bind tool with forced invocation ----
    # tool_choice="required":
    #   Groq    → forces a function call on every turn
    #   Gemini  → maps to tool_config.function_calling_config.mode = ANY
    #   OpenAI  → {"type": "function"} override
    llm = init_chat_model(llm_model)
    llm_with_tools = llm.bind_tools([vector_search], tool_choice="required")

    logger.info("RetrieverAgent ready")
    return RetrieverAgent(llm_with_tools, vector_search, llm_model)


# ---------------------------------------------------------------------------
# Module-level convenience wrapper (keeps old call sites working)
# ---------------------------------------------------------------------------


def retrieve(agent: RetrieverAgent, query: str) -> RetrievalResult:
    """Convenience wrapper around agent.retrieve(query)."""
    return agent.retrieve(query)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _parse_chunks(raw_json: str) -> list[RetrievedChunk]:
    try:
        items: list[dict] = json.loads(raw_json)
    except json.JSONDecodeError:
        logger.warning("Could not parse tool output as JSON")
        return []

    chunks = []
    for item in items:
        concepts_raw = item.get("legal_concepts", "")
        concepts = (
            [c.strip() for c in concepts_raw.split(",") if c.strip()]
            if isinstance(concepts_raw, str)
            else list(concepts_raw)
        )
        chunks.append(
            RetrievedChunk(
                rank=item.get("rank", 0),
                distance=item.get("distance", 0.0),
                source=item.get("source", ""),
                chunk_id=item.get("chunk_id", ""),
                case_name=item.get("case_name", ""),
                court=item.get("court", ""),
                year=item.get("year", 0),
                section=item.get("section", ""),
                page_start=item.get("page_start", 0),
                page_end=item.get("page_end", 0),
                legal_concepts=concepts,
                is_holding=bool(item.get("is_holding", False)),
                excerpt=item.get("excerpt", ""),
            )
        )
    return chunks


def _resolve_model() -> str:
    """Pick a model string, preferring explicit config then available API keys."""
    if settings.retriever_model:
        return settings.retriever_model
    if settings.groq_api_key:
        return "groq:llama-3.1-8b-instant"
    if settings.gemini_api_key:
        return "google_genai:gemini-1.5-flash"
    if settings.openrouter_api_key:
        return "openai:google/gemma-2-9b-it"
    raise EnvironmentError(
        "No LLM API key configured. Set GROQ_API_KEY, GEMINI_API_KEY, or "
        "OPENROUTER_API_KEY in your .env file."
    )


def _configure_api_env(model_str: str) -> None:
    """Set provider-specific env vars that LangChain reads at init time."""
    if model_str.startswith("openai:") and settings.openrouter_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openrouter_api_key)
        os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def _print_result(result: RetrievalResult) -> None:
    width = 72
    print(f"\n{'─' * width}")
    print(f"  Query : {result.query}")
    print(f"{'─' * width}")

    if not result.chunks:
        print("\n  No chunks returned.")
        return

    for chunk in result.chunks:
        tag = "  [HOLDING]" if chunk.is_holding else ""
        print(f"\n  [{chunk.rank}]  dist={chunk.distance:.4f}{tag}")
        print(f"       Source  : {chunk.source}  pp.{chunk.page_start}–{chunk.page_end}")
        print(f"       Case    : {chunk.case_name}  ({chunk.court}, {chunk.year})")
        print(f"       Section : {chunk.section[:65]}")
        print(f"       Concepts: {', '.join(chunk.legal_concepts) or '—'}")
        print(f"       Excerpt : {chunk.excerpt[:180].replace(chr(10), ' ')} …")

    print(f"\n{'─' * width}\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    query = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "What is the materiality standard for risk factor disclosures?"
    )

    store = VectorStoreManager(
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
        embedding_device=settings.embedding_device,
    ).load_or_create()

    if not store.is_populated:
        print("Index is empty. Run: python main.py ingest")
        sys.exit(1)

    agent = build_retriever_agent(store)
    result = retrieve(agent, query)
    _print_result(result)
