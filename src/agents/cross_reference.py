"""
CrossReferenceAgent — LangGraph create_react_agent for inter-document expansion.

Role:
  Given the passages already retrieved by RetrieverAgent, find corroborating
  or conflicting passages from OTHER source documents in the corpus.
  Produces cross_ref_chunks for the LegalAnalystAgent to score alongside
  the primary retrieved_chunks.

Why create_react_agent here (not direct bind_tools):
  The CrossReferenceAgent runs a variable number of tool calls — one per
  meaningful seed (case name or legal concept) extracted from the retrieved
  passages.  The ReAct loop naturally handles the "call tool → decide whether
  to call again → stop" cycle without us hardcoding the number of lookups.
  Groq + create_react_agent has confirmed stability (unlike Gemini).

Why NOT create_deep_agent:
  Same schema-injection issue as RetrieverAgent — see retriever.py.

Design:
  1. Extract seeds (case names + legal concepts) from retrieved_chunks.
  2. Format a HumanMessage listing the retrieved passages and seeds.
  3. create_react_agent loops: calls cross_reference_search per seed, stops
     when it has enough context.
  4. Collect all ToolMessage results, parse, deduplicate against already-seen
     chunk_ids, return CrossReferenceResult.
  5. call_with_backoff wraps the full agent.invoke() call.

Usage (standalone):
    # Requires a populated index: run `python main.py ingest` first.
    python -m src.agents.cross_reference

Usage (programmatic):
    store = VectorStoreManager(...).load_or_create()
    agent = build_cross_ref_agent(store)
    retrieved = [{"chunk_id": "...", "case_name": "...", ...}, ...]
    result = agent.expand(retrieved)
    for chunk in result.chunks:
        print(chunk)
"""

import json
import logging
import os
import sys
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.tools.vector_store import VectorStoreManager
from src.utils.config import settings
from src.utils.rate_limiter import call_with_backoff

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the CrossReferenceAgent in a legal document RAG system.

Your task: given a set of already-retrieved legal passages, use the
`cross_reference_search` tool to find ADDITIONAL passages from OTHER
source documents that either corroborate or conflict with what was retrieved.

Instructions:
- Call `cross_reference_search` once for each meaningful case name or legal
  concept listed in the input.
- Do NOT repeat a query you have already made.
- Stop calling the tool once you have covered the key cases and concepts.
- After finishing tool calls, briefly summarise what cross-references you found.
"""

# Max seeds extracted from retrieved_chunks to pass to the agent.
# Keeps the agent loop short enough to stay within Groq's free-tier TPM.
_MAX_SEEDS = 4

# Max tool-call iterations the ReAct loop is allowed to run.
_RECURSION_LIMIT = 12   # covers up to ~5 tool call rounds


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass
class CrossReferencedChunk:
    rank: int
    distance: float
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
    excerpt: str
    cross_ref_query: str    # which seed query surfaced this chunk


@dataclass
class CrossReferenceResult:
    seeds: list[str]                               # queries the agent actually ran
    chunks: list[CrossReferencedChunk] = field(default_factory=list)
    raw_agent_response: str = ""                   # final AI message, for debugging


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class CrossReferenceAgent:
    """
    ReAct agent that expands retrieved passages with cross-document links.

    The underlying create_react_agent loop:
      1. Receives a HumanMessage listing retrieved passages + seeds.
      2. Calls cross_reference_search for each seed.
      3. Generates a final summary message.
    """

    def __init__(self, react_agent, cross_ref_tool, model_str: str) -> None:
        self._agent = react_agent
        self._tool = cross_ref_tool
        self._model_str = model_str

    def expand(self, retrieved_chunks: list[dict]) -> CrossReferenceResult:
        """
        Find cross-referenced passages for the given retrieved chunks.

        Args:
            retrieved_chunks: Plain dicts from state["retrieved_chunks"].
                              Each must have keys: chunk_id, case_name,
                              legal_concepts (str or list), excerpt.

        Returns:
            CrossReferenceResult with new chunks not already in retrieved_chunks.
        """
        if not retrieved_chunks:
            logger.info("CrossReferenceAgent.expand — no retrieved chunks, skipping")
            return CrossReferenceResult(seeds=[])

        seeds = _extract_seeds(retrieved_chunks)
        seen_ids = {c.get("chunk_id", "") for c in retrieved_chunks}

        logger.info(
            "CrossReferenceAgent.expand — model=%s  seeds=%r",
            self._model_str,
            seeds,
        )

        user_message = _format_user_message(retrieved_chunks, seeds)
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        response: dict = call_with_backoff(
            self._agent.invoke,
            {"messages": messages},
            config={"recursion_limit": _RECURSION_LIMIT},
            max_attempts=4,
            base_wait=2.0,
            max_wait=30.0,
        )

        # Collect every ToolMessage — each contains one JSON batch of chunks
        all_chunks: list[CrossReferencedChunk] = []
        seeds_used: list[str] = []

        for msg in response.get("messages", []):
            if not isinstance(msg, ToolMessage):
                continue
            parsed, query_used = _parse_tool_message(msg)
            if query_used:
                seeds_used.append(query_used)
            for chunk in parsed:
                if chunk.chunk_id not in seen_ids:
                    all_chunks.append(chunk)
                    seen_ids.add(chunk.chunk_id)    # deduplicate across batches

        raw_response = _extract_last_ai_text(response.get("messages", []))

        logger.info(
            "CrossReferenceAgent.expand — %d new cross-ref chunks from %d tool calls",
            len(all_chunks),
            len(seeds_used),
        )
        return CrossReferenceResult(
            seeds=seeds_used,
            chunks=all_chunks,
            raw_agent_response=raw_response,
        )

    def invoke(self, retrieved_chunks: list[dict]) -> CrossReferenceResult:
        """Duck-type compatibility alias for expand()."""
        return self.expand(retrieved_chunks)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_cross_ref_agent(
    store: VectorStoreManager,
    model: str | None = None,
    top_k: int = 3,
) -> CrossReferenceAgent:
    """
    Construct a CrossReferenceAgent backed by the given VectorStoreManager.

    Args:
        store:  Populated VectorStoreManager.
        model:  LangChain init_chat_model string.
                Defaults to settings.cross_ref_model.
        top_k:  Chunks returned per cross_reference_search call (1–6).
                Lower than retriever's default — keeps token cost manageable.

    Returns:
        CrossReferenceAgent with .expand(retrieved_chunks) method.
    """
    llm_model = model or settings.cross_ref_model
    _configure_api_env(llm_model)
    top_k = max(1, min(top_k, 6))

    logger.info("Building CrossReferenceAgent — model=%s  top_k=%d", llm_model, top_k)

    # ---- Tool (closure over store and top_k) --------------------------------
    # Schema: single `query` parameter only.
    # The query_used tag is embedded in the JSON so _parse_tool_message can
    # recover which seed produced which chunks.

    @tool
    def cross_reference_search(query: str) -> str:
        """
        Search the legal document corpus for passages related to a case name
        or legal concept.  Use to find corroborating or conflicting passages
        from documents not yet retrieved.

        Args:
            query: A case name (e.g. "Macquarie Infrastructure Corp. v. Moab
                   Partners") or a legal concept (e.g. "omission liability",
                   "materiality standard", "scienter").

        Returns:
            JSON array of related document chunks with metadata and excerpts.
        """
        results = store.similarity_search_with_score(query, k=top_k)
        payload = {
            "query_used": query,
            "results": [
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
                    "excerpt": doc.page_content[:300],
                }
                for rank, (doc, distance) in enumerate(results, start=1)
                for meta in [doc.metadata]
            ],
        }
        logger.debug("cross_reference_search('%s') → %d results", query, len(payload["results"]))
        return json.dumps(payload, indent=2)

    # ---- Build the ReAct agent -----------------------------------------------
    llm = init_chat_model(llm_model)
    agent = create_react_agent(model=llm, tools=[cross_reference_search])

    logger.info("CrossReferenceAgent ready")
    return CrossReferenceAgent(agent, cross_reference_search, llm_model)


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def expand(agent: CrossReferenceAgent, retrieved_chunks: list[dict]) -> CrossReferenceResult:
    """Convenience wrapper around agent.expand(retrieved_chunks)."""
    return agent.expand(retrieved_chunks)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_seeds(retrieved_chunks: list[dict]) -> list[str]:
    """
    Pull unique case names and legal concepts from retrieved chunks.
    Caps at _MAX_SEEDS to limit the agent's tool-call iterations and
    stay within Groq free-tier token budgets.
    """
    seen: set[str] = set()
    seeds: list[str] = []

    for chunk in retrieved_chunks:
        # Case names first — highest signal for cross-referencing
        case = chunk.get("case_name", "").strip()
        if case and case not in ("Unknown", "") and case not in seen:
            seen.add(case)
            seeds.append(case)
            if len(seeds) >= _MAX_SEEDS:
                return seeds

    for chunk in retrieved_chunks:
        # Legal concepts as secondary seeds
        raw = chunk.get("legal_concepts", "")
        concepts = (
            [c.strip() for c in raw.split(",") if c.strip()]
            if isinstance(raw, str)
            else list(raw)
        )
        for concept in concepts:
            if concept not in seen:
                seen.add(concept)
                seeds.append(concept)
                if len(seeds) >= _MAX_SEEDS:
                    return seeds

    return seeds


def _format_user_message(retrieved_chunks: list[dict], seeds: list[str]) -> str:
    """Format the human message sent to the agent."""
    lines = [
        "The following passages have already been retrieved. "
        "Use cross_reference_search to find related passages from OTHER sources.\n",
        "── Already retrieved ───────────────────────────────────",
    ]
    for i, chunk in enumerate(retrieved_chunks[:5], start=1):
        concepts_raw = chunk.get("legal_concepts", "")
        concepts_str = (
            concepts_raw if isinstance(concepts_raw, str)
            else ", ".join(concepts_raw)
        )
        lines.append(
            f"[{i}] {chunk.get('source', '?')} — {chunk.get('case_name', '?')}"
            f"\n     Section : {str(chunk.get('section', ''))[:60]}"
            f"\n     Concepts: {concepts_str[:80]}"
            f"\n     Excerpt : {str(chunk.get('excerpt', ''))[:150]}"
        )

    lines += [
        "",
        "── Suggested search seeds ──────────────────────────────",
    ]
    for seed in seeds:
        lines.append(f"  • {seed}")

    lines += [
        "",
        "Call cross_reference_search for each seed above.",
        "Focus on finding passages that CORROBORATE or CONFLICT with what is "
        "already retrieved.",
    ]
    return "\n".join(lines)


def _parse_tool_message(
    msg: ToolMessage,
) -> tuple[list[CrossReferencedChunk], str]:
    """
    Parse one ToolMessage from cross_reference_search into typed chunks.
    Returns (chunks, query_used).  On any parse error returns ([], "").
    """
    content = msg.content
    if not isinstance(content, str):
        logger.warning("ToolMessage content is not a string — skipping")
        return [], ""
    try:
        payload: dict = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Could not parse ToolMessage content as JSON")
        return [], ""

    query_used: str = payload.get("query_used", "")
    chunks: list[CrossReferencedChunk] = []

    for item in payload.get("results", []):
        concepts_raw = item.get("legal_concepts", "")
        concepts = (
            [c.strip() for c in concepts_raw.split(",") if c.strip()]
            if isinstance(concepts_raw, str)
            else list(concepts_raw)
        )
        chunks.append(
            CrossReferencedChunk(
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
                cross_ref_query=query_used,
            )
        )
    return chunks, query_used


def _extract_last_ai_text(messages: list) -> str:
    """Return the content of the last AI message (the agent's summary)."""
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None) or getattr(msg, "role", None)
        if msg_type in ("ai", "assistant"):
            content = getattr(msg, "content", "")
            if content:
                return content
    return ""


def _configure_api_env(model_str: str) -> None:
    if model_str.startswith("openai:") and settings.openrouter_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openrouter_api_key)
        os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def _print_result(result: CrossReferenceResult, query: str) -> None:
    width = 72
    print(f"\n{'─' * width}")
    print(f"  Query (used as seed): {query}")
    print(f"  Seeds used by agent : {result.seeds}")
    print(f"{'─' * width}")

    if not result.chunks:
        print("\n  No cross-referenced chunks returned.")
        if result.raw_agent_response:
            print(f"\n  Agent response: {result.raw_agent_response[:300]}")
        return

    for chunk in result.chunks:
        tag = "  [HOLDING]" if chunk.is_holding else ""
        print(f"\n  [rank {chunk.rank}]  dist={chunk.distance:.4f}{tag}")
        print(f"       Source    : {chunk.source}  pp.{chunk.page_start}–{chunk.page_end}")
        print(f"       Case      : {chunk.case_name}  ({chunk.court}, {chunk.year})")
        print(f"       Section   : {chunk.section[:65]}")
        print(f"       Concepts  : {', '.join(chunk.legal_concepts) or '—'}")
        print(f"       Found via : {chunk.cross_ref_query!r}")
        print(f"       Excerpt   : {chunk.excerpt[:160].replace(chr(10), ' ')} …")

    print(f"\n{'─' * width}\n")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    seed_query = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "materiality standard Rule 10b-5 omission"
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

    # Simulate a small set of "already retrieved" chunks so the agent has
    # seeds to work from.  In production these come from state["retrieved_chunks"].
    dummy_retrieved = [
        {
            "chunk_id": "dummy-001",
            "source": "22-1165_10n2.pdf",
            "case_name": "Macquarie Infrastructure Corp. v. Moab Partners, L.P.",
            "section": "Opinion",
            "legal_concepts": "omission liability, materiality, Rule 10b-5",
            "excerpt": seed_query,
        }
    ]

    agent = build_cross_ref_agent(store)
    result = agent.expand(dummy_retrieved)
    _print_result(result, seed_query)
