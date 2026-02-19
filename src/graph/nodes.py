"""
LangGraph node functions — one per agent.

Each function signature is:  (state: RAGState) -> dict
The returned dict contains ONLY the keys this node owns.
LangGraph merges it into the shared state automatically.

Initialisation requirement:
  Call init_nodes(store) once before invoking the compiled graph.
  This builds stateful agent instances (those that hold an LLM + tool binding)
  and caches them as module-level singletons.

Provider assignments (enforced in real implementations):
  OrchestratorAgent   → groq:llama-3.3-70b   via create_deep_agent          ✓ LIVE
  RetrieverAgent      → groq:llama-3.1-8b     via bind_tools (direct)        ✓ LIVE
  CrossReferenceAgent → groq:llama-3.1-8b     via create_react_agent    ✓ LIVE
  LegalAnalystAgent   → groq:llama-3.3-70b    via create_react_agent    ✓ LIVE
  SynthesizerAgent    → groq:llama-3.3-70b    via plain llm.invoke()          ✓ LIVE
"""

import dataclasses
import json
import logging
import re

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.analyst import (
    AnalysisResult,
    LegalAnalystAgent,
    build_analyst_agent,
)
from src.agents.orchestrator import (
    OrchestrationResult,
    OrchestratorAgent,
    build_orchestrator_agent,
)
from src.agents.synthesizer import (
    SynthesisResult,
    SynthesizerAgent,
    build_synthesizer_agent,
)
from src.agents.cross_reference import (
    CrossReferenceAgent,
    CrossReferenceResult,
    build_cross_ref_agent,
)
from src.agents.retriever import RetrieverAgent, RetrievalResult, build_retriever_agent
from src.graph.state import RAGState
from src.tools.vector_store import VectorStoreManager
from src.utils.config import settings
from src.utils.rate_limiter import call_with_backoff

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level agent singletons
# Populated by init_nodes(); read-only after that.
# ---------------------------------------------------------------------------

_orchestrator_agent: OrchestratorAgent | None = None
_retriever_agent: RetrieverAgent | None = None
_cross_ref_agent: CrossReferenceAgent | None = None
_analyst_agent: LegalAnalystAgent | None = None
_synthesizer_agent: SynthesizerAgent | None = None
_rewrite_llm: BaseChatModel | None = None


def init_nodes(store: VectorStoreManager) -> None:
    """
    Build and cache all stateful node dependencies.

    Must be called once before compiled_graph.invoke().
    Idempotent — calling twice replaces the cached agents (useful in tests).

    Args:
        store: Populated VectorStoreManager (load_or_create already called).
    """
    global _orchestrator_agent, _retriever_agent, _cross_ref_agent
    global _analyst_agent, _synthesizer_agent, _rewrite_llm
    _orchestrator_agent = build_orchestrator_agent(
        model=settings.orchestrator_model,
    )
    _retriever_agent = build_retriever_agent(
        store,
        model=settings.retriever_model,
    )
    _cross_ref_agent = build_cross_ref_agent(
        store,
        model=settings.cross_ref_model,
    )
    _analyst_agent = build_analyst_agent(
        store,
        model=settings.analyst_model,
    )
    _synthesizer_agent = build_synthesizer_agent(
        store,
        model=settings.synthesizer_model,
    )
    # Lightweight LLM for the query-rewrite node (no agent loop needed)
    _rewrite_llm = init_chat_model(settings.retriever_model)
    logger.info(
        "init_nodes complete — Orchestrator(%s) Retriever(%s) CrossRef(%s) "
        "Analyst(%s) Synthesizer(%s) Rewriter(%s)",
        settings.orchestrator_model,
        settings.retriever_model,
        settings.cross_ref_model,
        settings.analyst_model,
        settings.synthesizer_model,
        settings.retriever_model,
    )


# ---------------------------------------------------------------------------
# Node 1 — OrchestratorAgent                                         ✓ LIVE
# Decomposes query via create_deep_agent (Python 3.11+) or
# create_react_agent fallback.  Uses finalize_plan structured output.
# ---------------------------------------------------------------------------

def orchestrator_node(state: RAGState) -> dict:
    """
    Owns: sub_queries, retrieval_strategy, query_plan, rewritten_query
    Reads: user_query
    """
    if _orchestrator_agent is None:
        raise RuntimeError(
            "OrchestratorAgent not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    user_query: str = state.get("user_query", "")
    if not user_query.strip():
        logger.error("[orchestrator] No user_query in state")
        return {
            "sub_queries": [],
            "retrieval_strategy": "cross_doc",
            "query_plan": "",
            "rewritten_query": "",
            "error": "No user_query provided",
        }

    logger.info("[orchestrator] query=%r", user_query)

    result: OrchestrationResult = call_with_backoff(
        _orchestrator_agent.plan,
        user_query,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    logger.info(
        "[orchestrator] → strategy=%s  sub_queries=%d  rewritten=%r",
        result.retrieval_strategy,
        len(result.sub_queries),
        result.rewritten_query,
    )
    return {
        "sub_queries": result.sub_queries,
        "retrieval_strategy": result.retrieval_strategy,
        "query_plan": result.query_plan,
        "rewritten_query": result.rewritten_query,
    }


# ---------------------------------------------------------------------------
# Node 2 — RetrieverAgent                                            ✓ LIVE
# Executes semantic retrieval via bind_tools + tool_choice="required".
# No DeepAgents — see src/agents/retriever.py for the rationale.
# ---------------------------------------------------------------------------

def retriever_node(state: RAGState) -> dict:
    """
    Owns: retrieved_chunks
    Reads: rewritten_query (preferred) or user_query
    """
    if _retriever_agent is None:
        raise RuntimeError(
            "RetrieverAgent not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    # Prefer the rewritten query if the rewrite loop has already run
    query: str = state.get("rewritten_query") or state.get("user_query", "")
    if not query.strip():
        logger.error("[retriever] No query in state — aborting retrieval")
        return {"retrieved_chunks": [], "error": "No query available for retrieval"}

    logger.info("[retriever] query=%r", query)

    result: RetrievalResult = call_with_backoff(
        _retriever_agent.retrieve,
        query,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    # Convert dataclasses → plain dicts so state stays JSON-serialisable
    # (required for LangGraph checkpointing and clean cross-node passing)
    chunks_as_dicts: list[dict] = [dataclasses.asdict(c) for c in result.chunks]

    logger.info("[retriever] → %d chunks", len(chunks_as_dicts))
    return {"retrieved_chunks": chunks_as_dicts}


# ---------------------------------------------------------------------------
# Node 3 — CrossReferenceAgent                                       ✓ LIVE
# Expands retrieved chunks via a ReAct loop over cross_reference_search.
# ---------------------------------------------------------------------------

def cross_ref_node(state: RAGState) -> dict:
    """
    Owns: cross_ref_chunks
    Reads: retrieved_chunks
    """
    if _cross_ref_agent is None:
        raise RuntimeError(
            "CrossReferenceAgent not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    retrieved: list[dict] = state.get("retrieved_chunks", [])
    if not retrieved:
        logger.info("[cross_ref] No retrieved chunks — returning empty cross_ref_chunks")
        return {"cross_ref_chunks": []}

    logger.info("[cross_ref] Expanding %d retrieved chunks", len(retrieved))

    result: CrossReferenceResult = call_with_backoff(
        _cross_ref_agent.expand,
        retrieved,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    # CrossReferencedChunk is a dataclass — serialise to plain dicts for state
    chunks_as_dicts: list[dict] = [dataclasses.asdict(c) for c in result.chunks]

    logger.info(
        "[cross_ref] → %d new chunks from %d seed queries",
        len(chunks_as_dicts),
        len(result.seeds),
    )
    return {"cross_ref_chunks": chunks_as_dicts}


# ---------------------------------------------------------------------------
# Node 4 — LegalAnalystAgent                                         ✓ LIVE
# Scores and ranks retrieved passages via score_passage tool calls.
# Uses "structured output via tool calling" — data extracted from AIMessage.
# ---------------------------------------------------------------------------

def analyst_node(state: RAGState) -> dict:
    """
    Owns: analyzed_passages, confidence_score
    Reads: retrieved_chunks, cross_ref_chunks, sub_queries
    """
    if _analyst_agent is None:
        raise RuntimeError(
            "LegalAnalystAgent not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    retrieved: list[dict] = state.get("retrieved_chunks", [])
    cross_ref: list[dict] = state.get("cross_ref_chunks", [])
    # Fall back to user_query if orchestrator hasn't set sub_queries yet
    sub_queries: list[str] = state.get("sub_queries") or [state.get("user_query", "")]

    total_chunks = len(retrieved) + len(cross_ref)
    if total_chunks == 0:
        logger.info("[analyst] No chunks to analyze — returning zero confidence")
        return {"analyzed_passages": [], "confidence_score": 0.0}

    logger.info(
        "[analyst] Analyzing %d total chunks (%d retrieved, %d cross-ref)",
        total_chunks,
        len(retrieved),
        len(cross_ref),
    )

    result: AnalysisResult = call_with_backoff(
        _analyst_agent.analyze,
        retrieved,
        cross_ref,
        sub_queries,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    # Convert ScoredPassage dataclasses → plain dicts (AnalyzedPassage TypedDict)
    passages_as_dicts: list[dict] = [dataclasses.asdict(p) for p in result.analyzed_passages]

    logger.info(
        "[analyst] → %d passages scored, confidence=%.2f",
        len(passages_as_dicts),
        result.confidence_score,
    )
    return {
        "analyzed_passages": passages_as_dicts,
        "confidence_score": result.confidence_score,
    }


# ---------------------------------------------------------------------------
# Node 5 — QueryRewriteNode                                          ✓ LIVE
# Plain llm.invoke() — no agent loop.  Outputs JSON sub_queries +
# rewritten_query when analyst confidence is below CONFIDENCE_THRESHOLD.
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM_PROMPT = """\
You are the QueryRewriteNode in a legal document RAG system.

The previous retrieval attempt returned insufficient results.  Your task is
to rewrite the sub-queries to improve recall.

Rules:
- Output ONLY valid JSON with this exact schema (no surrounding text):
  {"sub_queries": ["question 1", "question 2"], "rewritten_query": "search query"}
- sub_queries: 1–3 focused questions using DIFFERENT keywords from the previous attempt.
- rewritten_query: a single precise search phrase with specific legal terminology.
- Do not repeat or paraphrase the previous sub-queries.
"""


def _format_rewrite_message(
    user_query: str,
    prev_queries: list[str],
    analyzed_passages: list[dict],
    confidence: float,
) -> str:
    """Format the user message for the rewrite LLM call."""
    top_score = max(
        (float(p.get("relevance_score", 0.0)) for p in analyzed_passages),
        default=0.0,
    )
    lines = [
        f"Original question: {user_query}",
        "",
        "Previous sub-queries (returned insufficient results):",
    ]
    for q in prev_queries:
        lines.append(f"  - {q}")
    lines += [
        "",
        f"Retrieval confidence: {confidence:.2f} (target: ≥0.6)",
        f"Passages scored: {len(analyzed_passages)}  (top score: {top_score:.2f})",
        "",
        "Rewrite the sub-queries using different legal terminology.",
        'Output ONLY valid JSON: {"sub_queries": [...], "rewritten_query": "..."}',
    ]
    return "\n".join(lines)


def _parse_rewrite_response(content: str, fallback: str) -> tuple[list[str], str]:
    """Parse JSON from the rewrite LLM response.  Falls back gracefully."""
    # Try direct JSON parse (model followed instructions exactly)
    try:
        data = json.loads(content.strip())
        if isinstance(data, dict):
            sq = data.get("sub_queries", [])
            rq = str(data.get("rewritten_query", fallback) or fallback)
            if isinstance(sq, list) and sq:
                return sq, rq
    except (json.JSONDecodeError, ValueError):
        pass

    # Try extracting a JSON block from a longer response
    match = re.search(r'\{[^{}]*"sub_queries"[^{}]*\}', content, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            sq = data.get("sub_queries", [])
            rq = str(data.get("rewritten_query", fallback) or fallback)
            if isinstance(sq, list) and sq:
                return sq, rq
        except (json.JSONDecodeError, ValueError):
            pass

    logger.warning("[query_rewrite] Could not parse JSON response — passthrough")
    return [fallback], fallback


def query_rewrite_node(state: RAGState) -> dict:
    """
    Owns: sub_queries (overwrite), rewritten_query, rewrite_count
    Reads: user_query, sub_queries, analyzed_passages, confidence_score
    """
    if _rewrite_llm is None:
        raise RuntimeError(
            "Rewrite LLM not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    user_query: str = state.get("user_query", "")
    prev_queries: list[str] = state.get("sub_queries") or [user_query]
    passages: list[dict] = state.get("analyzed_passages", [])
    confidence: float = float(state.get("confidence_score", 0.0))
    rewrite_count: int = state.get("rewrite_count", 0) + 1

    logger.info(
        "[query_rewrite] rewrite #%d  confidence=%.2f  prev_queries=%d",
        rewrite_count,
        confidence,
        len(prev_queries),
    )

    user_msg = _format_rewrite_message(user_query, prev_queries, passages, confidence)
    messages = [
        SystemMessage(content=_REWRITE_SYSTEM_PROMPT),
        HumanMessage(content=user_msg),
    ]

    response = call_with_backoff(
        _rewrite_llm.invoke,
        messages,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    content: str = getattr(response, "content", str(response))
    new_queries, rewritten = _parse_rewrite_response(content, user_query)

    logger.info(
        "[query_rewrite] → %d new sub_queries, rewritten=%r",
        len(new_queries),
        rewritten,
    )
    return {
        "sub_queries": new_queries,
        "rewritten_query": rewritten,
        "rewrite_count": rewrite_count,
    }


# ---------------------------------------------------------------------------
# Node 6 — SynthesizerAgent                                          ✓ LIVE
# Generates the final grounded answer with inline [N] citations.
# Plain llm.invoke() — NO tool binding, NO agent loop.
# ---------------------------------------------------------------------------

def synthesizer_node(state: RAGState) -> dict:
    """
    Owns: final_answer, citations
    Reads: user_query, sub_queries, analyzed_passages, error
    """
    if _synthesizer_agent is None:
        raise RuntimeError(
            "SynthesizerAgent not initialised. "
            "Call init_nodes(store) before invoking the graph."
        )

    user_query: str = state.get("user_query", "")
    passages: list[dict] = state.get("analyzed_passages", [])
    sub_queries: list[str] = state.get("sub_queries") or [user_query]
    error: str | None = state.get("error")

    logger.info(
        "[synthesizer] %d passages  sub_queries=%d  error=%r",
        len(passages),
        len(sub_queries),
        error,
    )

    result: SynthesisResult = call_with_backoff(
        _synthesizer_agent.synthesize,
        user_query,
        passages,
        sub_queries,
        error,
        max_attempts=4,
        base_wait=2.0,
        max_wait=30.0,
    )

    logger.info(
        "[synthesizer] → answer_len=%d  citations=%d",
        len(result.final_answer),
        len(result.citations),
    )
    return {
        "final_answer": result.final_answer,
        "citations": result.citations,
    }
