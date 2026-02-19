"""
LegalAnalystAgent — ReAct agent for passage relevance scoring.

Role:
  Given all retrieved passages (retrieved_chunks + cross_ref_chunks), score each
  one for relevance to the sub-queries and extract key legal propositions.
  Produces analyzed_passages (scored list) and confidence_score (0.0–1.0).

Why create_react_agent here:
  The analyst must assess a variable number of passages and decide which are
  worth scoring.  The ReAct loop handles the "read passages → call score_passage
  → decide whether to continue" cycle cleanly.  Using groq:llama-3.3-70b
  gives stronger reasoning for legal analysis than the 8b model.

Why NOT create_deep_agent:
  Same DeepAgents schema-injection issue — see retriever.py for details.

Scoring mechanism — "structured output via tool calling":
  1. The LLM calls score_passage with its relevance judgment as tool call args.
  2. The tool validates and returns a short confirmation string.
  3. After agent.invoke() completes, we extract the scoring data from
     AIMessage.tool_calls (not from ToolMessages) and merge with chunk metadata.
  This avoids any mutable closure state in the tool definition and keeps the
  tool schema minimal and stable across providers.

Confidence score formula:
  mean(top-3 relevance scores) + 0.05 bonus if any holding scores >= 0.6.
  Drives analyst_routing: < 0.6 → query_rewrite; >= 0.6 → synthesizer.

Usage (standalone):
    # Requires a populated index: run `python main.py ingest` first.
    python -m src.agents.analyst

Usage (programmatic):
    agent = build_analyst_agent(store)
    result = agent.analyze(retrieved_chunks, cross_ref_chunks, sub_queries)
    for p in result.analyzed_passages:
        print(p.chunk_id, p.relevance_score, p.key_proposition)
"""

import logging
import os
import sys
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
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
You are the LegalAnalystAgent in a legal document RAG system.

Your task: assess the relevance of retrieved legal passages to the user's
sub-queries and extract key legal propositions.

Instructions:
- Read ALL passages in the input carefully.
- For EACH passage with relevance_score >= 0.3, call `score_passage` with:
    chunk_id        : copy exactly from the passage header (e.g. "abc123-0")
    relevance_score : 0.0–1.0 — how directly this addresses the sub-queries
    key_proposition : one-sentence statement of the core legal principle
    is_holding      : True ONLY if this is the court's actual ruling (not dicta)
    legal_concepts  : list of specific legal concepts addressed
- Score ALL passages that have any relevance; do not skip borderline cases.
- After all tool calls, provide a 1–2 sentence confidence summary.
"""

# Max chunks forwarded to the agent (token budget: ~1500 tokens per call on 70b).
_MAX_CHUNKS_TO_ANALYZE = 12

# Excerpt chars fed to the agent per passage.
_EXCERPT_LEN = 200

# Max ReAct loop steps (each step = one agent turn or one tool turn).
# With batched tool calls (all scorings in one round) this is 3 steps.
# Use 30 to accommodate sequential scoring if the model doesn't batch.
_RECURSION_LIMIT = 30


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass
class ScoredPassage:
    """
    One passage scored by LegalAnalystAgent.

    Field names match the AnalyzedPassage TypedDict in src/graph/state.py so
    that dataclasses.asdict(scored_passage) produces a valid AnalyzedPassage dict.
    """

    chunk_id: str
    source: str
    case_name: str
    section: str
    page_start: int
    page_end: int
    relevance_score: float       # 0.0–1.0, assigned by the agent
    key_proposition: str         # one-sentence legal point extracted by the agent
    legal_concepts: list[str]
    is_holding: bool
    excerpt: str


@dataclass
class AnalysisResult:
    analyzed_passages: list[ScoredPassage] = field(default_factory=list)
    confidence_score: float = 0.0
    raw_agent_response: str = ""   # final AI summary message, for debugging


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class LegalAnalystAgent:
    """
    ReAct agent that scores retrieved passages for legal relevance.

    The scoring mechanism uses "structured output via tool calling":
    - The LLM calls score_passage with its relevance judgment as arguments.
    - The tool validates and returns a short confirmation.
    - We extract the actual scoring data from AIMessage.tool_calls after the
      agent run completes, then merge with chunk metadata from the input.
    """

    def __init__(self, react_agent, score_tool, model_str: str) -> None:
        self._agent = react_agent
        self._tool = score_tool
        self._model_str = model_str

    def analyze(
        self,
        retrieved_chunks: list[dict],
        cross_ref_chunks: list[dict],
        sub_queries: list[str],
    ) -> AnalysisResult:
        """
        Score all retrieved passages for relevance to the sub-queries.

        Args:
            retrieved_chunks:  Plain dicts from state["retrieved_chunks"].
            cross_ref_chunks:  Plain dicts from state["cross_ref_chunks"].
            sub_queries:       Sub-queries from the orchestrator.

        Returns:
            AnalysisResult with scored passages and aggregate confidence score.
        """
        all_chunks = retrieved_chunks + cross_ref_chunks
        if not all_chunks:
            logger.info("LegalAnalystAgent.analyze — no chunks, returning 0 confidence")
            return AnalysisResult()

        chunks_by_id: dict[str, dict] = {c.get("chunk_id", ""): c for c in all_chunks}

        logger.info(
            "LegalAnalystAgent.analyze — model=%s  chunks=%d  sub_queries=%d",
            self._model_str,
            len(all_chunks),
            len(sub_queries),
        )

        user_message = _format_analyst_message(all_chunks, sub_queries)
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

        # Extract scored passages from AIMessage.tool_calls.
        # The scoring data is in the CALL ARGUMENTS (what the LLM decided),
        # not in the tool return values (ToolMessages).
        analyzed = _parse_score_calls(response.get("messages", []), chunks_by_id)
        confidence = _compute_confidence(analyzed)
        raw_response = _extract_last_ai_text(response.get("messages", []))

        logger.info(
            "LegalAnalystAgent.analyze — %d passages scored, confidence=%.2f",
            len(analyzed),
            confidence,
        )
        return AnalysisResult(
            analyzed_passages=analyzed,
            confidence_score=confidence,
            raw_agent_response=raw_response,
        )

    def invoke(
        self,
        retrieved_chunks: list[dict],
        cross_ref_chunks: list[dict],
        sub_queries: list[str],
    ) -> AnalysisResult:
        """Duck-type compatibility alias for analyze()."""
        return self.analyze(retrieved_chunks, cross_ref_chunks, sub_queries)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_analyst_agent(
    store: VectorStoreManager,
    model: str | None = None,
) -> LegalAnalystAgent:
    """
    Construct a LegalAnalystAgent.

    Args:
        store:  VectorStoreManager — not used for retrieval here but kept for
                interface symmetry with other build_* factories and for possible
                future use (e.g. fetching full chunk text by ID).
        model:  LangChain init_chat_model string.
                Defaults to settings.analyst_model.

    Returns:
        LegalAnalystAgent with .analyze(retrieved, cross_ref, sub_queries) method.
    """
    llm_model = model or settings.analyst_model
    _configure_api_env(llm_model)

    logger.info("Building LegalAnalystAgent — model=%s", llm_model)

    # ---- Tool definition -----------------------------------------------
    # "Structured output via tool calling" pattern.
    # The LLM calls this with its relevance judgment as arguments.
    # The tool validates the score range and returns a confirmation string.
    # We parse the actual scoring data from AIMessage.tool_calls in analyze().

    @tool
    def score_passage(
        chunk_id: str,
        relevance_score: float,
        key_proposition: str,
        is_holding: bool,
        legal_concepts: list[str],
    ) -> str:
        """
        Record your relevance assessment for a retrieved passage.

        Call this for EACH passage you consider relevant (relevance_score >= 0.3).

        Args:
            chunk_id:         The exact chunk_id from the passage header.
            relevance_score:  0.0 (irrelevant) to 1.0 (directly answers the query).
                              0.3–0.5 = tangentially relevant, 0.6–0.8 = on-point,
                              0.9–1.0 = directly answers the sub-query.
            key_proposition:  One-sentence statement of the core legal principle.
            is_holding:       True only if this is the court's actual ruling (not dicta).
            legal_concepts:   Legal concepts this passage addresses.

        Returns:
            Confirmation that the assessment has been recorded.
        """
        score = max(0.0, min(1.0, float(relevance_score)))
        logger.debug("score_passage called: chunk_id=%r  score=%.2f", chunk_id, score)
        return f"Recorded: {chunk_id!r} → relevance={score:.2f}"

    # ---- Build the ReAct agent -----------------------------------------------
    llm = init_chat_model(llm_model)
    agent = create_react_agent(model=llm, tools=[score_passage])

    logger.info("LegalAnalystAgent ready")
    return LegalAnalystAgent(agent, score_passage, llm_model)


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def analyze(
    agent: LegalAnalystAgent,
    retrieved_chunks: list[dict],
    cross_ref_chunks: list[dict],
    sub_queries: list[str],
) -> AnalysisResult:
    """Convenience wrapper around agent.analyze(...)."""
    return agent.analyze(retrieved_chunks, cross_ref_chunks, sub_queries)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _format_analyst_message(all_chunks: list[dict], sub_queries: list[str]) -> str:
    """Format the HumanMessage sent to the analyst agent."""
    lines = [
        "Assess the relevance of the passages below to the sub-queries.",
        "Call `score_passage` for each passage with relevance_score >= 0.3.\n",
        "── Sub-queries ──────────────────────────────────────────",
    ]
    for i, q in enumerate(sub_queries or ["(no sub-query provided)"], start=1):
        lines.append(f"  {i}. {q}")

    lines += [
        "",
        "── Passages to assess ───────────────────────────────────",
    ]

    capped = all_chunks[:_MAX_CHUNKS_TO_ANALYZE]
    for i, chunk in enumerate(capped, start=1):
        concepts_raw = chunk.get("legal_concepts", "")
        concepts_str = (
            concepts_raw if isinstance(concepts_raw, str)
            else ", ".join(concepts_raw)
        )
        holding_tag = "  [HOLDING]" if chunk.get("is_holding") else ""
        lines.append(
            f"\n[{i}]  chunk_id={chunk.get('chunk_id', '?')!r}{holding_tag}"
            f"\n     Source  : {chunk.get('source', '?')}"
            f"\n     Case    : {chunk.get('case_name', '?')}"
            f"\n     Section : {str(chunk.get('section', ''))[:60]}"
            f"\n     Concepts: {concepts_str[:80]}"
            f"\n     Excerpt : {str(chunk.get('excerpt', ''))[:_EXCERPT_LEN]}"
        )

    if len(all_chunks) > _MAX_CHUNKS_TO_ANALYZE:
        omitted = len(all_chunks) - _MAX_CHUNKS_TO_ANALYZE
        lines.append(f"\n[{omitted} additional passage(s) omitted — token budget]")

    lines += [
        "",
        "Call `score_passage` for EACH relevant passage.",
        "After scoring, provide a brief confidence summary.",
    ]
    return "\n".join(lines)


def _parse_score_calls(
    messages: list,
    chunks_by_id: dict[str, dict],
) -> list[ScoredPassage]:
    """
    Extract ScoredPassage objects from AIMessage.tool_calls.

    The LLM's relevance judgment is in the tool call ARGUMENTS (not in the
    ToolMessage return values), so we iterate AIMessages and inspect tool_calls.
    Chunk metadata (source, page numbers, etc.) is looked up from chunks_by_id.
    """
    passages: list[ScoredPassage] = []
    seen_ids: set[str] = set()

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        for tc in getattr(msg, "tool_calls", []) or []:
            if tc.get("name") != "score_passage":
                continue
            args = tc.get("args", {})
            chunk_id = args.get("chunk_id", "")
            if not chunk_id or chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)

            chunk = chunks_by_id.get(chunk_id, {})

            concepts_raw = args.get("legal_concepts", [])
            if isinstance(concepts_raw, str):
                concepts = [c.strip() for c in concepts_raw.split(",") if c.strip()]
            else:
                concepts = list(concepts_raw)

            passages.append(
                ScoredPassage(
                    chunk_id=chunk_id,
                    source=chunk.get("source", ""),
                    case_name=chunk.get("case_name", ""),
                    section=chunk.get("section", ""),
                    page_start=int(chunk.get("page_start", 0)),
                    page_end=int(chunk.get("page_end", 0)),
                    relevance_score=max(
                        0.0, min(1.0, float(args.get("relevance_score", 0.0)))
                    ),
                    key_proposition=args.get("key_proposition", ""),
                    legal_concepts=concepts,
                    is_holding=bool(
                        args.get("is_holding", chunk.get("is_holding", False))
                    ),
                    excerpt=chunk.get("excerpt", ""),
                )
            )

    return passages


def _compute_confidence(passages: list[ScoredPassage]) -> float:
    """
    Aggregate confidence from scored passages.

    Formula:
      mean(top-3 relevance scores)
      + 0.05 bonus if any is_holding passage scores >= 0.6
      Capped at 1.0, rounded to 4 decimal places.
    """
    if not passages:
        return 0.0

    scores = sorted((p.relevance_score for p in passages), reverse=True)
    top_k = scores[:3]
    confidence = sum(top_k) / len(top_k)

    if any(p.is_holding and p.relevance_score >= 0.6 for p in passages):
        confidence = min(1.0, confidence + 0.05)

    return round(confidence, 4)


def _extract_last_ai_text(messages: list) -> str:
    """Return the content of the last AI message (the agent's final summary)."""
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


def _print_result(result: AnalysisResult, sub_queries: list[str]) -> None:
    width = 72
    print(f"\n{'─' * width}")
    print(f"  Sub-queries: {sub_queries}")
    print(f"  Confidence : {result.confidence_score:.4f}")
    print(f"{'─' * width}")

    if not result.analyzed_passages:
        print("\n  No passages scored.")
        if result.raw_agent_response:
            print(f"\n  Agent response: {result.raw_agent_response[:300]}")
        return

    sorted_passages = sorted(
        result.analyzed_passages, key=lambda x: x.relevance_score, reverse=True
    )
    for p in sorted_passages:
        tag = "  [HOLDING]" if p.is_holding else ""
        print(f"\n  score={p.relevance_score:.2f}{tag}  chunk_id={p.chunk_id!r}")
        print(f"       Source   : {p.source}  pp.{p.page_start}–{p.page_end}")
        print(f"       Case     : {p.case_name}")
        print(f"       Section  : {p.section[:65]}")
        print(f"       Concepts : {', '.join(p.legal_concepts) or '—'}")
        print(f"       Key pt.  : {p.key_proposition[:120]}")
        print(f"       Excerpt  : {p.excerpt[:150].replace(chr(10), ' ')} …")

    if result.raw_agent_response:
        print(f"\n  Agent summary: {result.raw_agent_response[:300]}")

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
        else "What is the materiality standard for omission liability under Rule 10b-5?"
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

    # Build a realistic set of retrieved chunks via the retriever, then analyze.
    import dataclasses

    from src.agents.retriever import build_retriever_agent

    retriever = build_retriever_agent(store)
    retrieval = retriever.retrieve(query)
    retrieved_dicts = [dataclasses.asdict(c) for c in retrieval.chunks]

    agent = build_analyst_agent(store)
    result = agent.analyze(
        retrieved_chunks=retrieved_dicts,
        cross_ref_chunks=[],
        sub_queries=[query],
    )
    _print_result(result, [query])
