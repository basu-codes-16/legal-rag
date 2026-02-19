"""
SynthesizerAgent — plain LangChain LLM chain, no tools, no agent loop.

Role:
  Given the scored passages from LegalAnalystAgent and the original user query,
  generate a precise, grounded legal answer with inline citations.

Why plain llm.invoke() here (not create_react_agent, not DeepAgents):
  The synthesizer performs one deterministic task — write a grounded answer.
  There is no tool-use loop needed.  A single LLM call with a well-structured
  prompt produces cleaner, more focused prose than a ReAct loop would.

Citation mechanism:
  - Passages are presented to the LLM numbered [1], [2], … [N].
  - The system prompt instructs the LLM to cite passages using those inline
    markers.
  - After the LLM responds, _extract_citations() scans the answer with a regex
    for [N] references and maps them back to passage metadata.
  - Fallback: if the LLM writes a non-empty answer without any [N] markers,
    the top-3 passages (by relevance_score) are returned as citations.

Token budget (groq:llama-3.3-70b, 6K TPM):
  System prompt ~300 tok · Passages (top 8, 300-char excerpts) ~1400 tok ·
  Answer output ~800 tok → ~2500 tok per call — safely within the rate limit.

Usage (standalone):
    # Requires a populated index: run `python main.py ingest` first.
    python -m src.agents.synthesizer

Usage (programmatic):
    agent = build_synthesizer_agent()
    result = agent.synthesize(user_query, analyzed_passages, sub_queries, error)
    print(result.final_answer)
    for c in result.citations:
        print(c["source"], c["case_name"], c["section"])
"""

import logging
import os
import re
import sys
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from src.utils.config import settings
from src.utils.rate_limiter import call_with_backoff

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the SynthesizerAgent in a legal document RAG system specialising in
securities law.

Your task: given a legal question and a ranked list of relevant passages from
court opinions and legal documents, write a clear, precise, well-structured
answer that:

1. Directly addresses the user's question using only the provided passages.
2. Cites each claim with an inline reference like [1], [2], etc. that
   corresponds to the passage numbers in the input.
3. Distinguishes between actual court holdings [HOLDING] and dicta or
   background facts.
4. Notes any conflicting or ambiguous precedents where they exist.
5. Uses precise legal terminology appropriate for securities law.

Rules:
- Do NOT invent facts, cases, or holdings not present in the passages.
- If the passages are insufficient to answer the question fully, say so.
- Keep the answer focused; aim for 200–500 words.
- Do not repeat the question or the passages verbatim.
"""

# Max analyzed passages forwarded to the LLM (token budget).
_MAX_PASSAGES = 8

# Excerpt length shown per passage in the synthesis prompt (chars).
_EXCERPT_LEN = 300


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------


@dataclass
class SynthesisResult:
    final_answer: str
    citations: list[dict] = field(default_factory=list)   # Citation TypedDict dicts
    raw_response: str = ""                                  # full LLM response, for debugging


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class SynthesizerAgent:
    """
    Plain LLM chain wrapper — single llm.invoke() call, no tool binding.

    Receives scored passages from LegalAnalystAgent, writes a grounded answer
    with inline [N] citations, then maps those references back to chunk metadata.
    """

    def __init__(self, llm, model_str: str) -> None:
        self._llm = llm
        self._model_str = model_str

    def synthesize(
        self,
        user_query: str,
        analyzed_passages: list[dict],
        sub_queries: list[str],
        error: str | None,
    ) -> SynthesisResult:
        """
        Generate the final grounded answer.

        Args:
            user_query:         Original user question.
            analyzed_passages:  Scored passage dicts from LegalAnalystAgent.
                                Each dict is a serialised ScoredPassage.
            sub_queries:        Decomposed sub-queries from the orchestrator.
            error:              Upstream error string if any node failed.

        Returns:
            SynthesisResult with final_answer (str) and citations (list[dict]).
        """
        if error:
            logger.warning("SynthesizerAgent — surfacing upstream error: %s", error)
            return SynthesisResult(
                final_answer=f"An error occurred during document retrieval: {error}",
                citations=[],
            )

        if not analyzed_passages:
            logger.info("SynthesizerAgent — no analyzed passages, returning fallback answer")
            return SynthesisResult(
                final_answer=(
                    "No relevant passages were found for this query. "
                    "Please try rephrasing or broadening your question."
                ),
                citations=[],
            )

        # Sort by relevance_score descending, cap at _MAX_PASSAGES
        sorted_passages = sorted(
            analyzed_passages,
            key=lambda p: float(p.get("relevance_score", 0.0)),
            reverse=True,
        )[:_MAX_PASSAGES]

        logger.info(
            "SynthesizerAgent.synthesize — model=%s  passages=%d  sub_queries=%d",
            self._model_str,
            len(sorted_passages),
            len(sub_queries),
        )

        user_message = _format_synthesis_message(user_query, sub_queries, sorted_passages)
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        response = call_with_backoff(
            self._llm.invoke,
            messages,
            max_attempts=4,
            base_wait=2.0,
            max_wait=30.0,
        )

        answer: str = getattr(response, "content", str(response))
        citations = _extract_citations(answer, sorted_passages)

        logger.info(
            "SynthesizerAgent.synthesize — answer_len=%d  citations=%d",
            len(answer),
            len(citations),
        )
        return SynthesisResult(
            final_answer=answer,
            citations=citations,
            raw_response=answer,
        )

    def invoke(
        self,
        user_query: str,
        analyzed_passages: list[dict],
        sub_queries: list[str],
        error: str | None,
    ) -> SynthesisResult:
        """Duck-type compatibility alias for synthesize()."""
        return self.synthesize(user_query, analyzed_passages, sub_queries, error)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_synthesizer_agent(
    store=None,           # accepted for factory interface symmetry; not used
    model: str | None = None,
) -> SynthesizerAgent:
    """
    Construct a SynthesizerAgent.

    Args:
        store:  Unused.  Accepted so that callers can use the same
                build_*(store, model=...) pattern as all other agents.
        model:  LangChain init_chat_model string.
                Defaults to settings.synthesizer_model.

    Returns:
        SynthesizerAgent with .synthesize(query, passages, sub_queries, error).
    """
    llm_model = model or settings.synthesizer_model
    _configure_api_env(llm_model)

    logger.info("Building SynthesizerAgent — model=%s", llm_model)

    llm = init_chat_model(llm_model)

    logger.info("SynthesizerAgent ready")
    return SynthesizerAgent(llm, llm_model)


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def synthesize(
    agent: SynthesizerAgent,
    user_query: str,
    analyzed_passages: list[dict],
    sub_queries: list[str],
    error: str | None = None,
) -> SynthesisResult:
    """Convenience wrapper around agent.synthesize(...)."""
    return agent.synthesize(user_query, analyzed_passages, sub_queries, error)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _format_synthesis_message(
    user_query: str,
    sub_queries: list[str],
    passages: list[dict],
) -> str:
    """Format the HumanMessage for the synthesizer."""
    lines = [f"Question: {user_query}\n"]

    if sub_queries and sub_queries != [user_query]:
        lines.append("Sub-questions to address:")
        for i, q in enumerate(sub_queries, start=1):
            lines.append(f"  {i}. {q}")
        lines.append("")

    lines.append("── Relevant passages ────────────────────────────────────")
    for i, p in enumerate(passages, start=1):
        holding_tag = "  [HOLDING]" if p.get("is_holding") else ""
        score = float(p.get("relevance_score", 0.0))
        key_pt = str(p.get("key_proposition", "") or p.get("excerpt", ""))[:120]
        lines.append(
            f"\n[{i}] {p.get('source', '?')} — {p.get('case_name', '?')}{holding_tag}"
            f"\n    Section : {str(p.get('section', ''))[:60]}"
            f"\n    Score   : {score:.2f}"
            f"\n    Key pt. : {key_pt}"
            f"\n    Excerpt : {str(p.get('excerpt', ''))[:_EXCERPT_LEN]}"
        )

    lines += [
        "",
        "Write your answer now.  Use inline citations [1], [2], etc.",
        "Cite at least the most relevant passage.",
    ]
    return "\n".join(lines)


def _extract_citations(answer: str, passages: list[dict]) -> list[dict]:
    """
    Build a de-duplicated list of Citation dicts from [N] references in the answer.

    Maps each [N] to passages[N-1] and extracts Citation TypedDict fields.
    Fallback: if no [N] references are found but the answer is non-empty,
    return the top-3 passages as citations (the LLM grounded its answer somewhere).
    """
    cited_indices: list[int] = []
    seen: set[int] = set()
    for match in re.finditer(r"\[(\d+)\]", answer):
        n = int(match.group(1))
        idx = n - 1  # passages list is 0-indexed
        if 0 <= idx < len(passages) and idx not in seen:
            seen.add(idx)
            cited_indices.append(idx)

    # Fallback when no inline citations found
    if not cited_indices and answer.strip():
        logger.debug(
            "_extract_citations — no [N] refs found; falling back to top-3 passages"
        )
        cited_indices = list(range(min(3, len(passages))))

    citations: list[dict] = []
    for idx in cited_indices:
        p = passages[idx]
        citations.append(
            {
                "source": p.get("source", ""),
                "case_name": p.get("case_name", ""),
                "page_start": int(p.get("page_start", 0)),
                "page_end": int(p.get("page_end", 0)),
                "section": p.get("section", ""),
            }
        )
    return citations


def _configure_api_env(model_str: str) -> None:
    if model_str.startswith("openai:") and settings.openrouter_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openrouter_api_key)
        os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def _print_result(result: SynthesisResult, query: str) -> None:
    width = 72
    print(f"\n{'─' * width}")
    print(f"  Query: {query}")
    print(f"{'─' * width}")
    print(f"\n{result.final_answer}")
    if result.citations:
        print(f"\n── Citations ({'─' * (width - 14)})")
        for i, c in enumerate(result.citations, start=1):
            print(
                f"  [{i}] {c['source']} — {c['case_name']}"
                f"  pp.{c['page_start']}–{c['page_end']}"
                f"  §{c['section'][:50]}"
            )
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
        else "What is the standard for omission liability under Rule 10b-5?"
    )

    # Build a realistic pipeline: retrieve → (skip cross-ref) → analyze → synthesize
    import dataclasses

    from src.agents.analyst import build_analyst_agent
    from src.agents.retriever import build_retriever_agent
    from src.tools.vector_store import VectorStoreManager

    store = VectorStoreManager(
        persist_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model=settings.embedding_model,
        embedding_device=settings.embedding_device,
    ).load_or_create()

    if not store.is_populated:
        print("Index is empty. Run: python main.py ingest")
        sys.exit(1)

    retriever = build_retriever_agent(store)
    retrieval = retriever.retrieve(query)
    retrieved_dicts = [dataclasses.asdict(c) for c in retrieval.chunks]

    analyst = build_analyst_agent(store)
    analysis = analyst.analyze(
        retrieved_chunks=retrieved_dicts,
        cross_ref_chunks=[],
        sub_queries=[query],
    )
    analyzed_dicts = [dataclasses.asdict(p) for p in analysis.analyzed_passages]

    agent = build_synthesizer_agent()
    result = agent.synthesize(query, analyzed_dicts, [query], error=None)
    _print_result(result, query)
