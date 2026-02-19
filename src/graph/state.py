"""
RAGState — the single shared state dict that flows through every node.

Design rules:
  - All fields use default-friendly types so the graph can be invoked with
    only {user_query: "..."} and nodes fill in the rest incrementally.
  - No LangChain BaseMessage objects here — agents manage their own message
    history internally and write plain Python types to state.
  - `rewrite_count` is the loop guard: the analyst → rewrite back-edge fires
    at most MAX_REWRITES times before forcing the synthesizer.
  - `error` is set by any node that catches an unrecoverable exception so the
    synthesizer can surface it gracefully instead of crashing the whole graph.
"""

from typing import Literal, TypedDict

MAX_REWRITES = 2
CONFIDENCE_THRESHOLD = 0.6


class AnalyzedPassage(TypedDict):
    """One scored + annotated chunk, produced by LegalAnalystAgent."""
    chunk_id: str
    source: str
    case_name: str
    section: str
    page_start: int
    page_end: int
    relevance_score: float       # 0.0–1.0, assigned by analyst
    key_proposition: str         # one-sentence legal point extracted
    legal_concepts: list[str]
    is_holding: bool
    excerpt: str


class Citation(TypedDict):
    """Inline citation attached to a claim in the final answer."""
    source: str
    case_name: str
    page_start: int
    page_end: int
    section: str


class RAGState(TypedDict, total=False):
    """
    Shared graph state.  All fields are optional (total=False) so that:
      - The graph can be started with only `user_query` populated.
      - Each node returns only the keys it owns, without having to repeat
        unchanged fields.

    Ownership map:
      OrchestratorAgent   → sub_queries, retrieval_strategy, query_plan, rewritten_query
      RetrieverAgent      → retrieved_chunks
      CrossReferenceAgent → cross_ref_chunks
      LegalAnalystAgent   → analyzed_passages, confidence_score
      QueryRewriteNode    → sub_queries (overwrite), rewrite_count, rewritten_query
      SynthesizerAgent    → final_answer, citations
      Any node            → error (on failure)
    """

    # ── Input ────────────────────────────────────────────────────────────────
    user_query: str

    # ── Orchestrator outputs ─────────────────────────────────────────────────
    sub_queries: list[str]
    retrieval_strategy: Literal["single_doc", "cross_doc", "precedent_chain"]
    query_plan: str                # retrieval approach description, set by orchestrator

    # ── Retriever outputs ────────────────────────────────────────────────────
    # Serialised dicts (from RetrievedChunk.to_dict()) rather than dataclass
    # instances — keeps state JSON-serialisable for LangGraph checkpointing.
    retrieved_chunks: list[dict]

    # ── CrossReference outputs ───────────────────────────────────────────────
    cross_ref_chunks: list[dict]

    # ── Analyst outputs ──────────────────────────────────────────────────────
    analyzed_passages: list[AnalyzedPassage]
    confidence_score: float        # 0.0–1.0; drives the conditional edge

    # ── Loop control ─────────────────────────────────────────────────────────
    rewrite_count: int             # incremented by query_rewrite_node
    rewritten_query: str           # set by query_rewrite_node; retriever prefers this over user_query

    # ── Synthesizer outputs ──────────────────────────────────────────────────
    final_answer: str
    citations: list[Citation]

    # ── Error propagation ────────────────────────────────────────────────────
    error: str | None
