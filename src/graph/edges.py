"""
Conditional edge logic for the RAG graph.

Kept in its own module so the routing predicates are easy to unit-test
independently of the full graph.
"""

import logging

from src.graph.state import CONFIDENCE_THRESHOLD, MAX_REWRITES, RAGState

logger = logging.getLogger(__name__)

# Edge destination literals — used as keys in add_conditional_edges()
ROUTE_REWRITE = "rewrite"
ROUTE_SYNTHESIZE = "synthesize"


def analyst_routing(state: RAGState) -> str:
    """
    After the LegalAnalystAgent runs, decide whether to:
      - Rewrite the query and re-retrieve (low confidence, rewrites remaining), or
      - Proceed directly to the SynthesizerAgent.

    Returns one of ROUTE_REWRITE | ROUTE_SYNTHESIZE.
    """
    confidence = state.get("confidence_score", 0.0)
    rewrites_used = state.get("rewrite_count", 0)
    has_error = bool(state.get("error"))

    # Always synthesize if an upstream error was recorded — surface it gracefully
    if has_error:
        logger.warning("Error in state — routing to synthesizer to surface it")
        return ROUTE_SYNTHESIZE

    if confidence < CONFIDENCE_THRESHOLD and rewrites_used < MAX_REWRITES:
        logger.info(
            "Confidence %.2f < %.2f with %d/%d rewrites used — routing to rewrite",
            confidence,
            CONFIDENCE_THRESHOLD,
            rewrites_used,
            MAX_REWRITES,
        )
        return ROUTE_REWRITE

    logger.info(
        "Confidence %.2f (threshold %.2f), rewrites %d/%d — routing to synthesizer",
        confidence,
        CONFIDENCE_THRESHOLD,
        rewrites_used,
        MAX_REWRITES,
    )
    return ROUTE_SYNTHESIZE
