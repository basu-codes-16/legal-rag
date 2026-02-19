"""
RAG graph assembly.

Wires all agent nodes into a LangGraph StateGraph and compiles it.

Graph topology:
                     ┌─────────────────────────────┐
                     │                             │
  START → orchestrator → retriever → cross_ref → analyst
                                         ↑           │
                                         │     [confidence < 0.6
                                   query_rewrite  AND rewrites < 2]
                                                     │
                                              [otherwise]
                                                     │
                                                     ▼
                                               synthesizer → END

Import the compiled graph:
    from src.graph.graph import compiled_graph
    result = compiled_graph.invoke({"user_query": "..."})
"""

import logging

from langgraph.graph import END, START, StateGraph

from src.graph.edges import (
    ROUTE_REWRITE,
    ROUTE_SYNTHESIZE,
    analyst_routing,
)
from src.graph.nodes import (
    analyst_node,
    cross_ref_node,
    orchestrator_node,
    query_rewrite_node,
    retriever_node,
    synthesizer_node,
)
from src.graph.state import RAGState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Node name constants — single source of truth to avoid string typos
# ---------------------------------------------------------------------------

N_ORCHESTRATOR = "orchestrator"
N_RETRIEVER = "retriever"
N_CROSS_REF = "cross_ref"
N_ANALYST = "analyst"
N_REWRITE = "query_rewrite"
N_SYNTHESIZER = "synthesizer"


def build_graph() -> StateGraph:
    """
    Construct the StateGraph.  Returns the uncompiled graph so callers can
    optionally add a checkpointer or interrupt_before hooks before compiling.
    """
    g = StateGraph(RAGState)

    # ── Register nodes ───────────────────────────────────────────────────────
    g.add_node(N_ORCHESTRATOR, orchestrator_node)
    g.add_node(N_RETRIEVER,    retriever_node)
    g.add_node(N_CROSS_REF,    cross_ref_node)
    g.add_node(N_ANALYST,      analyst_node)
    g.add_node(N_REWRITE,      query_rewrite_node)
    g.add_node(N_SYNTHESIZER,  synthesizer_node)

    # ── Entry point ──────────────────────────────────────────────────────────
    g.add_edge(START, N_ORCHESTRATOR)

    # ── Linear edges ─────────────────────────────────────────────────────────
    g.add_edge(N_ORCHESTRATOR, N_RETRIEVER)
    g.add_edge(N_RETRIEVER,    N_CROSS_REF)
    g.add_edge(N_CROSS_REF,    N_ANALYST)

    # ── Conditional edge: analyst decides rewrite vs synthesize ─────────────
    g.add_conditional_edges(
        N_ANALYST,
        analyst_routing,
        {
            ROUTE_REWRITE:    N_REWRITE,      # back-edge → loop
            ROUTE_SYNTHESIZE: N_SYNTHESIZER,  # forward-edge → final answer
        },
    )

    # ── Rewrite loops back into retriever (not orchestrator) ─────────────────
    # Orchestrator's decomposition is reused; only the queries are rewritten.
    g.add_edge(N_REWRITE, N_RETRIEVER)

    # ── Terminal edge ────────────────────────────────────────────────────────
    g.add_edge(N_SYNTHESIZER, END)

    return g


def compile_graph():
    """
    Build and compile the graph.  No checkpointer — stateless invocation only.
    Add a MemorySaver here when multi-turn conversation support is needed.
    """
    g = build_graph()
    app = g.compile()
    logger.info("RAG graph compiled successfully")
    return app


# Singleton — import this for all invocations
compiled_graph = compile_graph()


# ---------------------------------------------------------------------------
# Smoke-test entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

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

    print(f"\nSMOKE TEST — query: {query!r}\n{'─' * 60}")
    print("  Note: retriever_node is LIVE. Running without init_nodes() confirms")
    print("  the graph compiles and the initialisation guard fires correctly.\n")

    # The graph compiles and runs through orchestrator_node (stub).
    # retriever_node raises RuntimeError because init_nodes(store) was not called —
    # this is expected and correct behaviour for this no-store smoke test.
    # For a full end-to-end run: call init_nodes(store) first (see main.py).
    try:
        result: RAGState = compiled_graph.invoke({"user_query": query})  # type: ignore[assignment]
        print("\nFinal state snapshot:")
        snapshot = {
            "user_query":        result.get("user_query"),
            "sub_queries":       result.get("sub_queries"),
            "retrieval_strategy":result.get("retrieval_strategy"),
            "retrieved_chunks":  len(result.get("retrieved_chunks", [])),
            "cross_ref_chunks":  len(result.get("cross_ref_chunks", [])),
            "analyzed_passages": len(result.get("analyzed_passages", [])),
            "confidence_score":  result.get("confidence_score"),
            "rewrite_count":     result.get("rewrite_count"),
            "final_answer":      result.get("final_answer"),
            "citations":         result.get("citations"),
            "error":             result.get("error"),
        }
        print(json.dumps(snapshot, indent=2, default=str))
        print(f"\n{'─' * 60}")
        print("Smoke test passed ✓" if result.get("final_answer") else "Smoke test FAILED ✗")
    except RuntimeError as exc:
        if "init_nodes" in str(exc):
            print(f"\n[EXPECTED] Graph halted at retriever_node: {exc}")
            print("  → Graph compiled ✓  |  Orchestrator ran ✓  |  Guard fired ✓")
            print(f"\n{'─' * 60}")
            print("Smoke test passed ✓  (init_nodes guard is working correctly)")
        else:
            raise
