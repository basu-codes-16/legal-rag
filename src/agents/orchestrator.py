"""
OrchestratorAgent — DeepAgents-based query planner (the ONLY DeepAgents usage).

Role:
  Receives user_query → uses write_todos to plan → calls finalize_plan to commit
  sub_queries, retrieval_strategy, query_plan, and rewritten_query to the RAG
  pipeline state.

Why DeepAgents here (sole usage in the project):
  The Orchestrator performs open-ended, multi-step planning: it must analyse the
  legal question, identify which doctrines and cases are relevant, decompose it
  into independently-searchable sub-questions, and choose a retrieval strategy.
  DeepAgents' built-in write_todos tool is designed for exactly this iterative
  plan-construction step.  All other agents use create_react_agent or plain
  llm.invoke() because their tasks are deterministic and single-round.

Python version constraint and fallback:
  deepagents>=0.4.1 requires Python >=3.11.  When running on Python 3.10 (or if
  deepagents is not installed), the agent automatically falls back to
  create_react_agent with a manually-defined write_todos tool.  The public API
  and output format are IDENTICAL in both paths.  The conditional import is
  handled at module load time.

Structured output via finalize_plan:
  The agent calls finalize_plan(...) as a tool call to commit its plan.  We
  extract the args from AIMessage.tool_calls after invoke() completes — the same
  "structured output via tool calling" pattern used by LegalAnalystAgent.

Invocation contract (both DeepAgents and fallback):
  agent.invoke({"messages": [HumanMessage(content=user_query)]})
  Returns {"messages": [...message history...]}

Usage (standalone):
    python -m src.agents.orchestrator
    python -m src.agents.orchestrator "What did the Macquarie court hold?"

Usage (programmatic):
    agent = build_orchestrator_agent()
    result = agent.plan("What is the materiality standard under Rule 10b-5?")
    print(result.sub_queries, result.retrieval_strategy)
"""

import logging
import os
import sys
from dataclasses import dataclass, field

from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from src.utils.config import settings
from src.utils.rate_limiter import call_with_backoff

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conditional DeepAgents import — requires Python >=3.11
# ---------------------------------------------------------------------------

try:
    from deepagents import create_deep_agent as _create_deep_agent
except ImportError:
    _create_deep_agent = None  # type: ignore[assignment]

# DeepAgents write_todos generates XML-style tool calls incompatible with
# Groq's function calling API (HTTP 400 tool_use_failed).  Force the
# create_react_agent fallback path regardless of whether the import succeeded.
_HAS_DEEPAGENTS = False

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the OrchestratorAgent in a legal document RAG system specialising in
securities law.

Your task: analyse the user's legal question and produce a structured retrieval
plan that will guide the rest of the pipeline.

Instructions:
1. Use write_todos to outline your planning steps (3–5 steps).
2. Decompose the question into 1–4 focused sub-questions, each independently
   answerable from a corpus of securities law documents.
3. Choose the retrieval_strategy:
     "single_doc"      — query is about a specific case or document
     "cross_doc"       — query spans multiple cases or needs comparison (default)
     "precedent_chain" — query concerns how doctrine evolved over time
4. Write a concise query_plan (1–2 sentences: what you will search for and why).
5. Rewrite the query as a single precise search phrase (rewritten_query) using
   specific legal terminology (case names, doctrines, statutory references).
6. Call finalize_plan EXACTLY ONCE with all four arguments to commit your plan.

Important:
- Do NOT use file-system tools (ls, read_file, write_file, execute) — they are
  irrelevant here.
- Each sub_query must be a standalone, complete question.
- rewritten_query should differ from the user's original phrasing; use terms
  likely to appear in the source documents.
"""

# ReAct loop limit — sufficient for write_todos + finalize_plan + summary.
_RECURSION_LIMIT = 20

# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


@dataclass
class OrchestrationResult:
    """Structured plan produced by OrchestratorAgent."""

    sub_queries: list[str]
    retrieval_strategy: str          # "single_doc" | "cross_doc" | "precedent_chain"
    query_plan: str                  # 1–2 sentence description of retrieval approach
    rewritten_query: str             # best single search query for the vector retriever
    raw_agent_response: str = ""     # last AI message text, for debugging


# ---------------------------------------------------------------------------
# Agent class
# ---------------------------------------------------------------------------


class OrchestratorAgent:
    """
    Wraps either a create_deep_agent (Python 3.11+) or create_react_agent
    (Python 3.10 fallback).  Public API is identical in both cases.
    """

    def __init__(self, agent, model_str: str, using_deepagents: bool) -> None:
        self._agent = agent
        self._model_str = model_str
        self._using_deepagents = using_deepagents

    def plan(self, user_query: str) -> OrchestrationResult:
        """
        Decompose user_query and decide retrieval strategy.

        Args:
            user_query: The original user question.

        Returns:
            OrchestrationResult with sub_queries, retrieval_strategy,
            query_plan, and rewritten_query.
        """
        logger.info(
            "OrchestratorAgent.plan — model=%s  deepagents=%s  query=%r",
            self._model_str,
            self._using_deepagents,
            user_query,
        )

        # Both paths accept the same invocation format.
        # DeepAgents: system_prompt was injected at construction time.
        # Fallback: prompt= was set in create_react_agent at construction time.
        response: dict = call_with_backoff(
            self._agent.invoke,
            {"messages": [HumanMessage(content=user_query)]},
            config={"recursion_limit": _RECURSION_LIMIT},
            max_attempts=4,
            base_wait=2.0,
            max_wait=30.0,
        )

        result = _parse_plan(response.get("messages", []), user_query)
        logger.info(
            "OrchestratorAgent.plan — strategy=%s  sub_queries=%d  rewritten=%r",
            result.retrieval_strategy,
            len(result.sub_queries),
            result.rewritten_query,
        )
        return result

    def invoke(self, user_query: str) -> OrchestrationResult:
        """Duck-type compatibility alias for plan()."""
        return self.plan(user_query)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_orchestrator_agent(model: str | None = None) -> OrchestratorAgent:
    """
    Construct an OrchestratorAgent.

    Uses create_deep_agent when deepagents is installed (Python >=3.11).
    Falls back to create_react_agent + manual write_todos on Python 3.10.
    Both paths produce an identical public interface.

    Args:
        model: LangChain init_chat_model string.
               Defaults to settings.orchestrator_model.

    Returns:
        OrchestratorAgent with .plan(user_query) method.
    """
    llm_model = model or settings.orchestrator_model
    _configure_api_env(llm_model)

    logger.info(
        "Building OrchestratorAgent — model=%s  deepagents=%s",
        llm_model,
        _HAS_DEEPAGENTS,
    )

    # ── finalize_plan tool (shared by both paths) ─────────────────────────
    # "Structured output via tool calling": the LLM's plan is encoded as args.
    # We extract from AIMessage.tool_calls after invoke() completes.

    @tool
    def finalize_plan(
        sub_queries: list[str],
        retrieval_strategy: str,
        query_plan: str,
        rewritten_query: str,
    ) -> str:
        """
        Commit your retrieval plan for the RAG pipeline.

        Call this EXACTLY ONCE after planning with write_todos.

        Args:
            sub_queries:         1–4 focused sub-questions derived from the
                                 user query.  Each must be independently
                                 answerable.
            retrieval_strategy:  One of "single_doc", "cross_doc", or
                                 "precedent_chain".
            query_plan:          1–2 sentences describing the retrieval approach.
            rewritten_query:     Single best search query using precise legal
                                 terminology for the semantic vector retriever.

        Returns:
            Confirmation that the plan has been recorded.
        """
        logger.debug(
            "finalize_plan: strategy=%r  sub_queries=%d",
            retrieval_strategy,
            len(sub_queries),
        )
        return (
            f"Plan committed: {len(sub_queries)} sub-queries, "
            f"strategy={retrieval_strategy!r}"
        )

    llm = init_chat_model(llm_model)

    # ── Path A: DeepAgents (Python >=3.11) ─────────────────────────────────
    if _HAS_DEEPAGENTS:
        agent = _create_deep_agent(
            model=llm,
            tools=[finalize_plan],
            system_prompt=_SYSTEM_PROMPT,
        )
        logger.info("OrchestratorAgent ready (DeepAgents path)")
        return OrchestratorAgent(agent, llm_model, using_deepagents=True)

    # ── Path B: create_react_agent + manual write_todos (Python 3.10) ──────

    @tool
    def write_todos(todos: list[str]) -> str:
        """
        Record your step-by-step plan for decomposing the legal query.

        Call this before finalize_plan to lay out your analysis steps.

        Args:
            todos: 3–5 planning steps (e.g. ["1. Identify doctrine",
                   "2. Find relevant cases", "3. Decompose sub-questions"]).

        Returns:
            Confirmation that the steps have been recorded.
        """
        logger.debug("write_todos called with %d steps", len(todos))
        return "Steps recorded:\n" + "\n".join(f"• {t}" for t in todos)

    agent = create_react_agent(
        model=llm,
        tools=[write_todos, finalize_plan],
        prompt=_SYSTEM_PROMPT,          # embedded so invoke needs only HumanMessage
    )
    logger.info("OrchestratorAgent ready (create_react_agent fallback path)")
    return OrchestratorAgent(agent, llm_model, using_deepagents=False)


# ---------------------------------------------------------------------------
# Module-level convenience wrapper
# ---------------------------------------------------------------------------


def plan(agent: OrchestratorAgent, user_query: str) -> OrchestrationResult:
    """Convenience wrapper around agent.plan(user_query)."""
    return agent.plan(user_query)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

_VALID_STRATEGIES = frozenset({"single_doc", "cross_doc", "precedent_chain"})


def _parse_plan(messages: list, user_query: str) -> OrchestrationResult:
    """
    Extract OrchestrationResult from the agent's message history.

    Scans AIMessage.tool_calls for a "finalize_plan" call and extracts its
    structured arguments.  Falls back gracefully to a passthrough plan if no
    finalize_plan call is found.
    """
    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        for tc in getattr(msg, "tool_calls", []) or []:
            if tc.get("name") != "finalize_plan":
                continue
            args = tc.get("args", {})

            sub_queries = args.get("sub_queries", [])
            if not isinstance(sub_queries, list) or not sub_queries:
                sub_queries = [user_query]

            strategy = args.get("retrieval_strategy", "cross_doc")
            if strategy not in _VALID_STRATEGIES:
                logger.warning(
                    "_parse_plan: unknown strategy %r — defaulting to cross_doc",
                    strategy,
                )
                strategy = "cross_doc"

            query_plan = str(args.get("query_plan", ""))
            rewritten_query = str(args.get("rewritten_query", "") or user_query)

            return OrchestrationResult(
                sub_queries=sub_queries,
                retrieval_strategy=strategy,
                query_plan=query_plan,
                rewritten_query=rewritten_query,
                raw_agent_response=_extract_last_ai_text(messages),
            )

    # Fallback: agent did not call finalize_plan
    logger.warning(
        "_parse_plan: no finalize_plan call in messages — returning passthrough plan"
    )
    return OrchestrationResult(
        sub_queries=[user_query],
        retrieval_strategy="cross_doc",
        query_plan="Passthrough — agent did not call finalize_plan.",
        rewritten_query=user_query,
        raw_agent_response=_extract_last_ai_text(messages),
    )


def _extract_last_ai_text(messages: list) -> str:
    """Return the text content of the last AI message."""
    for msg in reversed(messages):
        msg_type = getattr(msg, "type", None) or getattr(msg, "role", None)
        if msg_type in ("ai", "assistant"):
            content = getattr(msg, "content", "")
            if content:
                return content if isinstance(content, str) else str(content)
    return ""


def _configure_api_env(model_str: str) -> None:
    if model_str.startswith("openai:") and settings.openrouter_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openrouter_api_key)
        os.environ.setdefault("OPENAI_API_BASE", "https://openrouter.ai/api/v1")


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------


def _print_result(result: OrchestrationResult, query: str) -> None:
    width = 72
    print(f"\n{'─' * width}")
    print(f"  Query     : {query}")
    print(f"  Strategy  : {result.retrieval_strategy}")
    print(f"  Plan      : {result.query_plan}")
    print(f"  Rewritten : {result.rewritten_query}")
    print(f"{'─' * width}")
    print("  Sub-queries:")
    for i, q in enumerate(result.sub_queries, start=1):
        print(f"    {i}. {q}")
    if result.raw_agent_response:
        print(f"\n  Agent summary: {result.raw_agent_response[:200]}")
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

    agent = build_orchestrator_agent()
    result = agent.plan(query)
    _print_result(result, query)
