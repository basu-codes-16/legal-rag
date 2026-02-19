"""
Rate-limit backoff utility.

All LLM calls in agent nodes go through this module so that a single 429
does not abort the entire graph run.

Design decisions:
  - Pure stdlib (time, random) — no extra dependency.
  - Provider-agnostic: detects 429 / rate-limit signals by inspecting the
    exception type name, the string representation, and the HTTP status code
    on any attached response object.
  - Two interfaces:
      @with_backoff()          decorator — wraps a function at definition time
      call_with_backoff(fn)    function — wraps an arbitrary callable at call time
  - Backoff formula: wait = min(base * 2^(attempt-1), max_wait) + U(0, 20% jitter)
  - On non-rate-limit errors the exception is re-raised immediately (no hiding).
"""

import logging
import random
import time
from functools import wraps
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Rate-limit detection
# ---------------------------------------------------------------------------

_RATE_LIMIT_STRINGS = frozenset(
    {"429", "rate limit", "too many requests", "rate_limit_exceeded", "ratelimit"}
)


def _is_rate_limit(exc: BaseException) -> bool:
    """
    Return True when *exc* represents an API rate-limit response.

    Checks (in order):
      1. HTTP status code 429 on an attached response object.
      2. The exception class name contains "ratelimit".
      3. The string representation contains a known rate-limit phrase.
    """
    # 1. HTTP status attribute (httpx, requests, aiohttp response objects)
    for attr in ("response", "http_response"):
        resp = getattr(exc, attr, None)
        if resp is not None:
            status = getattr(resp, "status_code", None) or getattr(resp, "status", None)
            if status == 429:
                return True

    # 2. Class name heuristic (groq.RateLimitError, openai.RateLimitError, …)
    if "ratelimit" in type(exc).__name__.lower():
        return True

    # 3. String representation
    exc_str = str(exc).lower()
    return any(marker in exc_str for marker in _RATE_LIMIT_STRINGS)


# ---------------------------------------------------------------------------
# Core retry loop
# ---------------------------------------------------------------------------

def _retry_loop(
    fn: Callable[..., T],
    args: tuple,
    kwargs: dict,
    max_attempts: int,
    base_wait: float,
    max_wait: float,
    jitter_factor: float,
) -> T:
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            attempt += 1
            if not _is_rate_limit(exc) or attempt >= max_attempts:
                if attempt >= max_attempts and _is_rate_limit(exc):
                    logger.error(
                        "Rate limit persists after %d attempts — giving up. Error: %s",
                        max_attempts,
                        exc,
                    )
                raise

            raw_wait = min(base_wait * (2 ** (attempt - 1)), max_wait)
            jitter = random.uniform(0.0, raw_wait * jitter_factor)
            wait = raw_wait + jitter

            logger.warning(
                "Rate limit hit (attempt %d/%d). Backing off %.1fs. Error: %s",
                attempt,
                max_attempts,
                wait,
                exc,
            )
            time.sleep(wait)


# ---------------------------------------------------------------------------
# Public interfaces
# ---------------------------------------------------------------------------

def with_backoff(
    max_attempts: int = 5,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
    jitter_factor: float = 0.2,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """
    Decorator factory — wraps a function with rate-limit retry logic.

    Args:
        max_attempts:   Total attempts before giving up (includes the first try).
        base_wait:      Starting wait in seconds (doubles each retry).
        max_wait:       Upper bound on wait time before jitter.
        jitter_factor:  Fraction of raw_wait added as random jitter (default 20%).

    Example::

        @with_backoff(max_attempts=4, base_wait=3.0)
        def call_llm(messages):
            return llm.invoke(messages)
    """
    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> T:
            return _retry_loop(fn, args, kwargs, max_attempts, base_wait, max_wait, jitter_factor)
        return wrapper
    return decorator


def call_with_backoff(
    fn: Callable[..., T],
    /,
    *args,
    max_attempts: int = 5,
    base_wait: float = 2.0,
    max_wait: float = 60.0,
    **kwargs,
) -> T:
    """
    Functional interface — call *fn* with backoff without decorating it.

    Useful inside LangGraph nodes where the LLM call is inline::

        response = call_with_backoff(llm.invoke, messages, max_attempts=4)

    Args:
        fn:             Callable to invoke.
        *args:          Positional arguments forwarded to *fn*.
        max_attempts:   Total attempts before giving up.
        base_wait:      Starting wait in seconds.
        max_wait:       Upper bound on wait time.
        **kwargs:       Keyword arguments forwarded to *fn*.
    """
    return _retry_loop(fn, args, kwargs, max_attempts, base_wait, max_wait, 0.2)
