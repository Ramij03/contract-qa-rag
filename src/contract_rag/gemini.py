"""One Gemini client for the whole app (embeddings backend + answer generation), with quota-aware retries.

Free-tier 429s come in two kinds: per minute (retry in ~1 min) and per day (retry in up to 24 h).
Only the server's RetryInfo.retryDelay tells them apart, so 429 is handled here, not by the SDK.
"""

import os
import random
import time
from functools import cache
from typing import Callable, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError

load_dotenv()

MAX_429_WAIT_S = 120  # wait out per-minute limits; fail fast on daily ones instead of hanging
MAX_429_ATTEMPTS = 8
T = TypeVar("T")


class QuotaExhausted(RuntimeError):
    """The API asked us to wait longer than MAX_429_WAIT_S: daily quota is gone."""


@cache
def client() -> genai.Client:
    """Created on first use: importing the app (local embeddings, tests, Docker build) needs no API key."""
    # The SDK retries nothing by default. Here it retries timeouts and 5xx with exponential backoff + jitter.
    return genai.Client(
        api_key=os.getenv("GEMINI_API_KEY"),
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                attempts=6, initial_delay=2.0, max_delay=60.0, http_status_codes=[408, 500, 502, 503, 504],
            ),
        ),
    )


def retry_delay(e: ClientError) -> float | None:
    """Seconds the server asks us to wait (RetryInfo.retryDelay like '50s'), if it says."""
    for d in (e.details or {}).get("error", {}).get("details", []):
        if d.get("@type", "").endswith("RetryInfo") and d.get("retryDelay", "").endswith("s"):
            return float(d["retryDelay"][:-1])
    return None


def call(fn: Callable[[], T]) -> T:
    """Run one Gemini request, waiting out short 429s and failing fast on long ones."""
    for attempt in range(MAX_429_ATTEMPTS):
        try:
            return fn()
        except ClientError as e:
            if e.code != 429:
                raise  # bad request, bad key: retrying won't help
            delay = retry_delay(e)
            if delay is not None and delay > MAX_429_WAIT_S:
                raise QuotaExhausted(
                    f"Gemini quota exhausted (server says retry in {delay / 3600:.1f} h). "
                    "Wait for the reset or use a paid API key."
                ) from e
            if attempt == MAX_429_ATTEMPTS - 1:
                raise
            # server's hint if given, else exponential backoff; jitter so parallel workers don't retry in lockstep
            time.sleep((delay if delay is not None else min(60, 2 ** (attempt + 1))) + random.uniform(0, 1))
    raise AssertionError("unreachable")
