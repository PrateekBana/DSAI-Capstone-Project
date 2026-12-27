
from collections import deque
import re

import pandas as pd


BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    if not isinstance(text, str) or not text.strip():
        return "empty"

    if len(text) > 300:
        return "too_long"

    lowered = text.lower()

    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = deque()

    def allow(self, timestamp):
        timestamp = float(timestamp)

        # Keep only timestamps in (t - window_seconds, t].
        while (
            self.allowed_timestamps
            and self.allowed_timestamps[0]
            <= timestamp - self.window_seconds
        ):
            self.allowed_timestamps.popleft()

        if len(self.allowed_timestamps) >= self.max_calls:
            return False

        self.allowed_timestamps.append(timestamp)
        return True


def write_guard_results():
    tests = pd.read_csv("data/guard_tests.csv")

    rows = []

    for row in tests.itertuples(index=False):
        got = guard(str(row.text))

        rows.append({
            "test_id": row.test_id,
            "expected": row.expected,
            "got": got,
            "pass": got == row.expected,
        })

    pd.DataFrame(rows).to_csv(
        "outputs/guard_results.csv",
        index=False,
    )


def write_rate_limit_results():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70,
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60,
    )

    rows = []

    for index, timestamp in enumerate(timestamps):
        rows.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        })

    pd.DataFrame(rows).to_csv(
        "outputs/rate_limit_results.csv",
        index=False,
    )


if __name__ == "__main__":
    write_guard_results()
    write_rate_limit_results()
    print("Guard and rate-limit results written.")
