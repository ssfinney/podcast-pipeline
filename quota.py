"""Daily request budgets so the pipeline stays inside free-tier / subscription limits.

The Gemini API free tier caps requests per model per day and resets at midnight
Pacific time. A budget here is a local, file-backed counter that refuses calls
*before* they are sent, so the pipeline stops for the day instead of cascading
through fallback models (or, if billing were ever enabled, into paid calls).

The real $0 guarantee is keeping billing disabled on the AI Studio project;
this is the belt to that suspenders.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

DEFAULT_USAGE_PATH = Path(__file__).parent / ".quota_usage.json"
QUOTA_TZ = ZoneInfo("America/Los_Angeles")  # Gemini daily quotas reset at midnight PT
DEFAULT_GEMINI_DAILY_BUDGET = 15  # per model; reported free-tier Flash limit is ~20 RPD


class BudgetExhausted(RuntimeError):
    """Raised when a call would exceed today's local request budget."""


def gemini_daily_budget() -> int:
    """Per-model daily request budget for Gemini (env GEMINI_DAILY_REQUEST_BUDGET)."""
    raw = os.getenv("GEMINI_DAILY_REQUEST_BUDGET", "").strip()
    try:
        return int(raw) if raw else DEFAULT_GEMINI_DAILY_BUDGET
    except ValueError:
        logger.warning("Invalid GEMINI_DAILY_REQUEST_BUDGET=%r; using %d", raw, DEFAULT_GEMINI_DAILY_BUDGET)
        return DEFAULT_GEMINI_DAILY_BUDGET


class DailyBudget:
    """File-backed per-key daily counter, safe across concurrent processes."""

    def __init__(
        self,
        usage_path: Path = DEFAULT_USAGE_PATH,
        now: Optional[Callable[[], datetime]] = None,
    ):
        self.usage_path = Path(usage_path)
        self._now = now or (lambda: datetime.now(QUOTA_TZ))

    def _today(self) -> str:
        return self._now().astimezone(QUOTA_TZ).date().isoformat()

    def _locked_update(self, mutate: Callable[[dict], object]) -> object:
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.usage_path.with_suffix(".lock")
        with open(lock_path, "a+") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                data: dict = {}
                if self.usage_path.exists():
                    try:
                        data = json.loads(self.usage_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        data = {}
                today = self._today()
                if data.get("date") != today:
                    data = {"date": today, "counts": {}}
                result = mutate(data)
                tmp = self.usage_path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
                tmp.replace(self.usage_path)
                return result
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)

    def used(self, key: str) -> int:
        return int(self._locked_update(lambda d: d["counts"].get(key, 0)))

    def try_consume(self, key: str, limit: int) -> bool:
        """Reserve one request against `key`. Returns False (and reserves nothing) if over `limit`."""

        def mutate(d: dict) -> bool:
            count = d["counts"].get(key, 0)
            if count >= limit:
                return False
            d["counts"][key] = count + 1
            return True

        return bool(self._locked_update(mutate))

    def consume_or_raise(self, key: str, limit: int) -> None:
        if not self.try_consume(key, limit):
            raise BudgetExhausted(
                f"Daily budget for '{key}' exhausted ({limit}/day, resets midnight Pacific). "
                "Re-run tomorrow or raise GEMINI_DAILY_REQUEST_BUDGET if your quota allows."
            )
