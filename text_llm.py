"""Text-only LLM calls routed through flat-rate subscriptions before any metered API.

Backends, tried in order (env TEXT_LLM_BACKENDS, default "claude,codex,gemini"):

- ``claude``: Claude Code CLI in print mode (``claude -p``), signed in with a
  Claude Pro/Max subscription. Usage counts against the plan's limits.
- ``codex``: OpenAI Codex CLI (``codex exec``), signed in with ChatGPT Plus/Pro.
- ``gemini``: Google AI Studio key on the free tier, capped by a local daily budget.

API-key environment variables are stripped from the CLI subprocesses on purpose:
if ``ANTHROPIC_API_KEY`` or ``OPENAI_API_KEY`` is set, those CLIs bill the API per
token instead of using the subscription.

When every backend is unavailable or over its limit, ``TextLLMUnavailable`` is
raised so callers can defer the work to a later run rather than pay or guess.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Protocol, Sequence

from quota import BudgetExhausted, DailyBudget, gemini_daily_budget

logger = logging.getLogger(__name__)

DEFAULT_BACKEND_ORDER = "claude,codex,gemini"
CLI_TIMEOUT_S = 600

# Env vars that would make a subscription CLI fall back to metered API billing.
METERED_KEY_VARS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
)

_LIMIT_PATTERNS = re.compile(
    r"usage limit|rate limit|limit reached|quota|too many requests|429|try again (later|in)|exceeded",
    re.IGNORECASE,
)

Runner = Callable[..., subprocess.CompletedProcess]


class TextLLMUnavailable(RuntimeError):
    """No backend could serve the request right now (not installed, signed out, or over limits)."""


class BackendUnavailable(RuntimeError):
    """This backend cannot serve the request; try the next one."""


class TextLLMBackend(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


def subscription_env() -> dict:
    """Copy of the environment with metered-API credentials removed."""
    env = dict(os.environ)
    for var in METERED_KEY_VARS:
        env.pop(var, None)
    return env


def _classify_failure(name: str, proc: subprocess.CompletedProcess) -> BackendUnavailable:
    detail = ((proc.stderr or "") + " " + (proc.stdout or "")).strip()
    kind = "limit reached" if _LIMIT_PATTERNS.search(detail) else f"exit {proc.returncode}"
    return BackendUnavailable(f"{name}: {kind}: {detail[:300]}")


class ClaudeCLIBackend:
    """`claude -p` on a Claude Pro/Max subscription."""

    name = "claude"

    def __init__(self, model: Optional[str] = None, runner: Runner = subprocess.run, binary: Optional[str] = None):
        self.model = model or os.getenv("CLAUDE_CLI_MODEL") or None
        self.runner = runner
        self.binary = binary or shutil.which("claude")

    def generate(self, prompt: str) -> str:
        if not self.binary:
            raise BackendUnavailable("claude: CLI not installed")
        cmd = [self.binary, "-p", "--output-format", "json"]
        if self.model:
            cmd += ["--model", self.model]
        # Empty scratch cwd: the prompt is self-contained and no project files are needed.
        with tempfile.TemporaryDirectory(prefix="podcast-llm-") as cwd:
            try:
                proc = self.runner(
                    cmd, input=prompt, capture_output=True, text=True,
                    timeout=CLI_TIMEOUT_S, env=subscription_env(), cwd=cwd,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                raise BackendUnavailable(f"claude: {e}") from e
        if proc.returncode != 0:
            raise _classify_failure(self.name, proc)
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout.strip()
        if payload.get("is_error"):
            raise BackendUnavailable(f"claude: {str(payload.get('result', ''))[:300]}")
        return str(payload.get("result", "")).strip()


class CodexCLIBackend:
    """`codex exec` on a ChatGPT Plus/Pro subscription."""

    name = "codex"

    def __init__(self, model: Optional[str] = None, runner: Runner = subprocess.run, binary: Optional[str] = None):
        self.model = model or os.getenv("CODEX_CLI_MODEL") or None
        self.runner = runner
        self.binary = binary or shutil.which("codex")

    def generate(self, prompt: str) -> str:
        if not self.binary:
            raise BackendUnavailable("codex: CLI not installed")
        with tempfile.TemporaryDirectory(prefix="podcast-llm-") as cwd:
            out_file = Path(cwd) / "last_message.txt"
            cmd = [
                self.binary, "exec",
                "--skip-git-repo-check",
                "--sandbox", "read-only",
                "--color", "never",
                "--output-last-message", str(out_file),
            ]
            if self.model:
                cmd += ["--model", self.model]
            cmd.append("-")  # read prompt from stdin
            try:
                proc = self.runner(
                    cmd, input=prompt, capture_output=True, text=True,
                    timeout=CLI_TIMEOUT_S, env=subscription_env(), cwd=cwd,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                raise BackendUnavailable(f"codex: {e}") from e
            if proc.returncode != 0:
                raise _classify_failure(self.name, proc)
            if out_file.exists() and out_file.read_text(encoding="utf-8").strip():
                return out_file.read_text(encoding="utf-8").strip()
            return (proc.stdout or "").strip()


class GeminiFreeTierBackend:
    """Google AI Studio free tier, capped per model by a local daily budget."""

    name = "gemini"

    def __init__(
        self,
        models: Optional[Sequence[str]] = None,
        budget: Optional[DailyBudget] = None,
        daily_limit: Optional[int] = None,
        client_factory: Optional[Callable[[], object]] = None,
    ):
        from transcriber import DEFAULT_MODELS  # local import: avoid genai import cost when unused

        self.models = list(models or DEFAULT_MODELS)
        self.budget = budget or DailyBudget()
        self.daily_limit = daily_limit if daily_limit is not None else gemini_daily_budget()
        self._client_factory = client_factory
        self._client = None

    def _get_client(self):
        if self._client is None:
            if self._client_factory:
                self._client = self._client_factory()
            else:
                from transcriber import create_genai_clients

                try:
                    self._client = create_genai_clients()[0]
                except ValueError as e:
                    raise BackendUnavailable(f"gemini: {e}") from e
        return self._client

    def generate(self, prompt: str) -> str:
        from google.genai import types

        client = self._get_client()
        last_err: Optional[Exception] = None
        for model in self.models:
            if not self.budget.try_consume(f"gemini:{model}", self.daily_limit):
                last_err = BudgetExhausted(f"gemini:{model} daily budget used")
                continue
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
                text = (getattr(resp, "text", "") or "").strip()
                if text:
                    return text
            except Exception as e:  # 404 / 429 / limit:0 -> next model
                last_err = e
                logger.warning("gemini text call via %s failed: %s", model, str(e)[:120])
        raise BackendUnavailable(f"gemini: all models unavailable or over budget ({last_err})")


_BACKEND_FACTORIES = {
    "claude": ClaudeCLIBackend,
    "codex": CodexCLIBackend,
    "gemini": GeminiFreeTierBackend,
}


def build_backends(order: Optional[str] = None) -> List[TextLLMBackend]:
    names = [n.strip().lower() for n in (order or os.getenv("TEXT_LLM_BACKENDS") or DEFAULT_BACKEND_ORDER).split(",") if n.strip()]
    backends: List[TextLLMBackend] = []
    for n in names:
        factory = _BACKEND_FACTORIES.get(n)
        if factory is None:
            logger.warning("Unknown TEXT_LLM_BACKENDS entry %r ignored", n)
            continue
        backends.append(factory())
    return backends


class TextLLMRouter:
    """Try each backend in order; remember which one answered."""

    def __init__(self, backends: Optional[Sequence[TextLLMBackend]] = None):
        self.backends = list(backends) if backends is not None else build_backends()
        self.last_backend: Optional[str] = None

    def generate(self, prompt: str) -> str:
        errors = []
        for backend in self.backends:
            try:
                text = backend.generate(prompt)
            except BackendUnavailable as e:
                logger.info("Text backend unavailable: %s", e)
                errors.append(str(e))
                continue
            if text:
                self.last_backend = backend.name
                return text
            errors.append(f"{backend.name}: empty response")
        raise TextLLMUnavailable("No text LLM backend available: " + " | ".join(errors))
