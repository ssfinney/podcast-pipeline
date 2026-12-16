"""Tests for the zero-marginal-cost path: daily budgets, subscription CLI routing, local prosody."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from quota import QUOTA_TZ, BudgetExhausted, DailyBudget
from text_llm import (
    BackendUnavailable,
    ClaudeCLIBackend,
    CodexCLIBackend,
    GeminiFreeTierBackend,
    TextLLMRouter,
    TextLLMUnavailable,
)
from trimmer import BoundaryDetectionDeferred, PreachingTrimmer

# ---------------------------------------------------------------------------
# quota.DailyBudget
# ---------------------------------------------------------------------------


def test_budget_caps_per_key_and_resets_on_new_pacific_day(tmp_path):
    clock = {"now": datetime(2026, 12, 16, 23, 30, tzinfo=QUOTA_TZ)}
    budget = DailyBudget(tmp_path / "usage.json", now=lambda: clock["now"])

    assert budget.try_consume("gemini:a", 2)
    assert budget.try_consume("gemini:a", 2)
    assert not budget.try_consume("gemini:a", 2)
    assert budget.try_consume("gemini:b", 2)  # separate per-model counter
    assert budget.used("gemini:a") == 2

    clock["now"] = datetime(2026, 12, 17, 0, 1, tzinfo=QUOTA_TZ)
    assert budget.used("gemini:a") == 0
    assert budget.try_consume("gemini:a", 2)


def test_budget_consume_or_raise(tmp_path):
    budget = DailyBudget(tmp_path / "usage.json")
    budget.consume_or_raise("k", 1)
    with pytest.raises(BudgetExhausted):
        budget.consume_or_raise("k", 1)


# ---------------------------------------------------------------------------
# text_llm backends
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self, returncode=0, stdout="", stderr="", write_file=None):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr
        self.write_file = write_file
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        if self.write_file is not None and "--output-last-message" in cmd:
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(self.write_file)
        return subprocess.CompletedProcess(cmd, self.returncode, self.stdout, self.stderr)


def test_claude_backend_strips_metered_api_keys(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-leak")
    runner = _Recorder(stdout=json.dumps({"type": "result", "is_error": False, "result": "{\"ok\": 1}"}))
    backend = ClaudeCLIBackend(runner=runner, binary="/usr/bin/claude")

    assert backend.generate("prompt") == "{\"ok\": 1}"
    cmd, kwargs = runner.calls[0]
    assert cmd[:2] == ["/usr/bin/claude", "-p"]
    assert kwargs["input"] == "prompt"
    assert "ANTHROPIC_API_KEY" not in kwargs["env"]
    assert "OPENAI_API_KEY" not in kwargs["env"]


def test_claude_backend_limit_is_unavailable():
    runner = _Recorder(returncode=1, stderr="Claude usage limit reached. Your limit will reset at 5pm")
    backend = ClaudeCLIBackend(runner=runner, binary="/usr/bin/claude")
    with pytest.raises(BackendUnavailable, match="limit reached"):
        backend.generate("prompt")


def test_claude_backend_is_error_payload_is_unavailable():
    runner = _Recorder(stdout=json.dumps({"is_error": True, "result": "Not logged in"}))
    with pytest.raises(BackendUnavailable):
        ClaudeCLIBackend(runner=runner, binary="/usr/bin/claude").generate("p")


def test_missing_cli_is_unavailable(monkeypatch):
    import text_llm

    monkeypatch.setattr(text_llm.shutil, "which", lambda name: None)
    with pytest.raises(BackendUnavailable, match="not installed"):
        ClaudeCLIBackend().generate("p")
    with pytest.raises(BackendUnavailable, match="not installed"):
        CodexCLIBackend().generate("p")


def test_codex_backend_reads_last_message_and_strips_keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "should-not-leak")
    runner = _Recorder(stdout="noise", write_file="final answer")
    backend = CodexCLIBackend(runner=runner, binary="/usr/bin/codex")

    assert backend.generate("prompt") == "final answer"
    cmd, kwargs = runner.calls[0]
    assert cmd[1] == "exec" and cmd[-1] == "-"
    assert "OPENAI_API_KEY" not in kwargs["env"]


def test_gemini_backend_respects_budget(tmp_path):
    calls = []
    client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **kw: calls.append(kw["model"]) or SimpleNamespace(text="hi"))
    )
    backend = GeminiFreeTierBackend(
        models=["m1"], budget=DailyBudget(tmp_path / "u.json"), daily_limit=1, client_factory=lambda: client
    )
    assert backend.generate("p") == "hi"
    with pytest.raises(BackendUnavailable, match="over budget"):
        backend.generate("p")
    assert calls == ["m1"]


class _Fixed:
    def __init__(self, name, result=None, exc=None):
        self.name, self.result, self.exc = name, result, exc

    def generate(self, prompt):
        if self.exc:
            raise self.exc
        return self.result


def test_router_falls_through_and_records_backend():
    router = TextLLMRouter([_Fixed("claude", exc=BackendUnavailable("limit")), _Fixed("codex", result="ok")])
    assert router.generate("p") == "ok"
    assert router.last_backend == "codex"


def test_router_raises_when_all_unavailable():
    router = TextLLMRouter([_Fixed("claude", exc=BackendUnavailable("x")), _Fixed("codex", result="")])
    with pytest.raises(TextLLMUnavailable):
        router.generate("p")


def test_trimmer_defers_instead_of_guessing_when_no_llm():
    trimmer = PreachingTrimmer(router=TextLLMRouter([_Fixed("claude", exc=BackendUnavailable("limit"))]))
    with pytest.raises(BoundaryDetectionDeferred):
        trimmer.detect_boundaries_from_transcript("### Speaker [00:00:00]\nText", 3600)


def test_trimmer_parses_boundary_from_cli_text():
    reply = "Here you go:\n```json\n" + json.dumps(
        {"preaching_start_sec": 1800, "preaching_end_sec": 4800, "speaker_name": "John C. Wood"}
    ) + "\n```"
    trimmer = PreachingTrimmer(router=TextLLMRouter([_Fixed("claude", result=reply)]))
    b = trimmer.detect_boundaries_from_transcript("### Speaker [00:00:00]\nText", 5400)
    assert (b.start_seconds, b.end_seconds, b.is_fallback) == (1800, 4800, False)
    assert trimmer.router.last_backend == "claude"


# ---------------------------------------------------------------------------
# local_transcriber annotation (pure numpy; no model download)
# ---------------------------------------------------------------------------

lt = pytest.importorskip("local_transcriber")


def _flat_tracks(duration_s, db=-30.0, st=0.0, hop=0.01):
    n = int(duration_s / hop) + 10
    return (
        lt.AcousticTrack(hop, np.full(n, db, dtype=np.float32)),
        lt.AcousticTrack(hop, np.full(n, st, dtype=np.float32)),
    )


def _words(texts, start=0.0, dur=0.3, gap=0.05):
    out, t = [], start
    for w in texts:
        out.append(lt.Word(t, t + dur, w))
        t += dur + gap
    return out


def test_annotate_pause_nonspeech_and_headings():
    words = _words(["Grace", "and", "peace", "to", "you."])
    words += _words(["Let", "us", "pray."], start=words[-1].end + 1.2)
    words += _words(["Open", "your", "Bibles."], start=words[-1].end + 40.0)
    intensity, pitch = _flat_tracks(words[-1].end)

    text, stats = lt.annotate_words(words, intensity, pitch)

    assert "[pause: 1.2s]" in text
    assert "[non-speech: 0m40s]" in text
    assert text.count("### Speaker [") == 2
    assert "### Speaker [00:00:" in text
    assert stats.pause_tags == 1 and stats.nonspeech_tags == 1
    assert "**" not in text  # flat acoustics -> no stress


def test_annotate_marks_loud_content_word_as_stressed():
    texts = ["the", "word", "of", "God", "is", "living", "and", "active", "and", "sharper", "than", "any"] * 3
    words = _words(texts)
    intensity, pitch = _flat_tracks(words[-1].end + 1)
    rng = np.random.default_rng(0)
    intensity.values += rng.normal(0, 1.0, len(intensity.values)).astype(np.float32)
    target = words[15]  # "God" in second repetition
    i0, i1 = int(target.start / 0.01), int(target.end / 0.01)
    intensity.values[i0:i1] += 12.0

    text, stats = lt.annotate_words(words, intensity, pitch)
    assert "**God**" in text
    assert stats.stress_marks >= 1
    assert "**the**" not in text  # stopwords never stressed


def test_annotate_rising_and_falling_phrase_pitch():
    rise = _words(["Do", "you", "believe", "this"])
    fall = _words(["He", "is", "risen", "indeed"], start=rise[-1].end + 0.6)
    intensity, pitch = _flat_tracks(fall[-1].end + 1)
    hop = 0.01
    tail_r = rise[-1].end - 0.3
    pitch.values[int(tail_r / hop): int(rise[-1].end / hop)] = 6.0      # +6 st at phrase end
    tail_f = fall[-1].end - 0.3
    pitch.values[int(tail_f / hop): int(fall[-1].end / hop)] = -7.0     # -7 st at phrase end

    text, stats = lt.annotate_words(rise + fall, intensity, pitch)
    assert "this [rising pitch]" in text
    assert "indeed [pitch drop]" in text
    assert stats.pitch_tags == 2


def test_contractions_are_glued_back_together():
    words = _words(["And", "y", "'all", "remember."])
    intensity, pitch = _flat_tracks(words[-1].end + 1)
    text, _ = lt.annotate_words(words, intensity, pitch)
    assert "y'all remember." in text


def test_collapse_repeats_trims_runaway_loop():
    loop = ["holy", "holy", "holy"] * 3 + ["is", "the", "Lord"] * 6 + ["amen"]
    out = [w.text for w in lt.collapse_repeats(_words(loop))]
    assert out.count("holy") <= 3
    assert out.count("Lord") <= 3
    assert out[-1] == "amen"


def test_measure_intensity_tracks_level():
    sr = lt.SAMPLE_RATE
    quiet = 0.01 * np.sin(np.linspace(0, 200 * np.pi, sr)).astype(np.float32)
    loud = 0.5 * np.sin(np.linspace(0, 200 * np.pi, sr)).astype(np.float32)
    track = lt.measure_intensity(np.concatenate([quiet, loud]))
    assert np.nanmean(track.span(1.2, 1.8)) - np.nanmean(track.span(0.2, 0.8)) > 25


def test_measure_pitch_recovers_tone():
    pytest.importorskip("parselmouth")
    sr = lt.SAMPLE_RATE
    t = np.arange(sr * 2) / sr
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)  # 200 Hz = +12 st re 100 Hz
    track = lt.measure_pitch(tone)
    assert abs(lt._nanmedian(track.span(0.5, 1.5)) - 12.0) < 0.5


def test_checkpoint_loader_ignores_truncated_tail(tmp_path):
    ck = tmp_path / "c.jsonl"
    ck.write_text(json.dumps({"start": 0, "end": 1, "text": "a", "words": []}) + "\n{\"start\": 1, \"en")
    assert len(lt._load_checkpoint(ck)) == 1
