"""Tests for local_transcriber's measured-prosody annotation (needs `uv sync --extra local`)."""

from __future__ import annotations

import json

import pytest

# ---------------------------------------------------------------------------
# local_transcriber annotation (pure numpy; no model download)
# ---------------------------------------------------------------------------

np = pytest.importorskip("numpy")  # local extra: `uv sync --extra local`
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
    # The partial tail is removed, so a resumed append is readable on the next load.
    with open(ck, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"start": 1, "end": 2, "text": "b", "words": []}) + "\n")
    assert [r["text"] for r in lt._load_checkpoint(ck)] == ["a", "b"]


def test_complete_checkpoint_skips_asr_model(tmp_path, monkeypatch):
    """A checkpoint made on a cloud GPU must be used as-is at home: no model load."""
    import faster_whisper

    def boom(*a, **k):
        raise AssertionError("ASR model should not load for a complete checkpoint")

    monkeypatch.setattr(faster_whisper, "WhisperModel", boom)
    ck = tmp_path / "c.jsonl"
    ck.write_text(
        json.dumps({"start": 1, "end": 2, "text": " Amen.", "words": [[1.0, 1.5, " Amen.", 0.9]]}) + "\n"
        + json.dumps({"start": 10.0, "end": 10.0, "text": "", "words": []}) + "\n"
    )
    audio = np.zeros(int(10.5 * lt.SAMPLE_RATE), dtype=np.float32)  # within the 2 s tolerance
    words = lt.run_asr(audio, ck, "m")
    assert [w.text for w in words] == ["Amen."]
    assert lt.checkpoint_is_complete(lt._load_checkpoint(ck), 10.5)
    assert not lt.checkpoint_is_complete(lt._load_checkpoint(ck), 20.0)
