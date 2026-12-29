"""Tests for sermon-only transcripts: cropping, refusal cases, conversion CLI, and the pipeline order."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

import pipeline as pipeline_module
import sermon_text as st
from pipeline import PodcastPipeline
from text_llm import BackendUnavailable, TextLLMRouter
from trimmer import PreachingTrimmer

FRONT = '---\ntitle: "T"\ndate: "2025-01-05"\nauthor: "A"\nguid: "g"\n---\n\n# T\n\n## Summary\nS\n\n---\n\n'


def _markdown(blocks):
    body = "\n\n".join(f"### Speaker [{st.format_seconds_to_timestamp(t)}]\n{text}" for t, text in blocks)
    return f"{FRONT}{st.TRANSCRIPT_HEADING}\n\n{body}\n"


def _service(step=60, end=4800):
    """One block a minute: worship until 30:00, sermon until 70:00, then dismissal."""
    def text(t):
        kind = "worship" if t < 1800 else "sermon" if t < 4200 else "dismissal"
        return " ".join([kind] * 100)
    return _markdown([(t, text(t)) for t in range(0, end, step)])


def test_crop_keeps_only_the_sermon_and_restarts_timestamps():
    out = st.crop_markdown(_service(), 1800, 4200, "Guest G")
    assert "worship" not in out and "dismissal" not in out
    assert out.count("sermon sermon") > 0 and out.count("### Speaker") == 40
    assert "### Speaker [00:00:00]" in out and "### Speaker [00:39:00]" in out
    assert st.saved_sermon_span(out) == (1800, 4200)
    assert 'title: "T"' in out and "## Summary" in out
    assert st.crop_markdown(out, 1800, 4200, "Guest G") == out  # idempotent


def test_preacher_name_skips_placeholders():
    assert st.preacher_name("Speaker 1", "Unknown", "Pastor John") == "John C. Wood"
    assert st.preacher_name("Blake Joyce (interviewed by Speaker 1)", "A") == "Blake Joyce (interviewed by Speaker 1)"
    assert st.preacher_name(None, "", "Preacher") == "Unknown"


def test_crop_mid_block_keeps_the_overlapping_block():
    out = st.crop_markdown(_service(), 1830, 4170, "Guest G")
    assert out.count("### Speaker") == 40  # nothing from the sermon is lost at either edge
    assert "### Speaker [00:00:00]" in out


def test_crop_leaves_bible_verses_alone_but_shifts_inline_times():
    md = _service().replace("sermon", "[3:16] [00:40:00] sermon", 1)
    out = st.crop_markdown(md, 1800, 4200, "Guest G")
    assert "[3:16]" in out and "[00:10:00]" in out


@pytest.mark.parametrize(
    "blocks, match",
    [
        # A chunk whose clock was restarted: sermon text is stamped with worship-time timestamps.
        ([(t if t < 2400 else t - 1500, "word " * 100) for t in range(0, 4800, 60)], "out of order"),
        ([(t, "word " * 100) for t in range(0, 4800, 60) if not 1200 < t < 2400], "before the sermon start"),
        ([(t, "word " * 100) for t in range(2400, 4800, 60)], "missing the beginning"),
        ([(t, "word " * 100) for t in range(0, 4800, 60) if not 4140 < t < 4600], "after the sermon end"),
        ([(t, "few words") for t in range(0, 4800, 60)], "words found"),
    ],
)
def test_crop_refuses_unreliable_transcripts(blocks, match):
    with pytest.raises(st.CropError, match=match):
        st.crop_markdown(_markdown(blocks), 1800, 4200, "Guest G")


def test_crop_tolerates_impossible_times_and_chunk_seams():
    blocks = [(t, "sermon " * 100) for t in range(0, 4800, 60)]
    blocks[35] = (17280, "sermon " * 100)       # 04:48:00 inside an 80-minute service
    blocks.insert(30, (1890, "worship " * 100))  # previous chunk ran 90 s past the seam
    out = st.crop_markdown(_markdown(blocks), 1800, 4200, "Guest G")
    times = [st.parse_timestamp_to_seconds(x) for x in re.findall(r"### Speaker \[([\d:]+)\]", out)]
    # All 40 sermon blocks survive; the ambiguous seam only adds the two blocks before them.
    assert max(times) < 2400 and len(times) == 42


def _record(md, start="00:30:00", end="01:10:00"):
    return {"md_file": md, "preaching_start": start, "preaching_end": end, "status": "SUCCESS"}


def test_conversion_cli_is_dry_by_default_and_backs_up(tmp_path, monkeypatch, capsys):
    import drive_sync

    monkeypatch.setattr(drive_sync, "DriveUploader", lambda: SimpleNamespace(local_drive_path=None))
    processed = tmp_path / "ProcessedMD"
    processed.mkdir()
    for name in ("ok.md", "early.md", "unknown.md"):
        (processed / name).write_text(_service())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"1": _record("ok.md"), "2": _record("early.md", start="00:00:10")}))
    args = ["--manifest", str(manifest), "--processed-dir", str(processed)]

    assert st.main(args) == 0
    out = capsys.readouterr().out
    assert "Ready to crop: 1 | Needs review: 2" in out and "early.md: sermon starts at" in out
    assert (processed / "ok.md").read_text() == _service()

    st.main([*args, "--apply"])
    assert st.saved_sermon_span((processed / "ok.md").read_text()) == (1800, 4200)
    assert (tmp_path / "ProcessedMD_full" / "ok.md").read_text() == _service()
    assert (processed / "early.md").read_text() == _service()

    st.main([*args, "--apply", "--file", "early.md"])  # naming it accepts the odd start
    assert st.saved_sermon_span((processed / "early.md").read_text()) == (10, 4200)


# ---------------------------------------------------------------------------
# Trimmer
# ---------------------------------------------------------------------------


class _LLM:
    name = "claude"

    def __init__(self, reply=None):
        self.reply, self.prompts = reply, []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if self.reply is None:
            raise BackendUnavailable("limit")
        return json.dumps(self.reply)


def test_trimmer_uses_the_saved_span_of_a_sermon_only_transcript():
    llm = _LLM()
    b = PreachingTrimmer(TextLLMRouter([llm])).detect_boundaries_from_transcript(
        st.crop_markdown(_service(), 1800, 4200, "Guest G"), 4800
    )
    assert (b.start_seconds, b.end_seconds, b.speaker_name, llm.prompts) == (1800, 4200, "Guest G", [])


def test_trimmer_trusts_the_copied_timestamp_over_model_arithmetic():
    llm = _LLM({
        "preaching_start_timestamp": "00:40:39", "preaching_start_sec": 2039,
        "preaching_end_timestamp": "01:10:00", "preaching_end_sec": 4200.4,
    })
    b = PreachingTrimmer(TextLLMRouter([llm])).detect_boundaries_from_transcript("text", 4800)
    assert (b.start_seconds, b.end_seconds) == (2439, 4200.4)


# ---------------------------------------------------------------------------
# Pipeline order
# ---------------------------------------------------------------------------

BOUNDS = {
    "preaching_start_timestamp": "00:30:00", "preaching_end_timestamp": "01:10:00", "speaker_name": "Jane Doe",
}


class _Uploader:
    local_drive_path = None
    transcripts_folder_id = None

    def __init__(self):
        self.uploaded = []

    def upload_markdown(self, file_path, **_):
        self.uploaded.append(file_path.name)

    upload_audio = upload_markdown


@pytest.fixture
def make_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_module, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(PodcastPipeline, "export_indexes", lambda self: None)
    monkeypatch.setattr(pipeline_module, "get_audio_duration", lambda _: 4800.0)
    audio = tmp_path / "RawAudio" / "ep.mp3"
    audio.parent.mkdir()
    audio.write_bytes(b"x" * 2048)
    monkeypatch.setattr(pipeline_module, "download_audio", lambda **_: (audio, False))

    def make(transcriber, llm):
        p = PodcastPipeline.__new__(PodcastPipeline)
        p.audio_dir, p.processed_dir, p.trimmed_dir = audio.parent, tmp_path / "ProcessedMD", tmp_path / "TrimmedAudio"
        p.processed_dir.mkdir(exist_ok=True)
        p.manifest, p._dirty_guids = p.__dict__.get("manifest", {}), set()
        p.transcriber = transcriber
        p.trimmer = PreachingTrimmer(TextLLMRouter([llm]))
        p.cuts = []

        def cut(raw_audio_path, boundary, output_dir, force):
            p.cuts.append((boundary.start_seconds, boundary.end_seconds, force))
            output_dir.mkdir(exist_ok=True)
            out = output_dir / "ep - Preaching.mp3"
            out.write_bytes(b"x" * 2048)
            return out

        p.trimmer.extract_preaching_audio = cut
        p.drive_uploader = _Uploader()
        p.notebooklm_syncer = SimpleNamespace(is_available=False)
        return p

    return make


EPISODE = SimpleNamespace(
    index=1, guid="g", title="T", date_iso="2025-01-05", pub_date="p", duration="1:20:00", author="A",
    audio_filename="ep.mp3", md_filename="ep.md", media_url="u", summary="", description="",
)


class _FullTextTranscriber:
    """Stands in for the Gemini backend: returns the whole service."""

    last_model_used = "gemini"

    def __init__(self):
        self.calls = 0

    def transcribe_audio_file(self, **_):
        self.calls += 1
        return _service().split(st.TRANSCRIPT_HEADING)[1]

    def create_formatted_markdown(self, raw_transcript, episode, audio_path, output_dir):
        out = output_dir / episode.md_filename
        out.write_text(f"{FRONT}{st.TRANSCRIPT_HEADING}\n\n{raw_transcript.strip()}\n")
        return out


def test_full_text_backend_is_cropped_before_publishing(make_pipeline):
    p = make_pipeline(_FullTextTranscriber(), _LLM(BOUNDS))
    record = p.process_episode(EPISODE)
    text = (p.processed_dir / "ep.md").read_text()
    assert (record.status, record.speaker_name, record.boundary_backend) == ("SUCCESS", "Jane Doe", "claude")
    assert "worship" not in text and st.saved_sermon_span(text) == (1800, 4200)
    assert st.frontmatter_value(text, "preacher") == "Jane Doe"
    assert p.drive_uploader.uploaded == ["ep.md", "ep - Preaching.mp3"]


def test_nothing_is_published_until_the_sermon_is_found(make_pipeline):
    transcriber, llm = _FullTextTranscriber(), _LLM()
    p = make_pipeline(transcriber, llm)
    assert p.process_episode(EPISODE).status == "DEFERRED"
    assert p.cuts == [] and p.drive_uploader.uploaded == []

    llm.reply = {"preaching_start_sec": 0, "preaching_end_sec": 4800}  # unusable: the whole service
    assert p.process_episode(EPISODE).status == "DEFERRED"
    assert p.cuts == []

    llm.reply = BOUNDS
    assert p.process_episode(EPISODE).status == "SUCCESS"
    assert transcriber.calls == 1  # the saved transcript was reused


def test_local_backend_measures_prosody_on_the_sermon_only(make_pipeline, monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("faster_whisper")
    pytest.importorskip("parselmouth")
    import local_transcriber as lt

    words = [lt.Word(t, t + 0.4, "worship" if t < 1800 else "sermon" if t < 4200 else "dismissal")
             for t in np.arange(0, 4799, 2.0)]
    asr_runs, measured = [], []
    monkeypatch.setattr(lt, "decode_audio", lambda _: np.zeros(4800 * lt.SAMPLE_RATE, dtype=np.float32))
    monkeypatch.setattr(lt, "run_asr", lambda *a, **k: asr_runs.append(1) or words)
    flat = lambda audio: lt.AcousticTrack(0.01, np.zeros(len(audio) // 160, dtype=np.float32))  # noqa: E731
    monkeypatch.setattr(lt, "measure_intensity", flat)
    monkeypatch.setattr(lt, "measure_pitch", lambda a: measured.append(len(a) / lt.SAMPLE_RATE) or flat(a))

    llm = _LLM()
    p = make_pipeline(lt.LocalProsodyTranscriber(model_name="m"), llm)
    # An old full-service audio cut must not survive next to a new transcript.
    p.trimmed_dir.mkdir()
    (p.trimmed_dir / "ep - Preaching.mp3").write_bytes(b"old" * 1000)

    assert p.process_episode(EPISODE).status == "DEFERRED"
    assert measured == [] and not (p.processed_dir / "ep.md").exists()

    llm.reply = BOUNDS
    record = p.process_episode(EPISODE)
    text = (p.processed_dir / "ep.md").read_text()
    assert (record.status, record.transcriber) == ("SUCCESS", "local:m")
    assert measured == [2400.0]
    assert "[00:30:00 - " in llm.prompts[-1] and "dismissal" in llm.prompts[-1]
    assert "worship" not in text and "dismissal" not in text and "### Speaker [00:00:00]" in text
    assert st.frontmatter_value(text, "preacher") == "Jane Doe"
    assert st.saved_sermon_span(text) == (1800, 4200)
    assert p.cuts == [(1800, 4200, True)]
