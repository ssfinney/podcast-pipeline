"""Tests for the cloud-GPU backlog path: checkpoint naming, episode selection, import."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import gpu_backfill as gb


def _ep(index, guid, name):
    return SimpleNamespace(index=index, guid=guid, audio_filename=f"{name}.mp3")


def _write_ckpt(path: Path, complete: bool):
    lines = [json.dumps({"start": 0, "end": 5, "text": "hi", "words": [[0, 1, " hi", 0.9]]})]
    if complete:
        lines.append(json.dumps({"start": 60, "end": 60, "text": "", "words": []}))
    path.write_text("\n".join(lines) + "\n")


def test_checkpoint_names_match_local_transcriber():
    from local_transcriber import LocalProsodyTranscriber

    t = LocalProsodyTranscriber.__new__(LocalProsodyTranscriber)
    t.model_name = "large-v3-turbo"
    audio = Path("/x/RawAudio/2026-12-06 - Cole Chapman.mp3")
    expected = t.checkpoint_path(audio).name
    assert gb.local_checkpoint_name(audio.name, "large-v3-turbo") == expected
    assert "." + gb.export_name(audio.name, "large-v3-turbo") == expected


def test_select_skips_done_at_home_and_finished_in_any_session(tmp_path):
    out, prev = tmp_path / "out", tmp_path / "prev"
    out.mkdir(), prev.mkdir()
    eps = [_ep(1, "g1", "a"), _ep(2, "g2", "b"), _ep(3, "g3", "c"), _ep(4, "g4", "d")]
    _write_ckpt(out / gb.export_name("b.mp3", "m"), complete=True)    # finished this session
    _write_ckpt(prev / gb.export_name("c.mp3", "m"), complete=True)   # finished last session
    _write_ckpt(out / gb.export_name("d.mp3", "m"), complete=False)   # interrupted -> resume

    todo = gb.select_episodes(eps, {"g1"}, out, "m", skip_dirs=[prev])
    assert [e.index for e in todo] == [4]

    only = gb.select_episodes(eps, {"g1"}, out, "m", indices={1})
    assert [e.index for e in only] == [1]  # explicit --index overrides the manifest


def test_import_from_zip_renames_to_dotfiles_and_keeps_existing(tmp_path):
    zpath = tmp_path / "asr.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("asr_a.m.jsonl", "new-a")
        zf.writestr("asr_b.m.jsonl", "new-b")
        zf.writestr("README.txt", "ignored")
    audio_dir = tmp_path / "RawAudio"
    audio_dir.mkdir()
    (audio_dir / ".asr_a.m.jsonl").write_text("old-a")

    rc = gb.main(["import", str(zpath), "--audio-dir", str(audio_dir)])
    assert rc == 0
    assert (audio_dir / ".asr_a.m.jsonl").read_text() == "old-a"
    assert (audio_dir / ".asr_b.m.jsonl").read_text() == "new-b"
    assert sorted(p.name for p in audio_dir.iterdir()) == [".asr_a.m.jsonl", ".asr_b.m.jsonl"]


def test_done_guids_reads_manifest(tmp_path):
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"g1": {"status": "SUCCESS"}, "g2": {"status": "FAILED"}, "g3": {"status": "PARTIAL"}}))
    assert gb.done_guids(m) == {"g1", "g3"}
    assert gb.done_guids(tmp_path / "missing.json") == set()
