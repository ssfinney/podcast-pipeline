"""ffmpeg_setup: system-ffmpeg preference and download-failure fallback."""

from __future__ import annotations

import pytest

import ffmpeg_setup


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(ffmpeg_setup, "_done", False)
    monkeypatch.delenv("FFMPEG_PREFER_SYSTEM", raising=False)


def _record_add_paths(monkeypatch, exc=None):
    calls = []

    def fake_add_paths(weak=False, download_dir=None):
        calls.append(weak)
        if exc:
            raise exc
        return True

    monkeypatch.setattr(ffmpeg_setup.static_ffmpeg, "add_paths", fake_add_paths)
    return calls


def test_default_prefers_bundled_binaries(monkeypatch):
    calls = _record_add_paths(monkeypatch)
    ffmpeg_setup.ensure_ffmpeg()
    assert calls == [False]


def test_env_prefers_system_ffmpeg(monkeypatch):
    monkeypatch.setenv("FFMPEG_PREFER_SYSTEM", "1")
    calls = _record_add_paths(monkeypatch)
    ffmpeg_setup.ensure_ffmpeg()
    assert calls == [True]


def test_idempotent(monkeypatch):
    calls = _record_add_paths(monkeypatch)
    ffmpeg_setup.ensure_ffmpeg()
    ffmpeg_setup.ensure_ffmpeg()
    assert len(calls) == 1


def test_download_failure_falls_back_to_system(monkeypatch):
    _record_add_paths(monkeypatch, exc=OSError("403"))
    monkeypatch.setattr(ffmpeg_setup.shutil, "which", lambda name: f"/usr/bin/{name}")
    ffmpeg_setup.ensure_ffmpeg()  # no raise
    assert ffmpeg_setup._done


def test_download_failure_without_system_ffmpeg_raises(monkeypatch):
    _record_add_paths(monkeypatch, exc=OSError("403"))
    monkeypatch.setattr(ffmpeg_setup.shutil, "which", lambda name: None)
    with pytest.raises(OSError):
        ffmpeg_setup.ensure_ffmpeg()
    assert not ffmpeg_setup._done
