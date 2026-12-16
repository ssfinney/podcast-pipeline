"""Single place that puts ffmpeg/ffprobe on PATH for every media script.

By default the bundled static-ffmpeg binaries win (unchanged local behaviour).
Set ``FFMPEG_PREFER_SYSTEM=1`` (CI does) to use an ffmpeg already on PATH and
skip static-ffmpeg's ~70 MB download. If the download fails but a system
ffmpeg exists, fall back to it instead of crashing at import time.
"""

from __future__ import annotations

import logging
import os
import shutil

import static_ffmpeg

logger = logging.getLogger(__name__)

_done = False


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def ensure_ffmpeg() -> None:
    """Idempotently make ffmpeg and ffprobe resolvable via PATH."""
    global _done
    if _done:
        return
    prefer_system = _truthy(os.getenv("FFMPEG_PREFER_SYSTEM"))
    try:
        static_ffmpeg.add_paths(weak=prefer_system)
    except Exception as exc:  # network/download failure
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            logger.warning("static-ffmpeg unavailable (%s); using system ffmpeg", exc)
        else:
            raise
    _done = True
