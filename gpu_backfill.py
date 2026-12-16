"""One-time backlog transcription on a free cloud GPU (Kaggle / Colab), then import at home.

The slow step on an old CPU is speech-to-text. This script does only that step, on a
GPU, and writes the same ASR checkpoint files the local transcriber uses. Copy them
into RawAudio/ at home and the normal pipeline finds each checkpoint complete, skips
ASR, and runs prosody measurement, sermon trimming and sync as usual (seconds per
episode instead of the better part of an hour).

Cloud (see notebooks/gpu_backfill.ipynb):
    python gpu_backfill.py run --out /kaggle/working/asr --max-hours 11

Home:
    uv run python gpu_backfill.py import ~/Downloads/asr.zip
    uv run python pipeline.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import List, Optional, Set

from downloader import DEFAULT_AUDIO_DIR, DEFAULT_FEED_URL, Episode, download_audio, fetch_episodes
from local_transcriber import (
    DEFAULT_HOTWORDS,
    DEFAULT_WHISPER_MODEL,
    SAMPLE_RATE,
    _load_checkpoint,
    checkpoint_is_complete,
    decode_audio,
    run_asr,
)

logger = logging.getLogger("gpu_backfill")
ROOT = Path(__file__).parent
EXPORT_PREFIX = "asr_"  # cloud files are not dotfiles, so notebook UIs show and zip them


def local_checkpoint_name(audio_filename: str, model_name: str) -> str:
    """Name LocalProsodyTranscriber.checkpoint_path() expects (kept in sync by a test)."""
    import re

    stem = Path(audio_filename).stem
    safe_model = re.sub(r"[^\w.-]", "_", model_name)
    return f".asr_{stem}.{safe_model}.jsonl"


def export_name(audio_filename: str, model_name: str) -> str:
    return local_checkpoint_name(audio_filename, model_name).lstrip(".")


def detect_device() -> tuple[str, str, int]:
    """(device, compute_type, batch_size): float16 batched on CUDA, int8 sequential on CPU."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16", 16
    except Exception:
        pass
    return "cpu", "int8", 0


def done_guids(manifest_path: Path) -> Set[str]:
    if not manifest_path.exists():
        return set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {g for g, r in data.items() if isinstance(r, dict) and r.get("status") in {"SUCCESS", "PARTIAL"}}


def _finished_in(dirs: List[Path], name: str) -> bool:
    for d in dirs:
        ckpt = d / name
        if ckpt.exists():
            recs = _load_checkpoint(ckpt)
            if recs and recs[-1].get("text") == "":
                return True
    return False


def select_episodes(
    episodes: List[Episode], skip_guids: Set[str], out_dir: Path, model_name: str,
    oldest_first: bool = False, indices: Optional[Set[int]] = None,
    skip_dirs: Optional[List[Path]] = None,
) -> List[Episode]:
    """Episodes still needing ASR: not done at home (manifest) and not finished in any session."""
    search = [out_dir] + list(skip_dirs or [])
    todo = []
    for ep in episodes:
        if indices is not None and ep.index not in indices:
            continue
        if indices is None and ep.guid in skip_guids:
            continue
        if _finished_in(search, export_name(ep.audio_filename, model_name)):
            continue
        todo.append(ep)
    return list(reversed(todo)) if oldest_first else todo


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device, compute_type, batch_size = detect_device()
    if args.batch_size is not None:
        batch_size = args.batch_size
    logger.info("Device: %s (%s), batch size %d, model %s", device, compute_type, batch_size, args.model)
    if device == "cpu" and not args.allow_cpu:
        logger.error("No GPU found. Enable a GPU accelerator (Kaggle: Settings > Accelerator), or pass --allow-cpu.")
        return 2

    episodes = fetch_episodes(args.feed)
    todo = select_episodes(
        episodes, done_guids(Path(args.manifest)), out_dir, args.model,
        oldest_first=args.oldest_first,
        indices=set(args.index) if args.index else None,
        skip_dirs=[Path(d) for d in (args.skip_dir or [])],
    )
    if args.limit:
        todo = todo[: args.limit]
    logger.info("%d episode(s) to transcribe (%d in feed).", len(todo), len(episodes))

    deadline = time.time() + args.max_hours * 3600 if args.max_hours else None
    audio_seconds = asr_seconds = 0.0
    t_start = time.time()
    finished = 0
    with tempfile.TemporaryDirectory(prefix="backfill-audio-") as tmp, \
            concurrent.futures.ThreadPoolExecutor(max_workers=args.prefetch) as pool:
        tmp_dir = Path(tmp)

        def fetch(ep: Episode) -> Path:
            # Same downloader as the home pipeline, so the audio (and its timing) matches.
            ep_dir = tmp_dir / f"ep{ep.index}"
            path, _ = download_audio(ep, audio_dir=ep_dir, processed_dir=ep_dir, skip_existing=False)
            return path

        # Keep downloads running ahead of the GPU: downloading (~1 min/episode) is
        # otherwise as slow as transcribing on a T4.
        pending = {i: pool.submit(fetch, ep) for i, ep in enumerate(todo[: args.prefetch])}
        for n, ep in enumerate(todo):
            if deadline and time.time() > deadline:
                logger.warning("Time budget reached; stopping cleanly. Re-run to continue.")
                for f in pending.values():
                    f.cancel()
                break
            nxt = n + args.prefetch
            if nxt < len(todo):
                pending[nxt] = pool.submit(fetch, todo[nxt])
            audio_path: Optional[Path] = None
            try:
                audio_path = pending.pop(n).result()
                audio = decode_audio(audio_path)
                if args.clip_seconds:
                    audio = audio[: int(args.clip_seconds * SAMPLE_RATE)]
                ckpt = out_dir / export_name(ep.audio_filename, args.model)
                t0 = time.time()
                words = run_asr(
                    audio, ckpt, args.model, beam_size=args.beam_size, hotwords=args.hotwords,
                    device=device, compute_type=compute_type, batch_size=batch_size,
                )
                el = time.time() - t0
                dur = len(audio) / SAMPLE_RATE
                audio_seconds += dur
                asr_seconds += el
                finished += 1
                logger.info(
                    "[%d/%d] %s: %d words, %.0f min audio, ASR %.0fs (%.0fx realtime)",
                    n + 1, len(todo), ep.audio_filename, len(words), dur / 60, el, dur / max(el, 1e-6),
                )
            except Exception as e:  # keep going; a failed episode is retried next session
                logger.error("[%d/%d] %s failed: %s", n + 1, len(todo), ep.audio_filename, e)
            finally:
                if audio_path is not None:
                    shutil.rmtree(audio_path.parent, ignore_errors=True)

    total = time.time() - t_start
    logger.info(
        "Done: %d episode(s), %.1f h audio in %.1f h wall (%.0fx realtime overall; ASR alone %.0fx).",
        finished, audio_seconds / 3600, total / 3600,
        audio_seconds / max(total, 1e-6), audio_seconds / max(asr_seconds, 1e-6),
    )
    if args.zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(out_dir.glob(f"{EXPORT_PREFIX}*.jsonl")):
                zf.write(f, f.name)
        logger.info("Wrote %s", zip_path)
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    src = Path(args.source).expanduser()
    audio_dir = Path(args.audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    imported = skipped = 0

    def place(name: str, data: bytes) -> None:
        nonlocal imported, skipped
        base = Path(name).name
        if not (base.startswith(EXPORT_PREFIX) and base.endswith(".jsonl")):
            return
        dest = audio_dir / f".{base}"
        if dest.exists() and not args.overwrite:
            skipped += 1
            return
        dest.write_bytes(data)
        imported += 1

    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            for info in zf.infolist():
                place(info.filename, zf.read(info))
    elif src.is_dir():
        for f in sorted(src.glob(f"{EXPORT_PREFIX}*.jsonl")):
            place(f.name, f.read_bytes())
    else:
        logger.error("Not a zip file or directory: %s", src)
        return 2
    logger.info("Imported %d checkpoint(s) into %s (%d already present, kept).", imported, audio_dir, skipped)
    logger.info("Next: uv run python pipeline.py  (ASR is skipped where a complete checkpoint exists)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Transcribe backlog episodes on this machine's GPU")
    r.add_argument("--out", required=True, help="Directory for asr_*.jsonl checkpoints")
    r.add_argument("--feed", default=DEFAULT_FEED_URL)
    r.add_argument("--manifest", default=str(ROOT / "manifest.json"), help="Skip episodes already SUCCESS/PARTIAL here")
    r.add_argument("--model", default=DEFAULT_WHISPER_MODEL)
    r.add_argument("--beam-size", type=int, default=1)
    r.add_argument("--batch-size", type=int, default=None, help="Override auto (16 on GPU, 0 on CPU)")
    r.add_argument("--hotwords", default=DEFAULT_HOTWORDS)
    r.add_argument(
        "--skip-dir", action="append",
        help="Directory of checkpoints from an earlier session to skip (repeatable)",
    )
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--index", type=int, action="append", help="Only these feed indices (repeatable)")
    r.add_argument("--oldest-first", action="store_true")
    r.add_argument("--max-hours", type=float, default=0, help="Stop starting new episodes after this long")
    r.add_argument("--clip-seconds", type=float, default=0, help="Smoke test: only transcribe the first N seconds")
    r.add_argument("--prefetch", type=int, default=2, help="Episodes downloading ahead of the GPU")
    r.add_argument("--allow-cpu", action="store_true")
    r.add_argument("--zip", action="store_true", help="Also write <out>.zip of the checkpoints")
    r.set_defaults(func=cmd_run)

    i = sub.add_parser("import", help="Copy downloaded checkpoints into RawAudio/")
    i.add_argument("source", help="asr.zip or a directory of asr_*.jsonl files")
    i.add_argument("--audio-dir", default=str(DEFAULT_AUDIO_DIR))
    i.add_argument("--overwrite", action="store_true")
    i.set_defaults(func=cmd_import)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
