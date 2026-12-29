"""Sermon-only transcripts: read saved boundaries, and crop full-service Markdown to the sermon.

A sermon-only transcript carries ``scope: "sermon"`` plus ``service_start`` / ``service_end`` in its
frontmatter. Its timestamps restart at 00:00:00, matching the "- Preaching.mp3" cut.

New local transcripts are built sermon-only from word timings (see local_transcriber). This module handles
everything that only has Markdown: Gemini output and transcripts made before sermon-only mode. Older
transcripts can have scrambled timestamps, so a crop is refused, not guessed, when they disagree with
document order around the cut.

CLI (converts existing transcripts; dry run unless --apply):
    uv run python sermon_text.py
    uv run python sermon_text.py --apply [--notebooklm]
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent
TRANSCRIPT_HEADING = "## Verbatim Prosody Transcript"
BACKUP_DIR_NAME = "ProcessedMD_full"

SNAP_S = 5.0                  # a paragraph starting this soon after the boundary is the sermon's first
ORDER_TOLERANCE_S = 120.0     # old transcripts overlap by up to ~100 s where transcription chunks meet
MAX_OVERLAP_S = 300.0         # refuse if more than this much non-sermon text would be kept at either edge
MAX_SERVICE_S = 3 * 3600.0    # later timestamps are model errors (e.g. MM:SS written as HH:MM); ignore them
MIN_SERMON_S = 600.0
MAX_SERMON_S = 5400.0
MIN_START_S = 60.0
MIN_WORDS_PER_MIN = 60.0

# "### Speaker 1 [00:48:54] text" headings, and "[00:48:54] text" lines. Two-part times are only trusted in
# headings: elsewhere "[3:16]" may be a Bible verse.
_MARKER_RE = re.compile(
    r"^(?:###[^\n\[]*\[(?P<h>\d{1,2}:\d{2}(?::\d{2})?)\]|\[(?P<l>\d{1,2}:\d{2}:\d{2})\])", re.MULTILINE
)
_TS_RE = re.compile(r"^(?P<head>###[^\n\[]*)\[(?P<h>\d{1,2}:\d{2}(?::\d{2})?)\]|\[(?P<l>\d{1,2}:\d{2}:\d{2})\]", re.MULTILINE)


class CropError(ValueError):
    """The transcript cannot be cropped reliably from its timestamps."""


def parse_timestamp_to_seconds(ts: str) -> float:
    """Parse 'HH:MM:SS' or 'MM:SS' into float seconds."""
    if not ts:
        return 0.0
    ts = re.sub(r"[^\d:]", "", ts.strip())
    parts = ts.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 1:
            return float(parts[0])
    except (ValueError, TypeError):
        pass
    return 0.0


def format_seconds_to_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


SPEAKER_ALIASES = {
    "Pastor John": "John C. Wood",
    "John Wood": "John C. Wood",
    "Nicholas Gilchrist": "Nick Gilchrist",
}


def canonicalize_speaker(name: Optional[str]) -> str:
    value = (name or "Unknown").strip()
    return SPEAKER_ALIASES.get(value, value)


def preacher_name(*candidates: Optional[str]) -> str:
    """First candidate that names someone, skipping placeholders such as "Speaker 1"."""
    for name in candidates:
        if name and not re.fullmatch(r"\s*(?:unknown(?: author)?|preacher|pastor|(?:speaker|male|female)\b[\s\d]*)?\s*", name, re.I):
            return canonicalize_speaker(name)
    return "Unknown"


def sermon_frontmatter(start_s: float, end_s: float, preacher: str) -> dict:
    return {
        "preacher": preacher.replace('"', "'"),
        "scope": "sermon",
        "service_start": format_seconds_to_timestamp(start_s),
        "service_end": format_seconds_to_timestamp(end_s),
    }


def _split_frontmatter(markdown: str) -> Tuple[str, str]:
    m = re.match(r"---\n.*?\n---\n", markdown, re.DOTALL)
    return (m.group(0), markdown[m.end():]) if m else ("", markdown)


def frontmatter_value(markdown: str, key: str) -> Optional[str]:
    front, _ = _split_frontmatter(markdown)
    m = re.search(rf'^{key}:\s*"?(.*?)"?\s*$', front, re.MULTILINE)
    return m.group(1) if m else None


def saved_sermon_span(markdown: str) -> Optional[Tuple[float, float]]:
    """(start, end) seconds within the full service, or None if this isn't a sermon-only transcript."""
    front, _ = _split_frontmatter(markdown)
    if not re.search(r'^scope:\s*"?sermon"?\s*$', front, re.MULTILINE):
        return None
    vals = [re.search(rf'^{k}:\s*"?([\d:]+)"?\s*$', front, re.MULTILINE) for k in ("service_start", "service_end")]
    if not all(vals):
        return None
    start, end = (parse_timestamp_to_seconds(v.group(1)) for v in vals)
    return (start, end) if end > start else None


def _check_order(times: List[float], cut: int, at: float, edge: str) -> None:
    before = max(times[:cut], default=-math.inf)
    after = min(times[cut:], default=math.inf)
    if before > at + ORDER_TOLERANCE_S or after < at - ORDER_TOLERANCE_S:
        raise CropError(f"timestamps are out of order around the sermon {edge}")


def crop_body(body: str, start_s: float, end_s: float) -> str:
    """Keep the timestamped blocks overlapping [start_s, end_s) and restart their timestamps at zero."""
    marks = [(m.start(), parse_timestamp_to_seconds(m.group("h") or m.group("l"))) for m in _MARKER_RE.finditer(body)]
    marks = [m for m in marks if m[1] <= MAX_SERVICE_S]
    if not marks:
        raise CropError("no timestamps in the transcript")
    times = [t for _, t in marks]

    # First block: the one starting at (or just after) the boundary, else the one containing it.
    first = next((i for i, t in enumerate(times) if t >= start_s), len(times))
    if first == len(times) or (times[first] > start_s + SNAP_S and first > 0):
        first -= 1
    _check_order(times, first + (times[first] < start_s), start_s, "start")
    if start_s - times[first] > MAX_OVERLAP_S:
        raise CropError(f"no timestamp within {MAX_OVERLAP_S / 60:.0f} min before the sermon start")
    if times[first] - start_s > MAX_OVERLAP_S:
        raise CropError("the transcript is missing the beginning of the sermon")

    last = max((i for i in range(first, len(times)) if times[i] < end_s), default=first) + 1
    _check_order(times, last, end_s, "end")
    if last < len(times) and times[last] - end_s > MAX_OVERLAP_S:
        raise CropError(f"no timestamp within {MAX_OVERLAP_S / 60:.0f} min after the sermon end")

    text = body[marks[first][0]: marks[last][0] if last < len(marks) else len(body)]

    shown = 0.0

    def rebase(m: re.Match) -> str:
        nonlocal shown
        ts = parse_timestamp_to_seconds(m.group("h") or m.group("l"))
        if ts <= MAX_SERVICE_S:  # an impossible time repeats the last good one
            shown = max(0.0, ts - start_s)
        return f"{m.group('head') or ''}[{format_seconds_to_timestamp(shown)}]"

    return _TS_RE.sub(rebase, text).strip()


def crop_markdown(markdown: str, start_s: float, end_s: float, preacher: str) -> str:
    """Return the sermon-only version of a full-service transcript. Raises CropError if unreliable."""
    if saved_sermon_span(markdown):
        return markdown
    if end_s <= start_s:
        raise CropError("sermon end is not after its start")
    front, rest = _split_frontmatter(markdown)
    head, sep, body = rest.partition(TRANSCRIPT_HEADING)
    if not front or not sep:
        raise CropError("unrecognized transcript layout")
    text = crop_body(body, start_s, end_s)
    words = len(re.sub(r"\[[^\]]*\]", " ", text).split())
    if words < MIN_WORDS_PER_MIN * (end_s - start_s) / 60:
        raise CropError(f"only {words} words found for a {(end_s - start_s) / 60:.0f} min sermon")
    extra = "".join(f'{k}: "{v}"\n' for k, v in sermon_frontmatter(start_s, end_s, preacher).items())
    return f"{front[: -len('---' + chr(10))]}{extra}---\n{head}{sep}\n\n{text}\n"


def crop_file(md_path: Path, start_s: float, end_s: float, preacher: str, backup_dir: Path) -> bool:
    """Crop a transcript in place, keeping the full-service original in backup_dir. False if already cropped."""
    markdown = md_path.read_text(encoding="utf-8")
    if saved_sermon_span(markdown):
        return False
    cropped = crop_markdown(markdown, start_s, end_s, preacher)
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(md_path, backup_dir / md_path.name)
    tmp = md_path.with_suffix(f".{os.getpid()}.tmp.md")
    tmp.write_text(cropped, encoding="utf-8")
    os.replace(tmp, md_path)
    return True


# ---------------------------------------------------------------------------
# Converting existing transcripts
# ---------------------------------------------------------------------------


@dataclass
class ConversionPlan:
    ready: List[Tuple[Path, float, float, str]] = field(default_factory=list)
    review: List[Tuple[Path, str]] = field(default_factory=list)
    already: int = 0


def boundary_concern(start_s: float, end_s: float) -> Optional[str]:
    """Why a saved boundary deserves a human look before it is used to discard text."""
    length = end_s - start_s
    if start_s < MIN_START_S:
        return f"sermon starts at {format_seconds_to_timestamp(start_s)}"
    if length < MIN_SERMON_S:
        return f"sermon is only {length / 60:.1f} min"
    if length > MAX_SERMON_S:
        return f"sermon is {length / 60:.0f} min"
    return None


def plan_conversion(manifest: dict, processed_dir: Path, only: Optional[str] = None) -> ConversionPlan:
    plan = ConversionPlan()
    by_md = {r.get("md_file"): r for r in manifest.values() if isinstance(r, dict)}
    for md_path in sorted(processed_dir.glob("*.md")):
        if only and md_path.name != only:
            continue
        markdown = md_path.read_text(encoding="utf-8")
        if saved_sermon_span(markdown):
            plan.already += 1
            continue
        rec = by_md.get(md_path.name) or {}
        if not rec.get("preaching_start") or not rec.get("preaching_end"):
            plan.review.append((md_path, "no saved sermon boundary"))
            continue
        start = parse_timestamp_to_seconds(rec["preaching_start"])
        end = parse_timestamp_to_seconds(rec["preaching_end"])
        preacher = preacher_name(rec.get("speaker_name"), frontmatter_value(markdown, "author"))
        concern = None if only else boundary_concern(start, end)  # naming a file means it was reviewed
        try:
            crop_markdown(markdown, start, end, preacher)
        except CropError as e:
            concern = str(e)
        if concern:
            plan.review.append((md_path, concern))
        else:
            plan.ready.append((md_path, start, end, preacher))
    return plan


def _update_notebooklm(processed_dir: Path) -> None:
    from notebooklm_sync import NotebookLMSync, compute_sha256

    syncer = NotebookLMSync()
    if not syncer.is_available:
        print("NotebookLM: not signed in, skipped. Run `uv run notebooklm login`, then repeat with --notebooklm.")
        return
    done_bundles = set()
    for md_path in sorted(processed_dir.glob("*.md")):
        if not saved_sermon_span(md_path.read_text(encoding="utf-8")):
            continue
        if syncer.journal.get_digest(md_path.stem) == compute_sha256(md_path):
            continue
        bundle = syncer.journal.get_bundle_for_episode(md_path.stem)
        if bundle and bundle in done_bundles:  # replacing one episode re-renders its whole bundle
            syncer.journal.record_digest(md_path.stem, compute_sha256(md_path))
            continue
        ok = syncer.replace_transcript(md_path)
        print(f"NotebookLM: {'updated' if ok else 'FAILED'} {bundle or md_path.stem}")
        if ok and bundle:
            done_bundles.add(bundle)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Convert full-service transcripts to sermon-only (dry run by default)")
    p.add_argument("--apply", action="store_true", help="Write changes; originals are kept in ProcessedMD_full/")
    p.add_argument("--file", help="Convert just this transcript, accepting an unusual sermon start or length")
    p.add_argument("--notebooklm", action="store_true", help="With --apply: also replace changed NotebookLM sources")
    p.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    p.add_argument("--processed-dir", type=Path, default=ROOT / "ProcessedMD")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    plan = plan_conversion(manifest, args.processed_dir, only=args.file)
    print(f"Ready to crop: {len(plan.ready)} | Needs review: {len(plan.review)} | Already sermon-only: {plan.already}")
    for md_path, reason in plan.review:
        print(f"  REVIEW  {md_path.name}: {reason}")
    if not args.apply:
        print("Dry run: nothing changed. Add --apply to crop the ready ones.")
        return 0

    from drive_sync import DriveUploader

    # Only the local mirror overwrites in place; the REST API would create duplicate files.
    uploader = DriveUploader()
    mirror = uploader.local_drive_path if uploader.local_drive_path and uploader.local_drive_path.exists() else None
    for md_path, start, end, preacher in plan.ready:
        crop_file(md_path, start, end, preacher, args.processed_dir.parent / BACKUP_DIR_NAME)
        if mirror:
            uploader.upload_markdown(md_path)
    print(f"Cropped {len(plan.ready)} transcript(s); originals are in {args.processed_dir.parent / BACKUP_DIR_NAME}")
    if not mirror:
        print("Google Drive folder not found on this machine; Drive copies were not updated.")
    if args.notebooklm:
        _update_notebooklm(args.processed_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
