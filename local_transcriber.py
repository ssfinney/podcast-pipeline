"""Local, zero-API-cost transcription with *measured* prosody.

Pipeline:
1. Decode audio once to 16 kHz mono float (ffmpeg).
2. Speech-to-text with faster-whisper on CPU (VAD-filtered, word timestamps),
   checkpointed per segment so an interrupted multi-hour run resumes.
3. Acoustic measurement: pitch (Praat via parselmouth) and loudness (RMS dB).
4. Annotation from measurements, not model perception:
   - ``[pause: 1.2s]``     gaps between words
   - ``**word**``          words markedly louder/higher than the local baseline
   - ``[rising pitch]`` / ``[pitch drop]``  phrase-final pitch movement
   - ``[non-speech: 2m05s]`` long VAD gaps (worship music, video, silence)
   - ``### Speaker [HH:MM:SS]`` paragraph headings (no diarization: speaker is unnamed)

Output matches the markup the trimmer and validator already parse.
Install with: ``uv sync --extra local``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
# Punctuated text fed to every decoding window. With condition_on_previous_text=False
# (which prevents repetition loops) Whisper otherwise drops most punctuation; this
# restores it (measured: 63 -> 83 sentence ends on a 6-minute sermon excerpt).
DEFAULT_HOTWORDS = "Welcome, church. Let's pray: Lord Jesus, thank You. Amen."

STOPWORDS = frozenset(
    """a all an and are as at be been but by can did do does for from had has have he her him his how i if in
    into is it its just me my no not of on or our out she so than that the their them then there these they
    this to up us was we were what when which who will with would you your yeah oh um uh""".split()
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Word:
    start: float
    end: float
    text: str
    probability: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProsodyConfig:
    pause_min_s: float = 0.8           # gaps >= this become [pause: Xs]
    nonspeech_min_s: float = 15.0      # gaps >= this become [non-speech: ...] + new paragraph
    paragraph_gap_s: float = 2.0       # start a new heading after a gap this long...
    paragraph_max_s: float = 90.0      # ...or once a paragraph runs this long (at a sentence end)
    baseline_window_s: float = 30.0    # +/- seconds of context for the local loudness/pitch baseline
    stress_z: float = 1.8              # combined z-score threshold for **stress**
    stress_min_gap_words: int = 4      # no two stressed words closer than this
    phrase_gap_s: float = 0.35         # phrase boundary for pitch-movement analysis
    phrase_min_s: float = 1.0
    rise_semitones: float = 3.0        # phrase-final rise >= this -> [rising pitch]
    drop_semitones: float = 5.0        # phrase-final fall >= this -> [pitch drop]


@dataclass
class AcousticTrack:
    """A value sampled at fixed hop; NaN where undefined (e.g., unvoiced pitch)."""

    hop_s: float
    values: "object"  # numpy array

    def span(self, start: float, end: float):
        import numpy as np

        i0 = max(0, int(start / self.hop_s))
        i1 = max(i0 + 1, int(end / self.hop_s))
        seg = self.values[i0:i1]
        return seg if len(seg) else np.array([np.nan])


@dataclass
class LocalTranscriptStats:
    words: int = 0
    speech_minutes: float = 0.0
    words_per_speech_minute: float = 0.0
    stress_marks: int = 0
    pause_tags: int = 0
    pitch_tags: int = 0
    nonspeech_tags: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Audio decoding and measurement
# ---------------------------------------------------------------------------


def decode_audio(path: Path, sample_rate: int = SAMPLE_RATE):
    """Decode any ffmpeg-readable file to mono float32 at `sample_rate`."""
    import numpy as np
    from ffmpeg_setup import ensure_ffmpeg

    ensure_ffmpeg()  # the standalone CLI imports nothing else that does this
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found")
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-"],
        capture_output=True, check=True, timeout=1800,
    )
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def measure_intensity(audio, sample_rate: int = SAMPLE_RATE, hop_s: float = 0.01, win_s: float = 0.03) -> AcousticTrack:
    """Frame-wise RMS level in dBFS."""
    import numpy as np

    hop = int(hop_s * sample_rate)
    win = int(win_s * sample_rate)
    n = max(0, (len(audio) - win) // hop + 1)
    if n == 0:
        return AcousticTrack(hop_s, np.array([], dtype=np.float32))
    sq = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    idx = np.arange(n) * hop
    rms = np.sqrt((sq[idx + win] - sq[idx]) / win)
    return AcousticTrack(hop_s, (20 * np.log10(rms + 1e-6)).astype(np.float32))


def measure_pitch(audio, sample_rate: int = SAMPLE_RATE, hop_s: float = 0.01) -> AcousticTrack:
    """F0 in semitones re 100 Hz (NaN when unvoiced), via Praat's autocorrelation tracker."""
    import numpy as np
    import parselmouth

    snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=sample_rate)
    pitch = snd.to_pitch(time_step=hop_s, pitch_floor=70.0, pitch_ceiling=450.0)
    f0 = pitch.selected_array["frequency"].astype(np.float64)
    f0[f0 <= 0] = np.nan
    st = 12 * np.log2(f0 / 100.0)
    # Praat frames start at pitch.xs()[0]; left-pad so index*hop ~= time.
    pad = int(round(pitch.xs()[0] / hop_s)) if len(f0) else 0
    return AcousticTrack(hop_s, np.concatenate([np.full(pad, np.nan), st]).astype(np.float32))


# ---------------------------------------------------------------------------
# Speech-to-text (faster-whisper) with checkpointing
# ---------------------------------------------------------------------------


def _load_checkpoint(path: Path) -> List[dict]:
    """Load valid checkpoint records; truncate any partial tail so later appends stay readable."""
    segments = []
    if not path.exists():
        return segments
    valid_bytes = 0
    raw = path.read_bytes()
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break  # interrupted write: no newline yet
        try:
            segments.append(json.loads(line))
        except json.JSONDecodeError:
            break
        valid_bytes += len(line)
    if valid_bytes < len(raw):
        logger.warning("Truncating %d bytes of partial checkpoint data in %s", len(raw) - valid_bytes, path.name)
        with open(path, "r+b") as fh:
            fh.truncate(valid_bytes)
    return segments


def run_asr(
    audio,
    checkpoint_path: Path,
    model_name: str = DEFAULT_WHISPER_MODEL,
    cpu_threads: int = 0,
    beam_size: int = 1,
    hotwords: Optional[str] = DEFAULT_HOTWORDS,
    device: str = "cpu",
    compute_type: str = "int8",
    batch_size: int = 0,
) -> List[Word]:
    """Transcribe with word timestamps, appending each segment to a JSONL checkpoint.

    ``batch_size > 0`` uses faster-whisper's batched pipeline (for GPUs). The checkpoint
    format is identical either way, so a checkpoint produced on a cloud GPU is picked up
    here as complete and ASR is skipped.
    """
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    done = _load_checkpoint(checkpoint_path)
    resume_at = done[-1]["end"] if done else 0.0
    total_s = len(audio) / SAMPLE_RATE
    if done and checkpoint_is_complete(done, total_s):
        logger.info("ASR checkpoint complete (%d segments).", len(done))
    else:
        if done:
            logger.info("Resuming ASR at %.0fs of %.0fs from checkpoint.", resume_at, total_s)
        model = WhisperModel(
            model_name, device=device, compute_type=compute_type,
            cpu_threads=cpu_threads or (os.cpu_count() or 4),
        )
        offset = resume_at
        common = dict(
            language="en",
            beam_size=beam_size,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,  # stops one bad segment from seeding a loop
            hotwords=hotwords or None,
        )
        clip = audio[int(offset * SAMPLE_RATE):]
        if batch_size > 0:
            segments, _info = BatchedInferencePipeline(model).transcribe(clip, batch_size=batch_size, **common)
        else:
            segments, _info = model.transcribe(clip, hallucination_silence_threshold=2.0, **common)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_path, "a", encoding="utf-8") as fh:
            for seg in segments:
                rec = {
                    "start": round(seg.start + offset, 3),
                    "end": round(seg.end + offset, 3),
                    "text": seg.text,
                    "words": [
                        [round(w.start + offset, 3), round(w.end + offset, 3), w.word, round(w.probability, 3)]
                        for w in (seg.words or [])
                    ],
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done.append(rec)
                if len(done) % 50 == 0:
                    logger.info("ASR progress: %s / %s", _fmt_ts(rec["end"]), _fmt_ts(total_s))
            # Sentinel so a resume knows the tail (often non-speech) was processed.
            sentinel = {"start": total_s, "end": total_s, "text": "", "words": []}
            fh.write(json.dumps(sentinel) + "\n")
            done.append(sentinel)

    return collapse_repeats([Word(w[0], w[1], w[2].strip(), w[3]) for seg in done for w in seg["words"] if w[2].strip()])


def checkpoint_is_complete(records: List[dict], total_s: float, tolerance_s: float = 2.0) -> bool:
    """True when the checkpoint's final sentinel reaches the end of the audio."""
    return bool(records) and records[-1].get("text") == "" and total_s - records[-1]["end"] < tolerance_s


def collapse_repeats(words: List[Word], max_repeats: int = 3, max_ngram: int = 8) -> List[Word]:
    """Drop runaway repetition (e.g., a chorus 'transcribed' 20 times during music)."""
    out: List[Word] = []
    for w in words:
        out.append(w)
        for n in range(1, max_ngram + 1):
            span = n * (max_repeats + 1)
            if len(out) < span:
                break
            tail = [x.text.lower().strip(".,!?;:") for x in out[-span:]]
            unit = tail[-n:]
            if all(tail[i * n:(i + 1) * n] == unit for i in range(max_repeats + 1)):
                del out[-n:]
                break
    return out


# ---------------------------------------------------------------------------
# Annotation from measurements
# ---------------------------------------------------------------------------


def _fmt_ts(sec: float) -> str:
    sec = max(0, int(sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def _fmt_dur(sec: float) -> str:
    sec = int(round(sec))
    return f"{sec // 60}m{sec % 60:02d}s"


def render_plain(words: Sequence[Word], line_s: float = 12.0, gap_s: float = 2.0, nonspeech_s: float = 15.0) -> str:
    """Unannotated text with a start-end time on each short line, for finding the sermon boundaries."""
    lines: List[str] = []
    cur: List[Word] = []

    def flush():
        if cur:
            text = re.sub(r" (?=['\u2019])", "", " ".join(w.text for w in cur))
            lines.append(f"[{_fmt_ts(cur[0].start)} - {_fmt_ts(math.ceil(cur[-1].end))}] {text}")
            cur.clear()

    prev_end = 0.0
    for w in words:
        gap = w.start - prev_end
        if cur and (
            gap >= gap_s
            or (w.start - cur[0].start >= line_s and _ends_sentence(cur[-1].text))
            or w.start - cur[0].start >= 3 * line_s
        ):
            flush()
        if gap >= nonspeech_s:
            lines.append(f"[non-speech: {_fmt_dur(gap)}]")
        cur.append(w)
        prev_end = w.end
    flush()
    return "\n".join(lines)


def _nanmedian(x):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else float("nan")


def _robust_z(values, times, window_s: float):
    """z-score of each value against the median/MAD of values within +/- window_s."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    z = np.zeros_like(values)
    lo = hi = 0
    for i, t in enumerate(times):
        while times[lo] < t - window_s:
            lo += 1
        while hi < len(times) and times[hi] <= t + window_s:
            hi += 1
        win = values[lo:hi]
        win = win[~np.isnan(win)]
        if len(win) < 8 or np.isnan(values[i]):
            continue
        med = np.median(win)
        mad = np.median(np.abs(win - med)) * 1.4826
        z[i] = (values[i] - med) / mad if mad > 1e-6 else 0.0
    return z


def _nanmean(x) -> float:
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else float("nan")


def _is_content_word(text: str) -> bool:
    core = re.sub(r"[^A-Za-z']", "", text).strip("'").lower()
    return len(core) >= 3 and core not in STOPWORDS


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "?", "!"))


def annotate_words(
    words: Sequence[Word],
    intensity: AcousticTrack,
    pitch: AcousticTrack,
    cfg: Optional[ProsodyConfig] = None,
) -> Tuple[str, LocalTranscriptStats]:
    """Render words into prosody-annotated Markdown using acoustic measurements."""
    import numpy as np

    cfg = cfg or ProsodyConfig()
    stats = LocalTranscriptStats(words=len(words))
    if not words:
        stats.warnings.append("No speech recognized.")
        return "", stats

    mids = [(w.start + w.end) / 2 for w in words]
    loud = [_nanmean(intensity.span(w.start, w.end)) for w in words]
    f0 = [_nanmedian(pitch.span(w.start, w.end)) for w in words]
    z_loud = _robust_z(loud, mids, cfg.baseline_window_s)
    z_f0 = _robust_z(f0, mids, cfg.baseline_window_s)
    score = z_loud + 0.5 * z_f0

    stressed = set()
    last_idx = -10**9
    for i, w in enumerate(words):
        if score[i] >= cfg.stress_z and _is_content_word(w.text) and i - last_idx >= cfg.stress_min_gap_words:
            stressed.add(i)
            last_idx = i

    # Phrase-final pitch movement
    pitch_tag = {}
    phrase_start = 0
    for i in range(len(words)):
        at_end = i == len(words) - 1 or words[i + 1].start - words[i].end >= cfg.phrase_gap_s or _ends_sentence(words[i].text)
        if not at_end:
            continue
        p0, p1 = words[phrase_start].start, words[i].end
        if p1 - p0 >= cfg.phrase_min_s:
            tail_start = p1 - min(0.5, 0.3 * (p1 - p0))
            head = _nanmedian(pitch.span(p0, tail_start))
            tail = _nanmedian(pitch.span(tail_start, p1))
            if not (np.isnan(head) or np.isnan(tail)):
                delta = tail - head
                if delta >= cfg.rise_semitones:
                    pitch_tag[i] = "[rising pitch]"
                elif delta <= -cfg.drop_semitones:
                    pitch_tag[i] = "[pitch drop]"
        phrase_start = i + 1

    # Render
    lines: List[str] = []
    para: List[str] = []
    para_start = words[0].start

    def flush():
        if para:
            lines.append(f"### Speaker [{_fmt_ts(para_start)}]")
            lines.append(" ".join(para))
            lines.append("")

    for i, w in enumerate(words):
        if i > 0:
            gap = w.start - words[i - 1].end
            if gap >= cfg.nonspeech_min_s:
                flush()
                para = []
                lines.append(f"[non-speech: {_fmt_dur(gap)}]")
                lines.append("")
                stats.nonspeech_tags += 1
                para_start = w.start
            elif gap >= cfg.paragraph_gap_s or (
                w.start - para_start >= cfg.paragraph_max_s and _ends_sentence(words[i - 1].text)
            ):
                if gap >= cfg.pause_min_s:
                    para.append(f"[pause: {gap:.1f}s]")
                    stats.pause_tags += 1
                flush()
                para = []
                para_start = w.start
            elif gap >= cfg.pause_min_s:
                para.append(f"[pause: {gap:.1f}s]")
                stats.pause_tags += 1

        token = w.text
        if i in stressed:
            m = re.match(r"^(\W*)(.*?)(\W*)$", token)
            token = f"{m.group(1)}**{m.group(2)}**{m.group(3)}" if m and m.group(2) else token
            stats.stress_marks += 1
        # Whisper splits contractions ("y" + "'all"); glue them back on.
        if para and re.match(r"^\*{0,2}'", token) and not para[-1].startswith("["):
            para[-1] = para[-1] + token
        else:
            para.append(token)
        if i in pitch_tag:
            para.append(pitch_tag[i])
            stats.pitch_tags += 1
    flush()

    speech_s = sum(max(0.0, w.end - w.start) for w in words)
    span_s = max(1.0, words[-1].end - words[0].start)
    stats.speech_minutes = round(speech_s / 60, 1)
    stats.words_per_speech_minute = round(len(words) / (span_s / 60), 1)
    return "\n".join(lines).strip() + "\n", stats


# ---------------------------------------------------------------------------
# Transcriber facade (drop-in for ProsodyTranscriber in the pipeline)
# ---------------------------------------------------------------------------


@dataclass
class ServiceASR:
    """Full-service speech-to-text, before any prosody measurement."""

    audio: "object"  # numpy array
    words: List[Word]
    duration_s: float

    def plain_text(self) -> str:
        return render_plain(self.words)


class LocalProsodyTranscriber:
    """Same interface the pipeline uses on ProsodyTranscriber, but runs entirely on this machine."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        cpu_threads: int = 0,
        beam_size: Optional[int] = None,
        prosody: Optional[ProsodyConfig] = None,
    ):
        try:
            import faster_whisper  # noqa: F401
            import parselmouth  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                "Local transcription dependencies missing. Run `uv sync --extra local` "
                "(or use --transcriber gemini)."
            ) from e
        self.model_name = model_name or os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
        self.cpu_threads = cpu_threads or int(os.getenv("WHISPER_THREADS", "0") or 0)
        self.beam_size = beam_size or int(os.getenv("WHISPER_BEAM_SIZE", "1") or 1)
        self.hotwords = os.getenv("WHISPER_HOTWORDS", DEFAULT_HOTWORDS)
        self.prosody = prosody or ProsodyConfig()
        self.last_model_used: Optional[str] = None
        self.last_stats: Optional[LocalTranscriptStats] = None

    def checkpoint_path(self, audio_path: Path) -> Path:
        safe_model = re.sub(r"[^\w.-]", "_", self.model_name)
        return audio_path.parent / f".asr_{audio_path.stem}.{safe_model}.jsonl"

    def transcribe_service(self, audio_path: Path, force: bool = False) -> ServiceASR:
        """Speech-to-text only (resumes from, or fully reuses, the checkpoint)."""
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            raise FileNotFoundError(f"Audio file not found or empty: {audio_path}")
        ckpt = self.checkpoint_path(audio_path)
        if force:
            ckpt.unlink(missing_ok=True)

        logger.info("Decoding %s ...", audio_path.name)
        audio = decode_audio(audio_path)
        logger.info("Local ASR (%s, beam %d) on %s of audio ...", self.model_name, self.beam_size, _fmt_ts(len(audio) / SAMPLE_RATE))
        words = run_asr(audio, ckpt, self.model_name, self.cpu_threads, self.beam_size, self.hotwords)

        self.last_model_used = f"local:{self.model_name}"
        return ServiceASR(audio=audio, words=words, duration_s=len(audio) / SAMPLE_RATE)

    def transcribe_audio_file(self, audio_path: Path, episode=None, force: bool = False, **_ignored) -> str:
        """Annotated transcript of the whole file."""
        service = self.transcribe_service(audio_path, force=force)
        return self.annotate(service, 0.0, service.duration_s, label=audio_path.stem)

    def annotate(self, service: ServiceASR, start_s: float, end_s: float, label: str = "") -> str:
        """Measure prosody for [start_s, end_s] only; timestamps in the result restart at zero."""
        audio = service.audio[int(start_s * SAMPLE_RATE): int(end_s * SAMPLE_RATE)]
        words = [
            Word(max(0.0, w.start - start_s), w.end - start_s, w.text, w.probability)
            for w in service.words
            if start_s <= (w.start + w.end) / 2 <= end_s
        ]
        logger.info("Measuring pitch and loudness of %s ...", _fmt_dur(len(audio) / SAMPLE_RATE))
        intensity = measure_intensity(audio)
        pitch = measure_pitch(audio)
        text, stats = annotate_words(words, intensity, pitch, self.prosody)

        if stats.words and not (60 <= stats.words_per_speech_minute <= 260):
            stats.warnings.append(f"Unusual speech rate {stats.words_per_speech_minute} wpm")
        for warn in stats.warnings:
            logger.warning("[%s] %s", label, warn)
        logger.info("Local transcript stats: %s", json.dumps(stats.to_dict()))

        self.last_stats = stats
        return text

    def create_formatted_markdown(
        self, raw_transcript: str, episode, audio_path: Path, output_dir: Path, extra_frontmatter: Optional[dict] = None
    ) -> Path:
        from transcriber import write_transcript_markdown

        return write_transcript_markdown(
            raw_transcript, episode, audio_path, output_dir,
            extra_frontmatter={
                "transcription": f"local faster-whisper ({self.model_name})",
                "prosody": "measured (pitch/loudness/timing); speaker unlabeled",
                **(extra_frontmatter or {}),
            },
        )


def _iter_cli(argv: Optional[Iterable[str]] = None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Local Whisper transcription with measured prosody")
    p.add_argument("audio", type=Path)
    p.add_argument("--model", default=None)
    p.add_argument("--out", type=Path, default=None, help="Write annotated transcript here")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    t = LocalProsodyTranscriber(model_name=args.model)
    text = t.transcribe_audio_file(args.audio, force=args.force)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    _iter_cli()
