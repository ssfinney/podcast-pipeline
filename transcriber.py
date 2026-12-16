"""Transcriber module using Google GenAI SDK for high-throughput, resilient prosody-aware audio transcription."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import dotenv_values, load_dotenv

from google import genai
from google.genai import types
from ffmpeg_setup import ensure_ffmpeg

from downloader import Episode
from quota import BudgetExhausted, DailyBudget, gemini_daily_budget

# Initialize ffmpeg paths
ensure_ffmpeg()

load_dotenv()
logger = logging.getLogger(__name__)

# Model preference order for Google AI Studio API (free-tier Flash models only; no Pro
# fallback). Every call is also capped by a per-model local daily budget (quota.py).
DEFAULT_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
]



PROSODY_TRANSCRIPTION_PROMPT = """Transcribe the audio verbatim while capturing full vocal prosody, emotion, and cadence:
* **Vocal Stress:** Wrap strongly emphasized or punchy words in **bold**.
* **Pitch & Inflection:** Insert bracketed inline tags for noticeable pitch shifts or tone (e.g., [rising pitch / skeptical], [pitch drop / definitive], [whispering], [laughing]).
* **Pauses & Cadence:** Annotate deliberate silences or hesitation with duration (e.g., [pause: 1.5s]).
* **Structure:** Format with speaker labels and timestamps: ### Speaker Name [HH:MM:SS]."""

PROSODY_CHUNK_PROMPT = """Transcribe this audio segment verbatim while capturing full vocal prosody, emotion, and cadence:
* **Vocal Stress:** Wrap strongly emphasized or punchy words in **bold**.
* **Pitch & Inflection:** Insert bracketed inline tags for noticeable pitch shifts or tone (e.g., [rising pitch / skeptical], [pitch drop / definitive], [whispering], [laughing]).
* **Pauses & Cadence:** Annotate deliberate silences or hesitation with duration (e.g., [pause: 1.5s]).
* **Structure:** Format with speaker labels and timestamps: ### Speaker Name [HH:MM:SS]."""

# Global lock to serialize audio upload bursts and prevent upstream bandwidth congestion
_UPLOAD_LOCK = threading.Lock()

def get_gemini_api_key(preferred_key: Optional[str] = None) -> str:
    """
    Resolve the single GEMINI_API_KEY with strict priority:
    1. Explicit caller preferred_key
    2. Repository .env file GEMINI_API_KEY (via dotenv_values). If .env exists, its key is authoritative (blank = fail-closed, no inherited fallback).
    3. Environment variable fallback (os.getenv) only when .env file is absent.
    """
    if preferred_key and preferred_key.strip():
        return preferred_key.strip()

    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        file_vals = dotenv_values(env_path)
        # Authoritative: if .env is present, return file value directly (blank fails closed)
        return (file_vals.get("GEMINI_API_KEY") or "").strip()

    return os.getenv("GEMINI_API_KEY", "").strip()

def get_gemini_api_keys() -> List[str]:
    """Retrieve the single GEMINI_API_KEY as a list."""
    key = get_gemini_api_key()
    return [key] if key else []


def create_genai_clients(preferred_key: Optional[str] = None) -> List[genai.Client]:
    """Create a genai.Client instance strictly using the resolved Google AI Studio GEMINI_API_KEY."""
    key = get_gemini_api_key(preferred_key)
    if not key:
        raise ValueError("No valid GEMINI_API_KEY found in repository .env, arguments, or environment.")

    try:
        client = genai.Client(
            api_key=key,
            vertexai=False,
            http_options=types.HttpOptions(timeout=180_000),  # 180 seconds
        )
        return [client]
    except Exception as e:
        logger.warning(f"Could not initialize AI Studio API key client: {e}")
        raise
def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def adjust_chunk_timestamps(chunk_text: str, start_sec: float) -> str:
    """Adjust chunk-relative timestamps [HH:MM:SS] to absolute recording time."""
    if start_sec <= 0:
        return chunk_text

    def replace_ts(match):
        ts_str = match.group(1)
        parts = ts_str.split(":")
        try:
            if len(parts) == 3:
                s = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
            elif len(parts) == 2:
                s = int(parts[0]) * 60 + int(parts[1])
            else:
                return match.group(0)

            abs_s = start_sec + s
            h = int(abs_s // 3600)
            m = int((abs_s % 3600) // 60)
            sec = int(abs_s % 60)
            return f"[{h:02d}:{m:02d}:{sec:02d}]"
        except Exception:
            return match.group(0)

    pattern = r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]"
    return re.sub(pattern, replace_ts, chunk_text)


def get_audio_duration(audio_path: Path) -> float:
    """Get the duration of an audio file in seconds via ffprobe."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 0.0
    try:
        cmd = [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", str(audio_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        data = json.loads(res.stdout)
        return float(data.get("format", {}).get("duration", 0.0))
    except Exception as e:
        logger.warning(f"Could not determine audio duration for {audio_path}: {e}")
        return 0.0


class ProsodyTranscriber:
    """Manages audio upload, Gemini prosody transcription, parallel chunking, caching, and file cleanup."""

    def __init__(self, api_key: Optional[str] = None, preferred_model: Optional[str] = None):
        self.clients = create_genai_clients(preferred_key=api_key)
        self.preferred_model = preferred_model or os.getenv("GEMINI_MODEL", DEFAULT_MODELS[0])
        self.last_model_used: Optional[str] = None
        self.budget = DailyBudget()
        self.daily_limit = gemini_daily_budget()

    @property
    def client(self) -> genai.Client:
        return self.clients[0]

    def _extract_response_text(self, response) -> str:
        """Extract text cleanly from Gemini response object."""
        if hasattr(response, "text") and response.text:
            return response.text.strip()
        if response.candidates:
            for cand in response.candidates:
                if cand.content and cand.content.parts:
                    texts = []
                    for part in cand.content.parts:
                        if hasattr(part, "text") and part.text:
                            texts.append(part.text)
                    if texts:
                        return "\n".join(texts).strip()
        return ""

    def _transcribe_single_file(
        self,
        file_path: Path,
        prompt: str,
        preferred_model: Optional[str] = None,
        max_model_retries: int = 5,
    ) -> str:
        """
        Generate prosody transcription for an audio file/chunk via Google AI Studio Gemini Files API and resilient retry.
        """
        models_to_try = []
        pref = preferred_model or self.preferred_model
        if pref:
            models_to_try.append(pref)
        for m in DEFAULT_MODELS:
            if m not in models_to_try:
                models_to_try.append(m)

        last_error = None
        budget_blocked: set = set()

        # Iterate across available clients (Vertex AI first, then API keys)
        for client_idx, client in enumerate(self.clients):
            is_vertex = getattr(client, "vertexai", False)
            uploaded_file = None
            audio_content = None

            advance_client = False
            try:
                # On Vertex AI, pass audio bytes directly (fast, zero upload/delete overhead)
                if is_vertex:
                    audio_bytes = file_path.read_bytes()
                    audio_content = types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3")

                for model_name in models_to_try:
                    for attempt in range(1, max_model_retries + 1):
                        if not self.budget.try_consume(f"gemini:{model_name}", self.daily_limit):
                            logger.warning(f"[{file_path.stem}] Daily budget for '{model_name}' used up; skipping model.")
                            budget_blocked.add(model_name)
                            break
                        try:
                            # On Developer API keys, upload remote file
                            if not is_vertex and not uploaded_file:
                                with _UPLOAD_LOCK:
                                    logger.info(f"[{file_path.stem}] Uploading to Gemini Files API ({file_path.stat().st_size / (1024*1024):.2f} MB) via Client {client_idx+1}...")
                                    uploaded_file = client.files.upload(file=str(file_path))

                                poll_start = time.time()
                                while uploaded_file.state.name == "PROCESSING":
                                    if time.time() - poll_start > 180:
                                        stale_file = uploaded_file
                                        uploaded_file = None
                                        try:
                                            client.files.delete(name=stale_file.name)
                                        except Exception:
                                            pass
                                        raise TimeoutError(f"Timeout waiting for audio file {stale_file.name} to process.")
                                    time.sleep(1.0)
                                    uploaded_file = client.files.get(name=uploaded_file.name)

                                if uploaded_file.state.name != "ACTIVE":
                                    stale_file = uploaded_file
                                    uploaded_file = None
                                    try:
                                        client.files.delete(name=stale_file.name)
                                    except Exception:
                                        pass
                                    raise RuntimeError(f"Audio file failed processing on Gemini: state={stale_file.state.name}")

                            payload_content = audio_content if is_vertex else uploaded_file
                            client_label = "Vertex AI" if is_vertex else f"Key {client_idx+1}"
                            logger.info(f"[{file_path.stem}] Transcribing via '{model_name}' ({client_label}, attempt {attempt}/{max_model_retries})...")
                            t0 = time.time()
                            response = client.models.generate_content(
                                model=model_name,
                                contents=[payload_content, prompt],
                                config=types.GenerateContentConfig(
                                    temperature=0.2,
                                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                                ),
                            )
                            text = self._extract_response_text(response)
                            if text:
                                self.last_model_used = model_name
                                elapsed = time.time() - t0
                                logger.info(f"[{file_path.stem}] Success with '{model_name}' ({len(text)} chars in {elapsed:.1f}s).")
                                return text
                            logger.warning(f"[{file_path.stem}] Empty response text from {model_name}.")

                        except Exception as e:
                            err_str = str(e)
                            last_error = e

                            # 404 Model not supported on this endpoint (e.g. Vertex vs Studio): skip model immediately
                            if "404" in err_str or "NOT_FOUND" in err_str or "not found" in err_str.lower():
                                break

                            # Key disabled, permission denied, credits depleted, or upload rate limited: advance immediately to next client
                            if "403" in err_str or "PERMISSION_DENIED" in err_str or "SERVICE_DISABLED" in err_str or "depleted" in err_str.lower() or "billing" in err_str.lower() or (not is_vertex and not uploaded_file and ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str)):
                                logger.warning(f"Client {client_idx+1} hit upload/auth/quota error ({err_str[:80]}...). Advancing immediately to next client.")
                                advance_client = True
                                if uploaded_file and uploaded_file.name:
                                    try:
                                        client.files.delete(name=uploaded_file.name)
                                    except Exception:
                                        pass
                                uploaded_file = None
                                break

                            if "limit: 0" in err_str:
                                logger.warning(f"[{file_path.stem}] '{model_name}' has 0 quota. Skipping model.")
                                break
                            elif any(k in err_str.lower() for k in ("503", "unavailable", "timeout", "handshake", "ssl", "errno 8", "nodename", "servname", "getaddrinfo", "connection", "remote end closed", "unreachable")):
                                wait_s = min(60, attempt * 8)
                                logger.warning(f"[{file_path.stem}] Network/API glitch ({err_str[:60]}...). Retrying in {wait_s}s...")
                                time.sleep(wait_s)
                                if any(k in err_str.lower() for k in ("ssl", "handshake", "errno 8", "nodename", "connection")):
                                    if uploaded_file and uploaded_file.name:
                                        try:
                                            client.files.delete(name=uploaded_file.name)
                                        except Exception:
                                            pass
                                    uploaded_file = None
                            elif "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                                wait_s = min(60, attempt * 8)
                                logger.warning(f"[{file_path.stem}] '{model_name}' rate limited (429). Retrying in {wait_s}s...")
                                time.sleep(wait_s)
                            else:
                                time.sleep(5)

                    if advance_client:
                        break

            finally:
                if uploaded_file and uploaded_file.name:
                    try:
                        client.files.delete(name=uploaded_file.name)
                    except Exception as del_err:
                        logger.warning(f"Failed to delete remote file {uploaded_file.name}: {del_err}")

        if budget_blocked and budget_blocked.issuperset(models_to_try):
            raise BudgetExhausted(
                f"Daily Gemini budget used for every model ({self.daily_limit}/model/day); "
                "resumes after midnight Pacific."
            )
        raise RuntimeError(f"All clients and models failed for {file_path.name}: {last_error}")

    def audit_transcript(
        self,
        audio_path: Path,
        existing_transcript: str,
        max_model_retries: int = 1,
    ) -> dict:
        """Have Gemini assess an existing transcript against its source audio."""
        prompt = f"""Audit the existing podcast transcript against the attached source audio.
Do not rewrite the transcript.

Return one JSON object only:
{{
  "needs_reprocess": true or false,
  "confidence": 0.0 to 1.0,
  "score": 0 to 100,
  "issues": ["specific substantive fidelity, omission, timestamp, or prosody issues"],
  "reason": "brief evidence-based explanation",
  "recommendation": "reprocess" or "keep"
}}

Set needs_reprocess=true only for a material problem that a fresh transcription could fix:
- substantial words or passages missing, invented, or materially misheard;
- timestamps/speaker segmentation are materially wrong;
- prosody annotations are absent or unusable across substantial portions;
- repetition/hallucination or truncation makes the transcript unreliable.

Do not request reprocessing for minor punctuation, harmless wording variation, or subjective style preferences.
If uncertain, set needs_reprocess=false and explain why.

Existing transcript:
{existing_transcript}
"""
        raw = self._transcribe_single_file(
            audio_path,
            prompt,
            preferred_model=self.preferred_model,
            max_model_retries=max_model_retries,
        ).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                raise ValueError(f"Gemini audit did not return JSON: {raw[:200]}")
            data = json.loads(raw[start : end + 1])

        if not isinstance(data, dict):
            raise ValueError("Gemini audit response was not a JSON object.")
        data["needs_reprocess"] = bool(data.get("needs_reprocess", False))
        data["confidence"] = float(data.get("confidence", 0.0))
        data["score"] = float(data.get("score", 0.0))
        data["issues"] = data.get("issues", [])
        data["reason"] = str(data.get("reason", ""))
        data["recommendation"] = "reprocess" if data["needs_reprocess"] else "keep"
        data["model_used"] = self.last_model_used
        return data

    def _process_chunk_worker(
        self,
        idx: int,
        total_chunks: int,
        start_sec: float,
        seg_len: float,
        audio_path: Path,
        cache_dir: Path,
        ffmpeg_bin: str,
        model_name: str,
    ) -> tuple[int, str]:
        """Worker function to process and transcribe a single chunk with cleanup."""
        chunk_txt_file = cache_dir / f"chunk_{idx:03d}.txt"
        chunk_audio_file = cache_dir / f"chunk_{idx:03d}.mp3"

        if chunk_txt_file.exists() and chunk_txt_file.stat().st_size > 20:
            cached_text = chunk_txt_file.read_text(encoding="utf-8")
            logger.info(f"Chunk {idx + 1}/{total_chunks} loaded from cache ({len(cached_text)} chars).")
            return idx, cached_text

        logger.info(f"Extracting chunk {idx + 1}/{total_chunks} [{format_timestamp(start_sec)} -> {format_timestamp(start_sec + seg_len)}]...")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            str(start_sec),
            "-i",
            str(audio_path),
            "-t",
            str(seg_len),
            "-c",
            "copy",
            str(chunk_audio_file),
        ]
        subprocess.run(cmd, capture_output=True, check=True, timeout=60)

        try:
            prompt = PROSODY_CHUNK_PROMPT
            logger.info(f"Transcribing chunk {idx + 1}/{total_chunks} via {model_name}...")
            raw_chunk_text = self._transcribe_single_file(chunk_audio_file, prompt, preferred_model=model_name)
            chunk_txt_file.write_text(raw_chunk_text, encoding="utf-8")
            return idx, raw_chunk_text
        finally:
            if chunk_audio_file.exists():
                chunk_audio_file.unlink(missing_ok=True)

    def transcribe_audio_file(
        self,
        audio_path: Path,
        episode: Optional[Episode] = None,
        chunk_duration_sec: int = 480,  # 8 minutes per chunk
        max_workers: int = 2,  # 2 workers for peak connection & rate limit stability
        force: bool = False,
    ) -> str:
        """
        Transcribe full audio file using parallel chunks with disk caching and single-pass timestamp normalization.
        """
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            raise FileNotFoundError(f"Audio file not found or empty: {audio_path}")

        duration = get_audio_duration(audio_path)
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        logger.info(f"Audio file: '{audio_path.name}' ({file_size_mb:.2f} MB, {format_timestamp(duration)})")

        if duration > 0 and duration <= chunk_duration_sec:
            logger.info("Audio duration is <= 8 minutes, transcribing in single pass.")
            return self._transcribe_single_file(audio_path, PROSODY_TRANSCRIPTION_PROMPT)

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg not found for audio chunking.")

        if duration <= 0:
            duration = (audio_path.stat().st_size * 8) / 64000

        num_chunks = math.ceil(duration / chunk_duration_sec)
        logger.info(f"Processing audio in {num_chunks} chunks ({chunk_duration_sec//60}m each) with {max_workers} parallel workers.")

        cache_dir = audio_path.parent / f".chunk_cache_{audio_path.stem}_{chunk_duration_sec}s"
        if force:
            shutil.rmtree(cache_dir, ignore_errors=True)
            legacy_dir = audio_path.parent / f".chunk_cache_{audio_path.stem}"
            shutil.rmtree(legacy_dir, ignore_errors=True)

        cache_dir.mkdir(parents=True, exist_ok=True)

        # Clean any orphaned .mp3 audio slices in cache dir
        for stray_mp3 in cache_dir.glob("chunk_*.mp3"):
            stray_mp3.unlink(missing_ok=True)

        chunk_results: Dict[int, str] = {}

        # 1. Check existing cached chunk texts
        for idx in range(num_chunks):
            chunk_txt = cache_dir / f"chunk_{idx:03d}.txt"
            if chunk_txt.exists() and chunk_txt.stat().st_size > 20:
                chunk_results[idx] = chunk_txt.read_text(encoding="utf-8")

        # 2. Collect chunks needing processing
        needed_chunks = []
        for idx in range(num_chunks):
            if idx not in chunk_results:
                start_sec = idx * chunk_duration_sec
                seg_len = min(chunk_duration_sec, duration - start_sec)
                needed_chunks.append((idx, start_sec, seg_len, self.preferred_model))

        try:
            if needed_chunks:
                logger.info(f"{len(chunk_results)}/{num_chunks} chunks already cached, {len(needed_chunks)} chunks to process.")
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                    futures = {
                        executor.submit(
                            self._process_chunk_worker,
                            idx=idx,
                            total_chunks=num_chunks,
                            start_sec=start_sec,
                            seg_len=seg_len,
                            audio_path=audio_path,
                            cache_dir=cache_dir,
                            ffmpeg_bin=ffmpeg_bin,
                            model_name=model,
                        ): idx
                        for idx, start_sec, seg_len, model in needed_chunks
                    }

                    batch_timeout = max(
                        300,
                        math.ceil(len(needed_chunks) / max_workers) * 300,
                    )
                    try:
                        completed = concurrent.futures.as_completed(futures, timeout=batch_timeout)
                        for future in completed:
                            idx, text = future.result()
                            chunk_results[idx] = text
                    except concurrent.futures.TimeoutError as e:
                        for pending in futures:
                            pending.cancel()
                        logger.warning(f"Chunk transcription batch timed out after {batch_timeout}s.")
                        raise TimeoutError(
                            f"Chunk transcription batch exceeded {batch_timeout}s"
                        ) from e
            else:
                logger.info(f"All {num_chunks} chunks loaded from cache.")

            # 3. Assemble and normalize timestamps in a single pass
            full_transcripts = []
            for i in range(num_chunks):
                raw_text = chunk_results.get(i, "")
                start_sec = i * chunk_duration_sec
                adjusted_text = adjust_chunk_timestamps(raw_text, start_sec)
                full_transcripts.append(adjusted_text)

            full_transcript = "\n\n".join(full_transcripts)

            # Cleanup cache on complete success
            shutil.rmtree(cache_dir, ignore_errors=True)
            return full_transcript

        finally:
            # Always clean orphaned intermediate chunk audio slices
            if cache_dir.exists():
                for stray in cache_dir.glob("chunk_*.mp3"):
                    stray.unlink(missing_ok=True)

    def create_formatted_markdown(
        self,
        raw_transcript: str,
        episode: Episode,
        audio_path: Path,
        output_dir: Path,
    ) -> Path:
        """Format transcript with frontmatter and metadata header, then save to Markdown."""
        return write_transcript_markdown(
            raw_transcript, episode, audio_path, output_dir,
            extra_frontmatter={"transcription": f"gemini ({self.last_model_used or self.preferred_model})"},
        )


def write_transcript_markdown(
    raw_transcript: str,
    episode: Episode,
    audio_path: Path,
    output_dir: Path,
    extra_frontmatter: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a transcript with YAML frontmatter and metadata header; shared by all transcribers."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / episode.md_filename
    extra = "".join(
        f'{k}: "{str(v).replace(chr(34), chr(39))}"\n' for k, v in (extra_frontmatter or {}).items()
    )

    header = f"""---
title: "{episode.title.replace('"', "'")}"
date: "{episode.date_iso}"
author: "{episode.author.replace('"', "'")}"
duration: "{episode.duration}"
media_url: "{episode.media_url}"
audio_file: "{audio_path.name}"
guid: "{episode.guid}"
{extra}---

# {episode.title}

- **Date:** {episode.pub_date} ({episode.date_iso})
- **Author/Speaker:** {episode.author}
- **Duration:** {episode.duration}
- **Source Enclosure:** [{episode.media_url}]({episode.media_url})

## Summary
{episode.summary or episode.description or 'No summary provided.'}

---

## Verbatim Prosody Transcript

{raw_transcript.strip()}
"""
    out_path.write_text(header, encoding="utf-8")
    logger.info(f"Saved processed Markdown to: {out_path}")
    return out_path
