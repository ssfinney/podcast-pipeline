# 🎙️ Podflow: Podcast Audio & Prosody Pipeline

[![CI Pipeline](https://github.com/ssfinney/podcast-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/ssfinney/podcast-pipeline/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Google GenAI](https://img.shields.io/badge/Gemini-3.1%20%2F%203.5-orange.svg)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An autonomous, end-to-end podcast processing and transcription engine designed to ingest audio/video RSS feeds, stream and extract bandwidth-optimized MP3s, generate verbatim speech-to-text with rich vocal prosody using Google Gemini, detect service boundaries to extract preaching-only audio cuts, synchronize formatted Markdown artifacts directly to Google Drive for **NotebookLM**, and provide real-time web telemetry.

---

## 🌟 Key Features

- **Direct HTTP Stream Ingestion:** Streams remote enclosures (including 350MB+ MP4 videos) directly via `ffmpeg`, transcoding on-the-fly to speech-optimized 24kHz mono 64kbps MP3s without storing massive video containers locally.
- **Multimodal Prosody Transcription:** Captures **vocal stress** (bolding), **pitch/tone inflection tags** (`[rising pitch]`, `[soft tone]`, `[whispering]`, `[laughing]`), and measured **cadence pauses** (`[pause: 1.5s]`) with speaker timecodes.
- **Intelligent Preaching Trimmer:** Uses LLM reasoning to identify church service order (silence $\to$ worship $\to$ announcements $\to$ giving $\to$ **preaching** $\to$ dismissal) and slices clean sermon cuts using `ffmpeg`.
- **Parallel Chunking & Crash Recovery:** Slices audio into 5-minute segments, transcribes concurrently via `ThreadPoolExecutor`, and maintains persistent disk caches (`.chunk_cache_<stem>/`) so interrupted jobs resume without repeating completed chunks.
- **Google Drive & NotebookLM Integration:** Automatically syncs Markdown transcripts to `Transcripts/` and sermon audio to `TrimmedAudio/` in Google Drive, maintaining a master `INDEX.md` and `index.csv`.
- **Real-Time Web Dashboard:** Built-in web UI on `http://localhost:8420` tracking active processing stages, chunk progress, KPI metrics, and transcript modal viewing.
- **Automated CI / QA Guardrails:** Multi-tier validation engine (`validator.py`) enforcing audio integrity, boundary sanity, prosody density, and hallucination loop prevention.

---

## 🏗️ Architecture & Data Flow

```
[RSS Feed XML]
       │
       ▼
[downloader.py] ──────────► Streams S3 video enclosure directly via ffmpeg
       │                    (Converts on-the-fly to 24kHz mono 64kbps MP3)
       ▼
 [RawAudio/*.mp3]
       │
       ▼
[transcriber.py] ─────────► Slices into 5-minute chunks with zero-reencode copy
       │                    Parallel Gemini API transcription (ThreadPoolExecutor)
       ▼                    Timestamp normalization & prosody capture
[ProcessedMD/*.md]
       │
       ▼
 [trimmer.py] ────────────► Analyzes transcript with Gemini to detect sermon boundaries
       │                    Extracts preaching-only cut using ffmpeg
       ▼
[TrimmedAudio/*.mp3]
       │
       ▼
[drive_sync.py] ──────────► Syncs Transcripts/ and TrimmedAudio/ to Google Drive
       │                    (via local CloudStorage mount or Drive API v3)
       ▼
 [pipeline.py] ───────────► Updates manifest.json ledger, regenerates INDEX.md / index.csv
       │
       ▼
[dashboard_server.py] ────► Serves real-time web UI and REST API on http://localhost:8420
```

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.12+
- [`uv`](https://github.com/astral-sh/uv) (fast Python package manager)
- `ffmpeg` (automatically provided via bundled `static-ffmpeg` if not in PATH)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/ssfinney/podcast-pipeline.git
cd podcast-pipeline

# Sync dependencies with uv
uv sync
```

### 3. Configuration
Copy the template and set your Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
GOOGLE_DRIVE_FOLDER_ID=your_drive_folder_id
```

### 4. Zero-marginal-cost mode (default)

The pipeline is built to run inside flat-rate subscriptions and free tiers, never
pay-per-call:

| Stage | Runs on | Cost |
|---|---|---|
| Speech-to-text + prosody | Local `faster-whisper` on CPU, prosody **measured** from pitch/loudness/timing | $0 |
| Sermon boundary detection (1 text call/episode) | `claude -p` (Claude Pro) → `codex exec` (ChatGPT Plus) → Gemini free tier | subscription limits |
| `--transcriber gemini`, `prosody_audit.py` | Google AI Studio free tier, capped by a local daily budget | $0 if billing is off |

```bash
uv sync --extra local                       # faster-whisper + parselmouth (needs macOS 13+ on Intel)
uv run python pipeline.py --limit 1         # local transcription is the default
uv run python local_transcriber.py RawAudio/<file>.mp3 --out /tmp/test.md   # try one file
```

Guarantees and knobs:

- **Keep billing disabled** on the AI Studio project. That is the hard $0 guarantee;
  without billing, the API can only refuse, never charge.
- `GEMINI_DAILY_REQUEST_BUDGET` (default 15) caps Gemini requests **per model per day**
  (resets midnight Pacific, tracked in `.quota_usage.json`). When spent, the run stops
  instead of marking episodes failed.
- `TEXT_LLM_BACKENDS` (default `claude,codex,gemini`) sets the order for text calls.
  `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` are stripped from the CLI subprocesses so
  they use your subscription login, not metered API billing. Sign in once with
  `claude` and `codex login`.
- If the sermon can't be located (no text backend available, or an unusable answer), the
  episode is marked `DEFERRED`: nothing is published, and the next run retries using the
  saved speech-to-text.
- `WHISPER_MODEL` (default `large-v3-turbo`; `small.en` is ~2x faster, less accurate),
  `WHISPER_THREADS`, `WHISPER_BEAM_SIZE`, `WHISPER_HOTWORDS`.
- ASR progress is checkpointed to `RawAudio/.asr_<stem>.<model>.jsonl`, so a
  multi-hour run on an old CPU resumes where it stopped.

#### Sermon-only transcripts

Speech-to-text covers the whole service (that is how the sermon is found), but prosody is
measured on the sermon only, and the published transcript contains only the sermon. Its
timestamps restart at 00:00:00 to match the `- Preaching.mp3` cut; `service_start` and
`service_end` in the frontmatter give its position in the full service, and `preacher` names
who preached (the feed's `author` can differ, e.g. for guests and interviews).

Convert transcripts made before this change, using the boundaries in `manifest.json`:

```bash
uv run python sermon_text.py                       # dry run: what is ready, what needs review
uv run python sermon_text.py --apply               # crop the ready ones and update the Drive folder
uv run python sermon_text.py --apply --file "X.md" # crop one held back for an unusual start or length
uv run python sermon_text.py --apply --notebooklm  # also replace changed NotebookLM sources
```

Originals are kept in `ProcessedMD_full/`. Older Gemini transcripts sometimes have scrambled
timestamps; those are listed for review and left unchanged rather than cropped wrongly.

#### Backlog on a free cloud GPU

An old CPU handles the weekly episode fine but would take weeks on the ~500-episode
backlog. `gpu_backfill.py` runs only the speech-to-text step on a free Kaggle or Colab
GPU and produces the same checkpoint files; at home the pipeline finds them complete
and skips ASR (about 20 s of prosody/measurement per episode instead of ~an hour).

1. Open `notebooks/gpu_backfill.ipynb` in Kaggle (GPU + Internet on, *Save & Run All*)
   or Colab (T4 runtime). It skips episodes already SUCCESS in `manifest.json`.
2. Download `asr.zip`, then at home:
   ```bash
   uv run python gpu_backfill.py import ~/Downloads/asr.zip
   uv run python pipeline.py
   ```
3. Keep `WHISPER_MODEL` the same in both places (default `large-v3-turbo`); checkpoints
   are keyed by model name.

Measured prosody tags: `[pause: 1.2s]` (word gaps), `**word**` (louder/higher than the
speaker's local baseline), `[rising pitch]` / `[pitch drop]` (phrase-final pitch movement
of 3+ / 5+ semitones), `[non-speech: 3m10s]` (music, video, silence). Speaker headings
are `### Speaker [HH:MM:SS]`; there is no diarization.

---

## 🛠️ Usage

### Run End-to-End Pipeline
```bash
# Single-episode dry run
uv run python pipeline.py --dry-run

# Batch process next N episodes
uv run python pipeline.py --limit 10

# Continuous backfill across full archive
uv run python pipeline.py

# Specify a custom RSS feed URL
uv run python pipeline.py --feed "https://example.com/podcast.xml"
```

### Preaching Trimmer
```bash
# Trim preaching from all transcribed episodes
uv run python trimmer.py --all

# Trim specific audio file
uv run python trimmer.py --audio "RawAudio/2026-08-30 - Sermon.mp3"
```

### QA Guardrails & Validation
```bash
# Run full QA audit across all processed files
uv run python validator.py

# Run pytest unit test suite
uv run pytest -v
```

### Launch Telemetry Dashboard
```bash
uv run python dashboard_server.py
```
Open **[http://localhost:8420](http://localhost:8420)** in your browser for real-time stage tracking and transcript inspection.

---

## 📚 NotebookLM Ingestion Guide

1. Navigate to [NotebookLM](https://notebooklm.google.com/).
2. Create a new notebook (e.g. *Christ Chapel Sermons*).
3. Select **Add Source** $\to$ **Google Drive**.
4. Select the synced **`Christ Chapel Podcasts/Transcripts`** folder.
5. NotebookLM will index the transcripts with vocal prosody tags for theological Q&A, study guides, and multi-source synthesis.

### Lossless source consolidation

To reduce NotebookLM source usage without summarizing or changing the individual
Drive transcripts:

```bash
uv run python notebooklm_sync.py --consolidate         # Preview only
uv run python notebooklm_sync.py --consolidate --apply # Upload bundles and replace covered sources
```

Run consolidation with backfill/audit writers stopped. Bundles retain the full
episode text with episode/date delimiters. `ProcessedMD/` and Drive's
`Transcripts/` remain separate, untouched originals.
`NotebookLMBundles/` holds bundles and a notebook-scoped recovery journal;
`NotebookLMBackups/` holds originals and indexed remote text before removal.
Keep both directories for recovery. At the 300-source cap, one backed-up source
slot is released first; further originals are removed only after the
replacement bundle reports ready. Failed uploads/readiness checks retain the
remaining originals. Rerunning the command resumes using content-versioned
bundle titles. Reprocessed episodes update their existing bundle rather than
recreating individual sources.

---

## 📄 License

MIT License. See [LICENSE](LICENSE) for details.
