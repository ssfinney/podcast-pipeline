"""NotebookLM transcript bundling, consolidation, and sync management.

Implements safe, lossless consolidation of ProcessedMD transcripts into deterministic,
dated bundles staying safely below NotebookLM limits (e.g. 100k words / 10MB per bundle),
while retaining exact original Markdown content with episode headings and preserving
all individual local and Google Drive files.

Provides atomic journaling, dry-run safety by default, backup verification,
capacity-aware slot release (at 300 source limit), and bundle-aware single sync.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger("notebooklm_sync")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DEFAULT_NOTEBOOK_ID = os.getenv("NOTEBOOKLM_NOTEBOOK_ID", "6d56cc10-c5a0-4795-85f1-da3830d98b85")
DEFAULT_PROCESSED_DIR = Path(__file__).parent / "ProcessedMD"
DEFAULT_BUNDLES_DIR = Path(__file__).parent / "NotebookLMBundles"
DEFAULT_BACKUP_DIR = Path(__file__).parent / "NotebookLMBackups"
DEFAULT_JOURNAL_FILE = DEFAULT_BUNDLES_DIR / "consolidation_journal.json"
STORAGE_FILE = Path.home() / ".notebooklm" / "profiles" / "default" / "storage_state.json"

# Limits: NotebookLM source limit is 500k words/200MB, keep bundles safely below 100k words / 10MB
MAX_BUNDLE_WORDS = 100_000
MAX_BUNDLE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_EPISODES_PER_BUNDLE = 25
NOTEBOOKLM_CAPACITY_LIMIT = 300

BUNDLE_FILENAME_PATTERN = re.compile(
    r"^Bundle\s+(\d{4}-\d{2}-\d{2})\s+to\s+(\d{4}-\d{2}-\d{2})(?:\s+Part\s+(\d+))?\.md$",
    re.IGNORECASE,
)
DATE_PREFIX_PATTERN = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def is_notebooklm_authenticated() -> bool:
    """Check if notebooklm-py has saved authentication credentials."""
    return STORAGE_FILE.exists() and STORAGE_FILE.stat().st_size > 100


def normalize_title(title: str) -> str:
    """Normalize source title for robust duplicate/comparison matching."""
    t = title.strip()
    if t.endswith(".md"):
        t = t[:-3].strip()
    # Normalize hyphens and multiple spaces
    t = re.sub(r"[\s\-_]+", " ", t).lower()
    return t


def compute_sha256(content_or_path: str | bytes | Path) -> str:
    """Compute sha256 hex digest for string, bytes, or file path."""
    hasher = hashlib.sha256()
    if isinstance(content_or_path, Path):
        hasher.update(content_or_path.read_bytes())
    elif isinstance(content_or_path, str):
        hasher.update(content_or_path.encode("utf-8"))
    elif isinstance(content_or_path, bytes):
        hasher.update(content_or_path)
    return hasher.hexdigest()


def count_words(text: str) -> int:
    """Accurately count whitespace-separated words in Markdown text."""
    return len(text.split())


def extract_date_from_transcript(path: Path) -> str:
    """
    Extract ISO date (YYYY-MM-DD) from filename prefix or frontmatter.
    Falls back to file modification date or 9999-99-99.
    """
    m = DATE_PREFIX_PATTERN.match(path.stem)
    if m:
        return m.group(1)

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        if content.startswith("---"):
            fm_match = re.search(r'^date:\s*["\']?(\d{4}-\d{2}-\d{2})', content, re.MULTILINE)
            if fm_match:
                return fm_match.group(1)
    except Exception:
        pass

    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        return mtime.strftime("%Y-%m-%d")
    except Exception:
        return "9999-99-99"


@dataclass
class TranscriptItem:
    path: Path
    title: str
    stem: str
    norm_title: str
    date_str: str
    content: str
    word_count: int
    byte_size: int
    sha256: str


@dataclass
class BundlePlanItem:
    bundle_name: str
    filename: str
    start_date: str
    end_date: str
    part: int
    episodes: List[TranscriptItem] = field(default_factory=list)
    total_words: int = 0
    total_bytes: int = 0
    sha256: str = ""
    content: str = ""

    def render_content(self) -> str:
        """
        Renders consolidated bundle markdown losslessly preserving each transcript's
        complete original content under clear episode delimiters.
        """
        lines = [
            f"# Sermons Bundle: {self.start_date} to {self.end_date}"
            + (f" (Part {self.part})" if self.part > 1 else ""),
            "",
            f"- **Episode Count:** {len(self.episodes)}",
            f"- **Date Range:** {self.start_date} to {self.end_date}",
            "- **Consolidation Note:** Exact full-text transcripts compiled for NotebookLM source consolidation.",
            "",
            "---",
            "",
        ]
        for ep in self.episodes:
            lines.append(f"<!-- BEGIN EPISODE: {ep.stem} -->")
            lines.append(f"# Episode: {ep.stem}")
            lines.append("")
            lines.append(ep.content)
            lines.append("")
            lines.append(f"<!-- END EPISODE: {ep.stem} -->")
            lines.append("")
            lines.append("---")
            lines.append("")

        self.content = "\n".join(lines)
        self.total_words = count_words(self.content)
        self.total_bytes = len(self.content.encode("utf-8"))
        self.sha256 = compute_sha256(self.content)
        return self.content


def build_bundle_plans(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    max_words: int = MAX_BUNDLE_WORDS,
    max_bytes: int = MAX_BUNDLE_BYTES,
    max_episodes: int = MAX_EPISODES_PER_BUNDLE,
    exclude_stems: Optional[Set[str]] = None,
) -> List[BundlePlanItem]:
    """
    Scans ProcessedMD and creates deterministic, chronological bundle plans.
    """
    md_files = sorted(processed_dir.glob("*.md"))
    items: List[TranscriptItem] = []

    for f in md_files:
        if exclude_stems and f.stem in exclude_stems:
            continue
        try:
            content = f.read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read {f}: {e}")
            continue
        stem = f.stem
        date_str = extract_date_from_transcript(f)
        items.append(
            TranscriptItem(
                path=f,
                title=stem,
                stem=stem,
                norm_title=normalize_title(stem),
                date_str=date_str,
                content=content,
                word_count=count_words(content),
                byte_size=len(content.encode("utf-8")),
                sha256=compute_sha256(content),
            )
        )

    # Sort strictly by date, then by stem
    items.sort(key=lambda x: (x.date_str, x.stem))

    plans: List[BundlePlanItem] = []
    if not items:
        return plans

    current_episodes: List[TranscriptItem] = []

    def finalize_bundle(eps: List[TranscriptItem], part_num: int = 1) -> BundlePlanItem:
        s_date = eps[0].date_str
        e_date = eps[-1].date_str
        part_suffix = f" Part {part_num}" if part_num > 1 else ""
        bundle_name = f"Bundle {s_date} to {e_date}{part_suffix}"
        fname = f"{bundle_name}.md"
        bundle_plan = BundlePlanItem(
            bundle_name=bundle_name,
            filename=fname,
            start_date=s_date,
            end_date=e_date,
            part=part_num,
            episodes=list(eps),
        )
        bundle_plan.render_content()
        return bundle_plan

    part_counter: Dict[Tuple[str, str], int] = {}

    for item in items:
        # Test rendered bundle size if item were added
        test_plan = BundlePlanItem(
            bundle_name="test",
            filename="test.md",
            start_date="0000-00-00",
            end_date="0000-00-00",
            part=1,
            episodes=current_episodes + [item],
        )
        test_plan.render_content()

        # If current bundle nonempty and adding item exceeds limit, finalize current bundle
        if current_episodes and (
            test_plan.total_words > max_words
            or test_plan.total_bytes > max_bytes
            or len(current_episodes) >= max_episodes
        ):
            date_pair = (current_episodes[0].date_str, current_episodes[-1].date_str)
            p = part_counter.get(date_pair, 0) + 1
            part_counter[date_pair] = p
            plans.append(finalize_bundle(current_episodes, part_num=p))
            current_episodes = []

        current_episodes.append(item)

    if current_episodes:
        date_pair = (current_episodes[0].date_str, current_episodes[-1].date_str)
        p = part_counter.get(date_pair, 0) + 1
        part_counter[date_pair] = p
        plans.append(finalize_bundle(current_episodes, part_num=p))

    for plan in plans:
        if plan.total_words >= 500_000 or plan.total_bytes >= 200 * 1024 * 1024:
            raise ValueError(f"Bundle exceeds NotebookLM source limits: {plan.bundle_name}")
    return plans


class ConsolidationJournal:
    """Manages atomic persistence of the consolidation state, strictly scoped per notebook."""

    def __init__(self, journal_path: Path = DEFAULT_JOURNAL_FILE, notebook_id: str = DEFAULT_NOTEBOOK_ID):
        self.journal_path = journal_path
        self.notebook_id = notebook_id
        self.data: dict = {
            "version": 1,
            "notebook_id": self.notebook_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "bundles": {},  # bundle_filename -> { sha256, source_id, status, episodes: [stems] }
            "replaced_sources": {},  # norm_title or stem -> { source_id, bundle, title, deleted_at }
            "backups": {},  # stem/norm_title -> local_backup_path
            "digests": {},  # stem -> sha256 of single transcript content
        }
        self.load()

    def load(self):
        if self.journal_path.exists():
            try:
                loaded = json.loads(self.journal_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict) or "bundles" not in loaded:
                    raise ValueError("Malformed journal data structure")
                saved_nid = loaded.get("notebook_id")
                if saved_nid != self.notebook_id:
                    raise ValueError("Journal belongs to a different notebook")
                self.data = loaded
                self.data["notebook_id"] = self.notebook_id
            except Exception as e:
                logger.error(f"Failed to load journal {self.journal_path}: {e}")
                raise RuntimeError(
                    f"Consolidation journal {self.journal_path} is corrupt or unreadable. Failing closed: {e}"
                ) from e

    def save(self):
        self.data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.data["notebook_id"] = self.notebook_id
        self.journal_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.journal_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.journal_path)

    def record_bundle(
        self,
        bundle_name: str,
        sha256: str,
        source_id: Optional[str],
        status: str,
        episodes: List[str],
    ):
        self.data["bundles"][bundle_name] = {
            "sha256": sha256,
            "source_id": source_id,
            "status": status,
            "episodes": episodes,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.save()

    def record_digest(self, stem: str, sha256: str):
        self.data.setdefault("digests", {})[stem] = sha256
        self.save()

    def get_digest(self, stem: str) -> Optional[str]:
        return self.data.get("digests", {}).get(stem)

    def get_bundle_info(self, bundle_name: str) -> Optional[dict]:
        return self.data.get("bundles", {}).get(bundle_name)
    def record_replaced_source(
        self, stem: str, source_id: str, title: str, bundle_name: str, deleted: bool = True
    ):
        self.data["replaced_sources"][stem] = {
            "source_id": source_id,
            "title": title,
            "bundle": bundle_name,
            "deleted": deleted,
            "deleted_at": datetime.now(timezone.utc).isoformat() if deleted else None,
        }
        self.save()

    def record_backup(self, stem: str, backup_path: str):
        self.data["backups"][stem] = backup_path
        self.save()

    def get_bundle_for_episode(self, stem: str) -> Optional[str]:
        """Return the bundle name containing this episode stem if registered."""
        for b_name, b_info in self.data.get("bundles", {}).items():
            if stem in b_info.get("episodes", []):
                return b_name
        return None

    def is_episode_covered_by_synced_bundle(self, stem: str) -> bool:
        """Check if an episode stem is contained in any actively uploaded/verified bundle."""
        for b_name, b_info in self.data.get("bundles", {}).items():
            if b_info.get("status") in ("uploaded", "verified"):
                if stem in b_info.get("episodes", []):
                    return True
        return False
class NotebookLMSync:
    """Manages automated source ingestion into Google NotebookLM with bundle consolidation support."""

    def __init__(
        self,
        notebook_id: Optional[str] = None,
        bundles_dir: Path = DEFAULT_BUNDLES_DIR,
        backup_dir: Path = DEFAULT_BACKUP_DIR,
        journal_path: Optional[Path] = None,
    ):
        self.notebook_id = notebook_id or DEFAULT_NOTEBOOK_ID
        self.bundles_dir = bundles_dir
        self.backup_dir = backup_dir
        j_path = journal_path or (self.bundles_dir / f"consolidation_journal_{self.notebook_id[:8]}.json")
        self.journal = ConsolidationJournal(journal_path=j_path, notebook_id=self.notebook_id)
        self._existing_sources_cache: Optional[Dict[str, dict]] = None  # norm_title -> source dict
        self._cache_timestamp: float = 0.0

    @property
    def is_available(self) -> bool:
        return is_notebooklm_authenticated()

    def _run_cli(self, args: List[str], timeout: int = 60) -> Tuple[int, str, str]:
        """Execute notebooklm CLI command with safe capture."""
        cmd = ["notebooklm"] + args
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return res.returncode, res.stdout, res.stderr
        except Exception as e:
            return 1, "", str(e)
    def list_sources(self, force_refresh: bool = False, raise_on_error: bool = False) -> List[dict]:
        """Fetch all remote sources from NotebookLM with caching. Raises if raise_on_error is True."""
        now = time.time()
        if (
            not force_refresh
            and self._existing_sources_cache is not None
            and (now - self._cache_timestamp < 60.0)
        ):
            return list(self._existing_sources_cache.values())

        if not self.is_available:
            if raise_on_error:
                raise RuntimeError("NotebookLM is not authenticated.")
            return []

        code, stdout, stderr = self._run_cli(
            ["source", "list", "-n", self.notebook_id, "--json"], timeout=30
        )
        if code != 0:
            err_msg = f"Could not list NotebookLM sources: {stderr}"
            logger.error(err_msg)
            if raise_on_error:
                raise RuntimeError(err_msg)
            return list(self._existing_sources_cache.values()) if self._existing_sources_cache else []

        try:
            data = json.loads(stdout)
            sources = data.get("sources", [])
            cache_map = {}
            for s in sources:
                norm = normalize_title(s.get("title", ""))
                if norm:
                    cache_map[norm] = s
            self._existing_sources_cache = cache_map
            self._cache_timestamp = now
            return sources
        except Exception as e:
            err_msg = f"Error parsing NotebookLM sources JSON: {e}"
            logger.error(err_msg)
            if raise_on_error:
                raise RuntimeError(err_msg) from e
            return list(self._existing_sources_cache.values()) if self._existing_sources_cache else []

    def wait_source_ready(self, source_id: str, timeout: int = 120) -> bool:
        """Poll until a source finishes processing in NotebookLM."""
        if not self.is_available or not source_id:
            return False
        code, stdout, stderr = self._run_cli(
            ["source", "wait", source_id, "-n", self.notebook_id, "--timeout", str(timeout)],
            timeout=timeout + 15,
        )
        if code == 0:
            return True
        logger.warning(f"Source {source_id} did not become ready (exit {code}): {stderr}")
        return False
    def get_existing_source_titles(self, force_refresh: bool = False) -> Set[str]:
        """Fetch normalized titles of existing sources in the notebook."""
        sources = self.list_sources(force_refresh=force_refresh)
        return {normalize_title(s.get("title", "")) for s in sources if s.get("title")}

    def add_source(self, file_path: Path, title: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        """Add a source file to NotebookLM, returning success flag and source ID if available."""
        if not file_path.exists() or not self.is_available:
            return False, None

        source_title = title or file_path.stem
        code, stdout, stderr = self._run_cli(
            ["source", "add", str(file_path), "-n", self.notebook_id, "--title", source_title, "--json"],
            timeout=120,
        )
        if code != 0:
            logger.warning(f"Failed to add source '{source_title}': {stderr}")
            return False, None

        source_id = None
        try:
            data = json.loads(stdout)
            source_id = data.get("id") or data.get("source", {}).get("id")
        except Exception:
            pass

        # Invalidate cache
        self._existing_sources_cache = None
        return True, source_id

    def delete_source(self, source_id: str) -> bool:
        """Delete a source by its ID from NotebookLM."""
        if not self.is_available:
            return False

        code, stdout, stderr = self._run_cli(
            ["source", "delete", source_id, "-y", "-n", self.notebook_id], timeout=30
        )
        if code == 0:
            self._existing_sources_cache = None
            return True
        logger.warning(f"Failed to delete source {source_id}: {stderr}")
        return False

    def sync_transcript(self, md_path: Path) -> bool:
        """
        Upload a Markdown transcript as a source into the NotebookLM notebook.
        Checks digest: if file content changed, delegates to replace_transcript.
        If unchanged and already bundled/uploaded, skips duplicate upload safely.
        """
        if not md_path.exists():
            logger.warning(f"Transcript file not found: {md_path}")
            return False

        current_hash = compute_sha256(md_path)
        stored_hash = self.journal.get_digest(md_path.stem)
        if stored_hash and stored_hash != current_hash:
            logger.info(f"Transcript '{md_path.stem}' content modified (digest changed). Updating source...")
            return self.replace_transcript(md_path)

        # Check if already covered by an active consolidated bundle
        if self.journal.is_episode_covered_by_synced_bundle(md_path.stem):
            logger.info(
                f"Source '{md_path.stem}' is already consolidated in an uploaded NotebookLM bundle. Skipping individual upload."
            )
            self.journal.record_digest(md_path.stem, current_hash)
            return True

        if not self.is_available:
            logger.info("NotebookLM is not authenticated. Run 'uv run notebooklm login' once.")
            return False

        norm_name = normalize_title(md_path.stem)
        existing_titles = self.get_existing_source_titles()
        if norm_name in existing_titles:
            logger.info(f"Source '{md_path.stem}' already exists in NotebookLM. Skipping duplicate upload.")
            self.journal.record_digest(md_path.stem, current_hash)
            return True

        logger.info(f"Syncing '{md_path.name}' to NotebookLM (notebook: {self.notebook_id})...")
        ok, sid = self.add_source(md_path, title=md_path.stem)
        if ok and sid:
            if self.wait_source_ready(sid):
                self.journal.record_digest(md_path.stem, current_hash)
            return True
        return ok

    def _render_bundle_from_episodes(
        self, bundle_name: str, episodes_stems: List[str], processed_dir: Path
    ) -> Optional[Tuple[str, str, Path]]:
        """Render bundle markdown explicitly from the journal's stored episode stems list."""
        m = BUNDLE_FILENAME_PATTERN.match(f"{bundle_name}.md")
        s_date = m.group(1) if m else "Unknown"
        e_date = m.group(2) if m else "Unknown"
        part_num = int(m.group(3)) if (m and m.group(3)) else 1

        ep_items: List[TranscriptItem] = []
        for stem in episodes_stems:
            cand = processed_dir / f"{stem}.md"
            if not cand.exists():
                matches = list(processed_dir.glob(f"*{stem}*.md"))
                if matches:
                    cand = matches[0]
            if not cand.exists():
                logger.error(f"Cannot find transcript for stem '{stem}' in {processed_dir}")
                return None
            content = cand.read_text(encoding="utf-8")
            ep_items.append(
                TranscriptItem(
                    path=cand,
                    title=stem,
                    stem=stem,
                    norm_title=normalize_title(stem),
                    date_str=extract_date_from_transcript(cand),
                    content=content,
                    word_count=count_words(content),
                    byte_size=len(content.encode("utf-8")),
                    sha256=compute_sha256(content),
                )
            )

        plan = BundlePlanItem(
            bundle_name=bundle_name,
            filename=f"{bundle_name}.md",
            start_date=s_date,
            end_date=e_date,
            part=part_num,
            episodes=ep_items,
        )
        plan.render_content()
        b_path = self.bundles_dir / plan.filename
        b_path.write_text(plan.content, encoding="utf-8")
        return plan.content, plan.sha256, b_path

    def replace_transcript(self, md_path: Path) -> bool:
        """
        Replace or update matching NotebookLM source before uploading a revised transcript.
        If the transcript is part of a consolidated bundle, reconstructs that exact bundle
        from journal-stored episode stems, uploads and verifies the new version first,
        and only then removes the old bundle version.
        """
        if not md_path.exists() or not self.is_available:
            return False

        stem = md_path.stem
        norm_name = normalize_title(stem)
        current_hash = compute_sha256(md_path)
        bundle_name = self.journal.get_bundle_for_episode(stem)

        if bundle_name:
            logger.info(
                f"Episode '{stem}' belongs to journaled bundle '{bundle_name}'. Updating bundle..."
            )
            b_info = self.journal.get_bundle_info(bundle_name)
            episodes = b_info.get("episodes", []) if b_info else [stem]
            rendered = self._render_bundle_from_episodes(bundle_name, episodes, md_path.parent)
            if not rendered:
                logger.error(f"Failed to render updated bundle '{bundle_name}'.")
                return False
            content, new_sha, b_path = rendered

            # Upload new bundle version first
            ok, new_b_id = self.add_source(b_path, title=f"{bundle_name} [{new_sha}]")
            if not ok or not new_b_id:
                logger.error(f"Failed to upload replacement bundle '{bundle_name}'.")
                return False

            # Confirm readiness before removing old bundle
            if not self.wait_source_ready(new_b_id, timeout=120):
                logger.error(f"New bundle '{bundle_name}' ({new_b_id}) failed readiness check. Aborting replacement.")
                return False

            # Delete old remote bundle(s) now that new one is verified ready
            old_source_id = b_info.get("source_id") if b_info else None
            if old_source_id and old_source_id != new_b_id:
                self.delete_source(old_source_id)
            else:
                sources = self.list_sources(force_refresh=True)
                for s in sources:
                    sid = s.get("id")
                    if sid and sid != new_b_id and normalize_title(s.get("title", "")) == normalize_title(bundle_name):
                        self.delete_source(sid)

            self.journal.record_bundle(
                bundle_name=bundle_name,
                sha256=new_sha,
                source_id=new_b_id,
                status="verified",
                episodes=episodes,
            )
            self.journal.record_digest(stem, current_hash)
            return True

        # Otherwise, replace standard single source: upload & verify before deleting old, or delete matching
        sources = self.list_sources(force_refresh=True)
        matching_ids = [
            s.get("id")
            for s in sources
            if s.get("id") and normalize_title(s.get("title", "")) == norm_name
        ]
        for source_id in matching_ids:
            if not self.delete_source(source_id):
                return False

        ok, sid = self.add_source(md_path, title=md_path.stem)
        if ok and sid:
            if self.wait_source_ready(sid):
                self.journal.record_digest(stem, current_hash)
                return True
            return False
        return False

    def clean_duplicates(self) -> int:
        """Find and remove duplicate sources in the target notebook."""
        if not self.is_available:
            logger.warning("NotebookLM not authenticated.")
            return 0

        sources = self.list_sources(force_refresh=True)
        seen: Dict[str, dict] = {}
        duplicates: List[dict] = []

        for source in sources:
            normalized_title = normalize_title(source.get("title", ""))
            if not normalized_title:
                continue
            if normalized_title in seen:
                duplicates.append(source)
            else:
                seen[normalized_title] = source

        deleted_count = 0
        for dup in duplicates:
            sid = dup.get("id")
            title = dup.get("title")
            logger.info(f"Deleting duplicate source in NotebookLM: {sid} ({title})...")
            if sid and self.delete_source(sid):
                deleted_count += 1

        logger.info(f"Cleaned {deleted_count} duplicate sources from NotebookLM.")
        return deleted_count
    def get_remote_source_fulltext(self, source_id: str) -> Optional[str]:
        """Fetch full indexed text content of remote source via 'notebooklm source fulltext --json'."""
        if not self.is_available or not source_id:
            return None
        code, stdout, stderr = self._run_cli(
            ["source", "fulltext", source_id, "-n", self.notebook_id, "--json"],
            timeout=45,
        )
        if code == 0 and stdout:
            try:
                data = json.loads(stdout)
                # Extract fulltext string from json response payload
                if isinstance(data, dict):
                    text = data.get("content") or data.get("fulltext") or data.get("text")
                    return text if isinstance(text, str) and text.strip() else None
            except (ValueError, TypeError):
                return None
        return None

    def backup_source_locally(
        self, source_info: dict, local_processed_dir: Path, fail_closed: bool = True
    ) -> Path:
        """
        Verify local original exists or capture remote fulltext before any deletion.
        Fails closed: raises RuntimeError if neither local original nor remote fulltext can be secured.
        """
        title = source_info.get("title", "")
        sid = source_info.get("id", "")
        norm = normalize_title(title)
        self.backup_dir.mkdir(parents=True, exist_ok=True)

        # 1. Back up matching local ProcessedMD file
        matching_local = list(local_processed_dir.glob(f"{title}.md"))
        if not matching_local:
            matching_local = [
                f for f in local_processed_dir.glob("*.md") if normalize_title(f.stem) == norm
            ]

        backup_file = None
        local_content = ""
        if matching_local and matching_local[0].exists():
            local_content = matching_local[0].read_text(encoding="utf-8")
            backup_file = self.backup_dir / matching_local[0].name
            if not backup_file.exists():
                shutil.copy2(matching_local[0], backup_file)
            self.journal.record_backup(matching_local[0].stem, str(backup_file))

        # 2. Capture remote fulltext
        remote_text = self.get_remote_source_fulltext(sid) if sid else None

        # Check if remote text differs from local text (preserving variant losslessly)
        has_variant = False
        variant_file = None
        if remote_text and local_content and compute_sha256(remote_text) != compute_sha256(local_content):
            has_variant = True
            variant_file = self.backup_dir / f"variant_{sid}_{norm[:30]}.md"
            variant_file.write_text(remote_text, encoding="utf-8")
            logger.info(f"Remote content differs from local for '{title}'. Preserved remote variant to {variant_file}.")

        # Fail closed check
        if not backup_file or not remote_text:
            err_msg = f"Cannot back up source '{title}' ({sid}): Both a local original and remote fulltext are required."
            logger.error(err_msg)
            if fail_closed:
                raise RuntimeError(err_msg)

        meta_record = {
            "source_info": source_info,
            "local_file_backed_up": str(backup_file) if backup_file else None,
            "remote_text_captured": bool(remote_text),
            "remote_variant_file": str(variant_file) if variant_file else None,
            "remote_text": remote_text,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        backup_meta = self.backup_dir / f"meta_{sid or 'unknown'}_{norm[:40]}.json"
        backup_meta.write_text(json.dumps(meta_record, indent=2, ensure_ascii=False), encoding="utf-8")
        self.journal.record_backup(f"{title}_meta", str(backup_meta))

        return backup_file or variant_file or backup_meta

    def consolidate_bundles(
        self,
        processed_dir: Path = DEFAULT_PROCESSED_DIR,
        dry_run: bool = True,
        max_words: int = MAX_BUNDLE_WORDS,
        max_bytes: int = MAX_BUNDLE_BYTES,
    ) -> dict:
        """
        Consolidate individual episode transcripts into safe, deterministic bundles.

        Safety guarantees:
        1. Retains exact original markdown text and frontmatter.
        2. Preserves all local ProcessedMD and Drive files untouched.
        3. Backs up matching originals locally before any NotebookLM deletion.
        4. Verifies remote bundle readiness before deleting covered singles (or handles at-capacity slot swaps safely).
        5. Atomic journaling of every step to guarantee crash-resilient resumption.
        """
        self.bundles_dir.mkdir(parents=True, exist_ok=True)
        plans = build_bundle_plans(
            processed_dir=processed_dir, max_words=max_words, max_bytes=max_bytes
        )

        # Keep existing bundle membership stable as older/newer episodes arrive.
        items = {ep.stem: ep for plan in plans for ep in plan.episodes}
        covered = set()
        retained = []
        for name, info in self.journal.data["bundles"].items():
            stems = info["episodes"]
            if any(stem not in items for stem in stems):
                raise RuntimeError(f"Missing original transcript for journaled bundle {name}")
            episodes = [items[stem] for stem in stems]
            match = BUNDLE_FILENAME_PATTERN.match(f"{name}.md")
            retained_plan = BundlePlanItem(
                name, f"{name}.md", episodes[0].date_str, episodes[-1].date_str,
                int(match.group(3) or 1) if match else 1, episodes,
            )
            retained_plan.render_content()
            retained.append(retained_plan)
            covered.update(stems)
        if covered:
            plans = build_bundle_plans(processed_dir, max_words, max_bytes, exclude_stems=covered)
            plans = retained + plans
        results = {
            "dry_run": dry_run,
            "total_bundles_planned": len(plans),
            "bundles_written": 0,
            "bundles_uploaded": 0,
            "singles_deleted": 0,
            "skipped_bundles": 0,
            "errors": [],
        }

        # Step 1: Write all bundle markdown files locally
        written_bundles: List[Tuple[BundlePlanItem, Path]] = []
        for plan in plans:
            b_path = self.bundles_dir / plan.filename
            b_content = plan.render_content()
            if not dry_run:
                b_path.write_text(b_content, encoding="utf-8")
            written_bundles.append((plan, b_path))
            results["bundles_written"] += 1

        logger.info(
            f"Prepared {len(written_bundles)} bundle files (dry_run={dry_run}) from {processed_dir}."
        )

        if dry_run:
            logger.info("DRY RUN: No remote NotebookLM changes will be made.")
            for plan, b_path in written_bundles:
                logger.info(
                    f"  - {plan.bundle_name}: {len(plan.episodes)} episodes, {plan.total_words} words, {plan.total_bytes / 1024:.1f} KB"
                )
            return results

        if not self.is_available:
            err = "NotebookLM is not authenticated. Cannot execute remote consolidation."
            logger.error(err)
            results["errors"].append(err)
            return results

        # Step 2: Query remote state with raise_on_error=True
        remote_sources = self.list_sources(force_refresh=True, raise_on_error=True)
        remote_by_norm: Dict[str, dict] = {
            normalize_title(s.get("title", "")): s for s in remote_sources if s.get("title")
        }
        current_count = len(remote_sources)
        logger.info(f"Current NotebookLM source count: {current_count}/{NOTEBOOKLM_CAPACITY_LIMIT}")

        # Step 3: Process bundles in two passes if needed (pass 1: bundles with covered singles to free slots; pass 2: remaining bundles)
        def count_covered(plan_item: BundlePlanItem) -> int:
            return sum(1 for ep in plan_item.episodes if ep.norm_title in remote_by_norm)

        sorted_bundles = sorted(written_bundles, key=lambda x: count_covered(x[0]), reverse=True)
        unresolved_bundles: List[Tuple[BundlePlanItem, Path]] = []

        for plan, b_path in sorted_bundles:
            # Re-fetch or check remote title mapping to avoid orphan duplicates
            norm_bundle_name = normalize_title(f"{plan.bundle_name} [{plan.sha256}]")
            existing_remote = remote_by_norm.get(norm_bundle_name)

            # Check if already recorded in journal as uploaded/verified
            journaled_info = self.journal.data.get("bundles", {}).get(plan.bundle_name)
            if (
                journaled_info
                and journaled_info.get("status") in ("uploaded", "verified")
                and journaled_info.get("sha256") == plan.sha256
                and existing_remote
            ):
                logger.info(f"Bundle '{plan.bundle_name}' already uploaded and verified. Skipping upload.")
                results["skipped_bundles"] += 1
                b_source_id = existing_remote.get("id")
            else:
                # Need to upload bundle
                # If capacity is tight (>= 300), we must free a slot first by backing up and deleting ONE covered single
                covered_in_remote = [
                    remote_by_norm[ep.norm_title]
                    for ep in plan.episodes
                    if ep.norm_title in remote_by_norm
                ]

                if current_count >= NOTEBOOKLM_CAPACITY_LIMIT and not existing_remote:
                    if not covered_in_remote:
                        logger.warning(
                            f"Notebook at capacity ({current_count}) and no covered episodes currently in remote for '{plan.bundle_name}'. Deferring to second pass."
                        )
                        unresolved_bundles.append((plan, b_path))
                        continue

                    # Safe single slot release: backup local, record in journal, delete
                    single_to_release = covered_in_remote[0]
                    s_id = single_to_release.get("id")
                    s_title = single_to_release.get("title", "")
                    logger.info(f"Capacity limit reached. Backing up and releasing slot for '{s_title}'...")

                    self.backup_source_locally(single_to_release, processed_dir, fail_closed=True)
                    self.journal.record_replaced_source(
                        stem=s_title,
                        source_id=s_id,
                        title=s_title,
                        bundle_name=plan.bundle_name,
                        deleted=False,  # pending deletion
                    )

                    if self.delete_source(s_id):
                        current_count -= 1
                        results["singles_deleted"] += 1
                        self.journal.record_replaced_source(
                            stem=s_title,
                            source_id=s_id,
                            title=s_title,
                            bundle_name=plan.bundle_name,
                            deleted=True,
                        )
                        remote_by_norm.pop(normalize_title(s_title), None)
                    else:
                        err = f"Failed to release slot by deleting {s_id} ({s_title})"
                        logger.error(err)
                        results["errors"].append(err)
                        continue

                # Check if bundle title already exists in remote (orphan from earlier run) before adding new
                b_source_id = existing_remote.get("id") if existing_remote else None
                if not b_source_id:
                    logger.info(f"Uploading bundle '{plan.bundle_name}' ({plan.total_words} words)...")
                    ok, b_source_id = self.add_source(b_path, title=f"{plan.bundle_name} [{plan.sha256}]")
                    if not ok or not b_source_id:
                        err = f"Failed to upload bundle '{plan.bundle_name}'"
                        logger.error(err)
                        results["errors"].append(err)
                        continue
                    current_count += 1
                    results["bundles_uploaded"] += 1

                # Poll source readiness: MUST confirm ready before deleting covered originals
                if not self.wait_source_ready(b_source_id, timeout=120):
                    err = f"Bundle '{plan.bundle_name}' ({b_source_id}) did not confirm ready. Halting deletion of covered singles."
                    logger.error(err)
                    results["errors"].append(err)
                    continue

                self.journal.record_bundle(
                    bundle_name=plan.bundle_name,
                    sha256=plan.sha256,
                    source_id=b_source_id,
                    status="verified",
                    episodes=[ep.stem for ep in plan.episodes],
                )
                for ep in plan.episodes:
                    self.journal.record_digest(ep.stem, ep.sha256)

            old_bundle_id = journaled_info.get("source_id") if journaled_info else None
            if old_bundle_id and old_bundle_id != b_source_id:
                if not self.delete_source(old_bundle_id):
                    results["errors"].append(f"Could not remove superseded bundle {old_bundle_id}")
                else:
                    current_count -= 1
            # Step 4: Now that bundle is uploaded and verified, delete remaining individual episode sources covered by this bundle
            for ep in plan.episodes:
                matching_single = remote_by_norm.get(ep.norm_title)
                if matching_single:
                    s_id = matching_single.get("id")
                    s_title = matching_single.get("title", ep.stem)
                    # Verify backup
                    self.backup_source_locally(matching_single, processed_dir, fail_closed=True)
                    self.journal.record_replaced_source(ep.stem, s_id, s_title, plan.bundle_name, deleted=False)
                    logger.info(f"Removing covered individual source '{s_title}' ({s_id})...")
                    if self.delete_source(s_id):
                        current_count -= 1
                        results["singles_deleted"] += 1
                        self.journal.record_replaced_source(
                            stem=ep.stem,
                            source_id=s_id,
                            title=s_title,
                            bundle_name=plan.bundle_name,
                            deleted=True,
                        )
                        remote_by_norm.pop(ep.norm_title, None)
                    else:
                        logger.warning(f"Could not delete individual source {s_id} ({s_title})")
        # Second pass for deferred bundles now that slots have been freed
        for plan, b_path in unresolved_bundles:
            norm_bundle_name = normalize_title(f"{plan.bundle_name} [{plan.sha256}]")
            existing_remote = remote_by_norm.get(norm_bundle_name)
            if current_count >= NOTEBOOKLM_CAPACITY_LIMIT and not existing_remote:
                err = f"Notebook still at capacity ({current_count}) for deferred bundle '{plan.bundle_name}'"
                logger.error(err)
                results["errors"].append(err)
                continue

            b_source_id = existing_remote.get("id") if existing_remote else None
            if not b_source_id:
                logger.info(f"Uploading deferred bundle '{plan.bundle_name}' ({plan.total_words} words)...")
                ok, b_source_id = self.add_source(b_path, title=f"{plan.bundle_name} [{plan.sha256}]")
                if not ok or not b_source_id:
                    err = f"Failed to upload deferred bundle '{plan.bundle_name}'"
                    logger.error(err)
                    results["errors"].append(err)
                    continue
                current_count += 1
                results["bundles_uploaded"] += 1

            if not self.wait_source_ready(b_source_id, timeout=120):
                err = f"Deferred bundle '{plan.bundle_name}' did not confirm ready."
                logger.error(err)
                results["errors"].append(err)
                continue

            self.journal.record_bundle(
                bundle_name=plan.bundle_name,
                sha256=plan.sha256,
                source_id=b_source_id,
                status="verified",
                episodes=[ep.stem for ep in plan.episodes],
            )
            for ep in plan.episodes:
                self.journal.record_digest(ep.stem, ep.sha256)
            for ep in plan.episodes:
                matching_single = remote_by_norm.get(ep.norm_title)
                if matching_single:
                    s_id = matching_single.get("id")
                    s_title = matching_single.get("title", ep.stem)
                    # Verify backup
                    self.journal.record_replaced_source(ep.stem, s_id, s_title, plan.bundle_name, deleted=False)
                    self.backup_source_locally(matching_single, processed_dir)
                    logger.info(f"Removing covered individual source '{s_title}' ({s_id})...")
                    if self.delete_source(s_id):
                        current_count -= 1
                        results["singles_deleted"] += 1
                        self.journal.record_replaced_source(
                            stem=ep.stem,
                            source_id=s_id,
                            title=s_title,
                            bundle_name=plan.bundle_name,
                            deleted=True,
                        )
                        remote_by_norm.pop(ep.norm_title, None)
                    else:
                        logger.warning(f"Could not delete individual source {s_id} ({s_title})")

            # Update journal status to verified
            self.journal.record_bundle(
                bundle_name=plan.bundle_name,
                sha256=plan.sha256,
                source_id=b_source_id,
                status="verified",
                episodes=[ep.stem for ep in plan.episodes],
            )

        logger.info(
            f"Consolidation complete. Bundles uploaded: {results['bundles_uploaded']}, Singles deleted: {results['singles_deleted']}, Errors: {len(results['errors'])}"
        )
        return results

    def sync_all(self, processed_dir: Path = DEFAULT_PROCESSED_DIR) -> int:
        """Sync all processed Markdown transcripts to NotebookLM, skipping existing or bundled ones."""
        if not self.is_available:
            print("\n" + "=" * 70)
            print("  NOTEBOOKLM AUTHENTICATION REQUIRED")
            print("=" * 70)
            print("  To enable fully automated source ingestion into NotebookLM:")
            print("  Run: uv run notebooklm login")
            print("=" * 70 + "\n")
            return 0

        md_files = sorted(processed_dir.glob("*.md"))
        existing_titles = self.get_existing_source_titles(force_refresh=True)
        logger.info(f"Found {len(existing_titles)} existing sources in NotebookLM. Checking {len(md_files)} local files...")

        success_count = 0
        for f in md_files:
            if self.sync_transcript(f):
                success_count += 1

        logger.info(f"NotebookLM sync check complete: {success_count}/{len(md_files)} up-to-date.")
        return success_count


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NotebookLM Auto-Import, Deduplication & Lossless Bundling CLI"
    )
    parser.add_argument("--notebook", default=DEFAULT_NOTEBOOK_ID, help="Target Notebook ID")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
        help="Path to ProcessedMD directory",
    )
    parser.add_argument(
        "--bundles-dir",
        type=Path,
        default=DEFAULT_BUNDLES_DIR,
        help="Path to save consolidated bundle files",
    )
    parser.add_argument(
        "--consolidate",
        action="store_true",
        help="Run transcript bundling consolidation (Dry run by default)",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply consolidation mutations to remote NotebookLM (disables dry-run)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Sync all transcripts in ProcessedMD (skipping existing and bundled)",
    )
    parser.add_argument("--clean", action="store_true", help="Remove duplicate sources from NotebookLM")
    parser.add_argument("--file", help="Sync a specific markdown transcript")
    parser.add_argument("--login", action="store_true", help="Launch NotebookLM browser login")
    parser.add_argument("--status", action="store_true", help="Show consolidation journal status")
    return parser


def main():
    parser = build_cli_parser()
    args = parser.parse_args()

    syncer = NotebookLMSync(
        notebook_id=args.notebook,
        bundles_dir=args.bundles_dir,
    )

    if args.login:
        print("Launching NotebookLM login via Playwright Chromium...")
        subprocess.run(["notebooklm", "login"])
    elif args.status:
        journal = syncer.journal
        print(f"Journal updated at: {journal.data.get('updated_at')}")
        print(f"Bundles recorded: {len(journal.data.get('bundles', {}))}")
        for b_name, b_info in journal.data.get("bundles", {}).items():
            print(f"  - {b_name} [{b_info.get('status')}]: {len(b_info.get('episodes', []))} episodes")
        print(f"Replaced singles recorded: {len(journal.data.get('replaced_sources', {}))}")
    elif args.consolidate:
        dry_run = not args.apply
        if dry_run:
            print("Running in DRY RUN mode (pass --apply to execute remote changes)...")
        else:
            print("Applying consolidation to NotebookLM...")
        res = syncer.consolidate_bundles(processed_dir=args.processed_dir, dry_run=dry_run)
        print(json.dumps(res, indent=2))
        if res["errors"]:
            raise SystemExit(1)
    elif args.clean:
        syncer.clean_duplicates()
    elif args.file:
        syncer.sync_transcript(Path(args.file))
    elif args.all:
        syncer.sync_all(processed_dir=args.processed_dir)
    else:
        # Default action
        if args.consolidate:
            pass
        else:
            syncer.sync_all(processed_dir=args.processed_dir)


if __name__ == "__main__":
    main()
