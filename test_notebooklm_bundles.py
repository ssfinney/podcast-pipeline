"""Dedicated test suite for NotebookLM transcript bundling, consolidation, capacity, and resume logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import PropertyMock, patch

import pytest

from notebooklm_sync import (
    ConsolidationJournal,
    NotebookLMSync,
    build_bundle_plans,
    extract_date_from_transcript,
)


def create_sample_transcript(tmp_path: Path, filename: str, date: str, title: str, paragraphs: int = 5) -> Path:
    body = "\n\n".join([f"This is paragraph {i} of sermon {title} discussing theological concepts and lessons." for i in range(paragraphs)])
    content = f"""---
title: "{title}"
date: "{date}"
author: "Pastor John"
duration: "45:00"
---

# {title}

- **Date:** {date}
- **Author:** Pastor John

## Summary
A summary of {title}.

---

## Verbatim Prosody Transcript

{body}
"""
    p = tmp_path / filename
    p.write_text(content, encoding="utf-8")
    return p


class TestNotebookLMBundling:
    def test_extract_date(self, tmp_path):
        f1 = create_sample_transcript(tmp_path, "2021-05-02 - Grace Abounds.md", "2021-05-02", "Grace Abounds")
        assert extract_date_from_transcript(f1) == "2021-05-02"

        f2 = tmp_path / "Undated Sermon.md"
        f2.write_text('---\ndate: "2019-12-25"\n---\n# Christmas', encoding="utf-8")
        assert extract_date_from_transcript(f2) == "2019-12-25"

    def test_build_bundle_plans_partitioning(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()

        for i in range(10):
            d = f"2021-01-{i+1:02d}"
            create_sample_transcript(proc_dir, f"{d} - Sermon {i+1}.md", d, f"Sermon {i+1}", paragraphs=10)

        plans = build_bundle_plans(processed_dir=proc_dir, max_episodes=3, max_words=50000, max_bytes=1000000)
        assert len(plans) == 4  # 3, 3, 3, 1
        assert len(plans[0].episodes) == 3
        assert len(plans[1].episodes) == 3
        assert len(plans[2].episodes) == 3
        assert len(plans[3].episodes) == 1

        content0 = plans[0].render_content()
        assert "BEGIN EPISODE: 2021-01-01 - Sermon 1" in content0
        assert "END EPISODE: 2021-01-01 - Sermon 1" in content0
        assert "Verbatim Prosody Transcript" in content0
        assert plans[0].start_date == "2021-01-01"
        assert plans[0].end_date == "2021-01-03"

    def test_journal_atomic_save_and_recovery(self, tmp_path):
        j_path = tmp_path / "journal.json"
        journal = ConsolidationJournal(journal_path=j_path, notebook_id="test_nb_123")

        journal.record_bundle("Bundle 2021-01-01 to 2021-01-03", "hash123", "source_nlm_1", "uploaded", ["2021-01-01 - Ep1", "2021-01-02 - Ep2"])
        journal.record_replaced_source("2021-01-01 - Ep1", "orig_id_1", "2021-01-01 - Ep1", "Bundle 2021-01-01 to 2021-01-03", deleted=True)

        journal2 = ConsolidationJournal(journal_path=j_path, notebook_id="test_nb_123")
        assert journal2.is_episode_covered_by_synced_bundle("2021-01-01 - Ep1") is True
        assert journal2.is_episode_covered_by_synced_bundle("Unbundled Episode") is False
        assert "2021-01-01 - Ep1" in journal2.data["replaced_sources"]

    def test_corrupt_journal_fails_closed(self, tmp_path):
        j_path = tmp_path / "corrupt_journal.json"
        j_path.write_text("{ broken json content", encoding="utf-8")
        with pytest.raises(RuntimeError):
            ConsolidationJournal(journal_path=j_path, notebook_id="test_nb_123")

    def test_backup_source_locally_fails_closed_when_no_source(self, tmp_path):
        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=tmp_path / "Bundles",
            backup_dir=tmp_path / "Backups",
            journal_path=tmp_path / "Bundles" / "journal.json",
        )
        with patch.object(syncer, "get_remote_source_fulltext", return_value=None):
            with pytest.raises(RuntimeError):
                syncer.backup_source_locally({"id": "nonexistent", "title": "Missing"}, tmp_path / "EmptyDir", fail_closed=True)

    def test_backup_source_preserves_remote_variant_losslessly(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        backup_dir = tmp_path / "Backups"
        create_sample_transcript(proc_dir, "2021-01-01 - Ep1.md", "2021-01-01", "Ep1")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=tmp_path / "Bundles",
            backup_dir=backup_dir,
            journal_path=tmp_path / "Bundles" / "journal.json",
        )

        remote_text = "# Differing remote content variant from NotebookLM"
        with patch.object(syncer, "get_remote_source_fulltext", return_value=remote_text):
            syncer.backup_source_locally({"id": "src_123", "title": "2021-01-01 - Ep1"}, proc_dir, fail_closed=True)

            assert (backup_dir / "2021-01-01 - Ep1.md").exists()
            variants = list(backup_dir.glob("variant_src_123_*.md"))
            assert len(variants) == 1
            assert variants[0].read_text(encoding="utf-8") == remote_text

    def test_sync_transcript_skips_bundled(self, tmp_path):
        j_path = tmp_path / "journal.json"
        journal = ConsolidationJournal(journal_path=j_path, notebook_id="test_nb")
        journal.record_bundle("Bundle 2021-01-01 to 2021-01-03", "hash123", "src1", "uploaded", ["2021-01-01 - Ep1"])

        syncer = NotebookLMSync(notebook_id="test_nb", journal_path=j_path)
        ep1_file = tmp_path / "2021-01-01 - Ep1.md"
        ep1_file.write_text("dummy", encoding="utf-8")

        with patch.object(syncer, "add_source") as mock_add:
            assert syncer.sync_transcript(ep1_file) is True
            mock_add.assert_not_called()

    def test_replace_transcript_updates_bundle_from_journal_episodes(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        bundles_dir = tmp_path / "Bundles"
        backup_dir = tmp_path / "Backups"
        j_path = bundles_dir / "journal.json"

        f1 = create_sample_transcript(proc_dir, "2021-01-01 - Ep1.md", "2021-01-01", "Ep1")
        create_sample_transcript(proc_dir, "2021-01-02 - Ep2.md", "2021-01-02", "Ep2")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=bundles_dir,
            backup_dir=backup_dir,
            journal_path=j_path,
        )

        b_name = "Bundle 2021-01-01 to 2021-01-02"
        syncer.journal.record_bundle(b_name, "old_sha", "b_old_id", "verified", ["2021-01-01 - Ep1", "2021-01-02 - Ep2"])

        mock_remote_sources = [{"id": "b_old_id", "title": b_name}]

        deleted = []
        def fake_delete(sid):
            deleted.append(sid)
            return True

        with patch.object(NotebookLMSync, "is_available", new_callable=PropertyMock, return_value=True), \
             patch.object(syncer, "list_sources", return_value=mock_remote_sources), \
             patch.object(syncer, "delete_source", side_effect=fake_delete), \
             patch.object(syncer, "add_source", return_value=(True, "b_new_id")) as mock_add, \
             patch.object(syncer, "wait_source_ready", return_value=True) as mock_wait:

            res = syncer.replace_transcript(f1)
            assert res is True
            # New version uploaded and confirmed ready first
            mock_add.assert_called_once()
            mock_wait.assert_called_with("b_new_id", timeout=120)
            # Old source deleted only after new is ready
            assert "b_old_id" in deleted
            assert syncer.journal.data["bundles"][b_name]["source_id"] == "b_new_id"

    def test_dry_run_makes_no_mutations(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        bundles_dir = tmp_path / "Bundles"
        backup_dir = tmp_path / "Backups"
        j_path = bundles_dir / "journal.json"

        for i in range(3):
            d = f"2021-01-{i+1:02d}"
            create_sample_transcript(proc_dir, f"{d} - Ep{i+1}.md", d, f"Ep{i+1}")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=bundles_dir,
            backup_dir=backup_dir,
            journal_path=j_path,
        )

        with patch.object(NotebookLMSync, "is_available", new_callable=PropertyMock, return_value=True), \
             patch.object(syncer, "add_source") as mock_add, \
             patch.object(syncer, "delete_source") as mock_del:
            
            res = syncer.consolidate_bundles(processed_dir=proc_dir, dry_run=True)
            assert res["dry_run"] is True
            assert res["total_bundles_planned"] == 1
            mock_add.assert_not_called()
            mock_del.assert_not_called()

    def test_capacity_handling_and_slot_release(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        bundles_dir = tmp_path / "Bundles"
        backup_dir = tmp_path / "Backups"
        j_path = bundles_dir / "journal.json"

        for i in range(3):
            d = f"2021-01-{i+1:02d}"
            create_sample_transcript(proc_dir, f"{d} - Ep{i+1}.md", d, f"Ep{i+1}")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=bundles_dir,
            backup_dir=backup_dir,
            journal_path=j_path,
        )

        mock_remote_sources = [
            {"id": f"src_{i}", "title": f"2021-01-0{i+1} - Ep{i+1}"} for i in range(3)
        ] + [{"id": f"other_{i}", "title": f"Other {i}"} for i in range(297)]

        deleted_ids = []
        def fake_delete(sid):
            deleted_ids.append(sid)
            return True

        with patch.object(NotebookLMSync, "is_available", new_callable=PropertyMock, return_value=True), \
             patch.object(syncer, "list_sources", return_value=mock_remote_sources), \
             patch.object(syncer, "get_remote_source_fulltext", return_value="# Sample Fulltext"), \
             patch.object(syncer, "add_source", return_value=(True, "bundle_src_id")) as mock_add, \
             patch.object(syncer, "wait_source_ready", return_value=True) as mock_wait, \
             patch.object(syncer, "delete_source", side_effect=fake_delete):

            res = syncer.consolidate_bundles(processed_dir=proc_dir, dry_run=False)
            assert res["bundles_uploaded"] == 1
            assert res["singles_deleted"] == 3
            assert "src_0" in deleted_ids
            assert "src_1" in deleted_ids
            assert "src_2" in deleted_ids

            assert (backup_dir / "2021-01-01 - Ep1.md").exists()
            assert syncer.journal.data["bundles"]["Bundle 2021-01-01 to 2021-01-03"]["status"] == "verified"
            assert syncer.journal.data["replaced_sources"]["2021-01-01 - Ep1"]["deleted"] is True

            # The bundle must be uploaded and confirmed ready before any single is deleted.
            mock_add.assert_called_once()
            mock_wait.assert_called_once_with("bundle_src_id", timeout=120)

    def test_readiness_failure_halts_deletion(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        bundles_dir = tmp_path / "Bundles"
        backup_dir = tmp_path / "Backups"
        j_path = bundles_dir / "journal.json"

        create_sample_transcript(proc_dir, "2021-01-01 - Ep1.md", "2021-01-01", "Ep1")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=bundles_dir,
            backup_dir=backup_dir,
            journal_path=j_path,
        )

        mock_remote_sources = [{"id": "src_0", "title": "2021-01-01 - Ep1"}]

        with patch.object(NotebookLMSync, "is_available", new_callable=PropertyMock, return_value=True), \
             patch.object(syncer, "list_sources", return_value=mock_remote_sources), \
             patch.object(syncer, "add_source", return_value=(True, "bundle_src_id")), \
             patch.object(syncer, "wait_source_ready", return_value=False), \
             patch.object(syncer, "delete_source") as mock_del:

            res = syncer.consolidate_bundles(processed_dir=proc_dir, dry_run=False)
            assert len(res["errors"]) == 1
            # Must NOT delete covered singles if bundle not confirmed ready
            mock_del.assert_not_called()

    def test_resume_skips_already_verified_bundle(self, tmp_path):
        proc_dir = tmp_path / "ProcessedMD"
        proc_dir.mkdir()
        bundles_dir = tmp_path / "Bundles"
        backup_dir = tmp_path / "Backups"
        j_path = bundles_dir / "journal.json"

        d = "2021-01-01"
        create_sample_transcript(proc_dir, f"{d} - Ep1.md", d, "Ep1")

        syncer = NotebookLMSync(
            notebook_id="test_nb",
            bundles_dir=bundles_dir,
            backup_dir=backup_dir,
            journal_path=j_path,
        )

        plans = build_bundle_plans(processed_dir=proc_dir)
        syncer.journal.record_bundle(plans[0].bundle_name, plans[0].sha256, "b_id_123", "verified", ["2021-01-01 - Ep1"])

        mock_remote_sources = [{"id": "b_id_123", "title": f"{plans[0].bundle_name} [{plans[0].sha256}]"}]

        with patch.object(NotebookLMSync, "is_available", new_callable=PropertyMock, return_value=True), \
             patch.object(syncer, "list_sources", return_value=mock_remote_sources), \
             patch.object(syncer, "add_source") as mock_add:

            res = syncer.consolidate_bundles(processed_dir=proc_dir, dry_run=False)
            assert res["skipped_bundles"] == 1
            assert res["bundles_uploaded"] == 0
            mock_add.assert_not_called()


def test_incremental_bundling_preserves_existing_membership(tmp_path, monkeypatch):
    processed = tmp_path / "ProcessedMD"
    processed.mkdir()
    original = create_sample_transcript(processed, "2021-01-01 - First.md", "2021-01-01", "First")
    original_bytes = original.read_bytes()
    syncer = NotebookLMSync(notebook_id="test", bundles_dir=tmp_path / "bundles", backup_dir=tmp_path / "backups")
    remote = {}
    next_id = 0

    def upload(path, title=None):
        nonlocal next_id
        next_id += 1
        source_id = str(next_id)
        remote[source_id] = {"id": source_id, "title": title, "text": path.read_text()}
        return True, source_id

    monkeypatch.setattr(NotebookLMSync, "is_available", property(lambda self: True))
    monkeypatch.setattr(syncer, "list_sources", lambda **kwargs: list(remote.values()))
    monkeypatch.setattr(syncer, "add_source", upload)
    monkeypatch.setattr(syncer, "wait_source_ready", lambda *args, **kwargs: True)
    monkeypatch.setattr(syncer, "delete_source", lambda source_id: bool(remote.pop(source_id, None)))
    assert not syncer.consolidate_bundles(processed, dry_run=False)["errors"]
    first_source_id = next(iter(remote))

    older = create_sample_transcript(processed, "2020-01-01 - Older.md", "2020-01-01", "Older")
    assert not syncer.consolidate_bundles(processed, dry_run=False)["errors"]
    assert first_source_id in remote
    assert len(remote) == 2
    assert sum(original.read_text() in source["text"] for source in remote.values()) == 1
    assert sum(older.read_text() in source["text"] for source in remote.values()) == 1
    assert original.read_bytes() == original_bytes

    original.write_text(original.read_text() + "\nCorrected transcription.\n")
    assert syncer.sync_transcript(original)
    assert first_source_id not in remote
    assert len(remote) == 2
    assert sum("Corrected transcription." in source["text"] for source in remote.values()) == 1
