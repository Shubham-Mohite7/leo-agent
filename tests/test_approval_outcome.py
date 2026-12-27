"""Tests for idempotent, restart-safe approval card outcome reporting (#450)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from leo.security import approval_outcome


class _FakeCursor:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


class _FakeDB:
    """Minimal async SQLite wrapper matching leo.db.execute/fetchone/fetchall."""

    def __init__(self, path: Path) -> None:
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            """
            CREATE TABLE approvals (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                resolved_at TEXT,
                status TEXT NOT NULL,
                actor TEXT,
                action TEXT NOT NULL,
                resource TEXT,
                risk TEXT NOT NULL,
                reason TEXT,
                requested_by TEXT,
                metadata TEXT,
                kind TEXT,
                outcome TEXT,
                deny_reason TEXT
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    async def execute(self, sql: str, params: tuple = ()) -> _FakeCursor:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return _FakeCursor(cur.rowcount)

    async def fetchone(self, sql: str, params: tuple = ()):
        cur = self.conn.execute(sql, params)
        return cur.fetchone()

    async def fetchall(self, sql: str, params: tuple = ()):
        cur = self.conn.execute(sql, params)
        return cur.fetchall()

    def insert(
        self,
        approval_id: str,
        *,
        status: str,
        kind: str = "schedule_edit",
        action: str = "schedule.edit",
        outcome: str = "",
        deny_reason: str = "",
        metadata: dict | None = None,
        resolved_at: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO approvals (
                id, created_at, resolved_at, status, actor, action, resource,
                risk, reason, requested_by, metadata, kind, outcome, deny_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                "2026-12-27T10:00:00+00:00",
                resolved_at,
                status,
                "agent",
                action,
                "sched-1",
                "high",
                "edit requested",
                "user:1",
                json.dumps(metadata or {}),
                kind,
                outcome,
                deny_reason,
            ),
        )
        self.conn.commit()


class ApprovalOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.fake_db = _FakeDB(Path(self._tmp.name) / "approvals.sqlite3")
        self._db_patch = patch.object(approval_outcome, "db", self.fake_db)
        self._db_patch.start()

    async def asyncTearDown(self) -> None:
        self._db_patch.stop()
        self.fake_db.close()
        self._tmp.cleanup()

    async def test_approved_schedule_edit_reports_once_to_origin(self) -> None:
        sent: list[tuple[str, str, str | None, str]] = []

        async def send(channel: str, target: str, thread_id: str | None, text: str) -> bool:
            sent.append((channel, target, thread_id, text))
            return True

        self.fake_db.insert(
            "app-1",
            status="approved",
            kind="schedule_edit",
            outcome="changed",
            metadata={
                "origin_channel": "telegram",
                "origin_target": "chat-42",
                "origin_thread_id": "7",
                "title": "Daily digest",
            },
            resolved_at="2026-12-27T10:05:00+00:00",
        )

        first = await approval_outcome.report_approval_outcome("app-1", send)
        second = await approval_outcome.report_approval_outcome("app-1", send)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertEqual(len(sent), 1)
        channel, target, thread_id, text = sent[0]
        self.assertEqual((channel, target, thread_id), ("telegram", "chat-42", "7"))
        self.assertIn("Approved", text)
        self.assertIn("Daily digest", text)
        self.assertIn("changed", text)

    async def test_denied_and_expired_report_no_change(self) -> None:
        sent: list[tuple[str, str, str | None, str]] = []

        async def send(channel: str, target: str, thread_id: str | None, text: str) -> bool:
            sent.append((channel, target, thread_id, text))
            return True

        self.fake_db.insert(
            "app-deny",
            status="denied",
            kind="schedule_edit",
            deny_reason="not now",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1", "title": "Standup"},
            resolved_at="2026-12-27T10:06:00+00:00",
        )
        self.fake_db.insert(
            "app-exp",
            status="expired",
            kind="schedule_edit",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1", "title": "Cleanup"},
            resolved_at="2026-12-27T10:15:00+00:00",
        )

        self.assertTrue(await approval_outcome.report_approval_outcome("app-deny", send))
        self.assertTrue(await approval_outcome.report_approval_outcome("app-exp", send))
        self.assertIn("nothing was changed", sent[0][3].lower())
        self.assertIn("not now", sent[0][3])
        self.assertIn("expired", sent[1][3].lower())
        self.assertIn("nothing was changed", sent[1][3].lower())

    async def test_restart_reconciles_unreported_terminal_rows_exactly_once(self) -> None:
        sent: list[tuple[str, str, str | None, str]] = []

        async def send(channel: str, target: str, thread_id: str | None, text: str) -> bool:
            sent.append((channel, target, thread_id, text))
            return True

        self.fake_db.insert("app-pending", status="pending", metadata={"origin_channel": "telegram", "origin_target": "chat-1"})
        self.fake_db.insert("app-resolved", status="approved", outcome="changed", metadata={"origin_channel": "telegram", "origin_target": "chat-1"})

        first_count = await approval_outcome.reconcile_unreported_outcomes(send)
        second_count = await approval_outcome.reconcile_unreported_outcomes(send)

        self.assertEqual(first_count, 1)
        self.assertEqual(second_count, 0)
        self.assertEqual(len(sent), 1)

    async def test_failed_delivery_releases_claim_for_retry(self) -> None:
        calls = 0

        async def flaky_send(channel: str, target: str, thread_id: str | None, text: str) -> bool:
            nonlocal calls
            calls += 1
            return calls >= 2

        self.fake_db.insert(
            "app-retry",
            status="approved",
            kind="schedule_edit",
            outcome="changed",
            metadata={"origin_channel": "telegram", "origin_target": "chat-9"},
        )

        self.assertFalse(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertTrue(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertFalse(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertEqual(calls, 2)


if __name__ == "__main__":
    unittest.main()
