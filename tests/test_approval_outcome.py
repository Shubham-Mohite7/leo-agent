"""Tests for idempotent, restart-safe approval card outcome reporting (#450)."""

from __future__ import annotations

import ast
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from leo import db as leo_db
from leo.events import EventBus
from leo.security import approval_outcome
from leo.security.notifier import ApprovalNotifier


class _FakeCursor:
    def __init__(self, rowcount: int) -> None:
        self.rowcount = rowcount


class _FakeDB:
    """Minimal async SQLite wrapper matching leo.db's real approvals/kv schema."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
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
                kind TEXT NOT NULL DEFAULT 'command',
                protocol_version INTEGER NOT NULL DEFAULT 1,
                proposal_id TEXT,
                digest TEXT,
                choices TEXT NOT NULL DEFAULT '[]',
                expires_at TEXT,
                shown_at TEXT,
                answered_at TEXT,
                origin TEXT,
                conversation_id TEXT,
                run_id TEXT,
                tool_call_id TEXT,
                card_revision INTEGER,
                presented_surface TEXT,
                deny_reason TEXT,
                card TEXT
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE kv (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def get_db_path(self) -> Path:
        return self.path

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
        deny_reason: str = "",
        metadata: dict | None = None,
        created_at: str = "2026-12-27T10:00:00+00:00",
        resolved_at: str | None = None,
        shown_at: str | None = None,
        presented_surface: str | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO approvals (
                id, created_at, resolved_at, status, actor, action, resource,
                risk, reason, requested_by, metadata, kind, deny_reason,
                shown_at, presented_surface
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval_id,
                created_at,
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
                deny_reason,
                shown_at,
                presented_surface,
            ),
        )
        self.conn.commit()


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str, str | None]] = []

    async def send(self, target: str, text: str, *, plain_text: bool = False, thread_id: str | None = None) -> None:
        self.sent.append((target, text, thread_id))


class _FakeGateway:
    def __init__(self, adapters: dict[str, _FakeAdapter]) -> None:
        self._adapters = adapters

    def _adapter(self, channel: str):
        return self._adapters.get(channel)


def _settings(db_path: Path, *, enabled: bool = True, channel: str = "telegram", target: str = "op-1"):
    return SimpleNamespace(
        db_path=str(db_path),
        security=SimpleNamespace(
            approval_timeout_seconds=900,
            notify=SimpleNamespace(
                enabled=enabled,
                channel=channel,
                target=target,
                mode="answerable",
                answerable=True,
            ),
        ),
    )


class ApprovalOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "approvals.sqlite3"
        self.fake_db = _FakeDB(self.db_path)
        self._db_patch = patch.object(approval_outcome, "db", self.fake_db)
        self._leo_db_patch = patch.object(leo_db, "execute", self.fake_db.execute)
        self._leo_db_one_patch = patch.object(leo_db, "fetchone", self.fake_db.fetchone)
        self._leo_db_all_patch = patch.object(leo_db, "fetchall", self.fake_db.fetchall)
        self._leo_db_path_patch = patch.object(leo_db, "get_db_path", self.fake_db.get_db_path)
        self._db_patch.start()
        self._leo_db_patch.start()
        self._leo_db_one_patch.start()
        self._leo_db_all_patch.start()
        self._leo_db_path_patch.start()

    async def asyncTearDown(self) -> None:
        self._leo_db_path_patch.stop()
        self._leo_db_all_patch.stop()
        self._leo_db_one_patch.stop()
        self._leo_db_patch.stop()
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
            metadata={
                "origin_channel": "telegram",
                "origin_target": "chat-42",
                "origin_thread_id": "7",
                "title": "Daily digest",
                "outcome": "changed",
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

    async def test_generic_approved_wording_does_not_claim_completed(self) -> None:
        sched_msg = approval_outcome.format_approval_outcome({
            "status": "approved",
            "kind": "schedule_other",
            "metadata": json.dumps({"title": "Nightly job"}),
        })
        self.assertIsNotNone(sched_msg)
        self.assertNotIn("completed", sched_msg.lower())
        self.assertIn("can proceed", sched_msg.lower())

        edit_no_outcome = approval_outcome.format_approval_outcome({
            "status": "approved",
            "kind": "schedule_edit",
            "metadata": json.dumps({"title": "Standup"}),
        })
        self.assertIsNotNone(edit_no_outcome)
        self.assertNotIn("applied", edit_no_outcome.lower())
        self.assertIn("can proceed", edit_no_outcome.lower())

        cmd_consumed = approval_outcome.format_approval_outcome({
            "status": "consumed",
            "kind": "command",
            "action": "tool:shell",
            "metadata": json.dumps({"command_preview": "echo hi"}),
        })
        self.assertIsNotNone(cmd_consumed)
        self.assertIn("approved", cmd_consumed.lower())
        self.assertIn("can proceed", cmd_consumed.lower())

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

    async def test_baseline_silences_preexisting_rows_and_reconciles_new_rows(self) -> None:
        sent: list[tuple[str, str, str | None, str]] = []

        async def send(channel: str, target: str, thread_id: str | None, text: str) -> bool:
            sent.append((channel, target, thread_id, text))
            return True

        # Pre-existing terminal rows before first startup baseline.
        self.fake_db.insert(
            "old-approved",
            status="approved",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1", "outcome": "changed"},
            created_at="2025-01-01T00:00:00+00:00",
            resolved_at="2025-01-01T00:05:00+00:00",
        )
        self.fake_db.insert(
            "old-consumed",
            status="consumed",
            kind="command",
            action="tool:shell",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1"},
            created_at="2025-01-02T00:00:00+00:00",
            resolved_at="2025-01-02T00:01:00+00:00",
        )

        # First startup seeds the baseline and sends nothing.
        first_count = await approval_outcome.reconcile_unreported_outcomes(send)
        self.assertEqual(first_count, 0)
        self.assertEqual(sent, [])

        # New rows resolved after the baseline must be reconciled once (including consumed).
        self.fake_db.insert(
            "app-pending",
            status="pending",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1"},
            created_at="2099-01-01T00:00:00+00:00",
        )
        self.fake_db.insert(
            "new-approved",
            status="approved",
            metadata={"origin_channel": "telegram", "origin_target": "chat-1", "outcome": "changed"},
            created_at="2099-01-01T00:00:00+00:00",
            resolved_at="2099-01-01T00:05:00+00:00",
        )
        self.fake_db.insert(
            "new-consumed",
            status="consumed",
            kind="command",
            action="tool:shell",
            metadata={"origin_channel": "telegram", "origin_target": "chat-2"},
            created_at="2099-01-01T00:00:00+00:00",
            resolved_at="2099-01-01T00:06:00+00:00",
        )

        second_count = await approval_outcome.reconcile_unreported_outcomes(send)
        third_count = await approval_outcome.reconcile_unreported_outcomes(send)

        self.assertEqual(second_count, 2)
        self.assertEqual(third_count, 0)
        self.assertEqual(len(sent), 2)
        self.assertEqual({item[1] for item in sent}, {"chat-1", "chat-2"})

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
            metadata={"origin_channel": "telegram", "origin_target": "chat-9", "outcome": "changed"},
        )

        self.assertFalse(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertTrue(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertFalse(await approval_outcome.report_approval_outcome("app-retry", flaky_send))
        self.assertEqual(calls, 2)

    async def test_expiry_events_send_exactly_one_message_and_block_reconcile(self) -> None:
        bus = EventBus(persist=False)
        telegram = _FakeAdapter()
        gateway = _FakeGateway({"telegram": telegram})
        notifier = ApprovalNotifier(gateway, _settings(self.db_path), events=bus)

        # conftest.py sets LEO_NO_NOTIFY=1 across pytest; clear it here so the
        # notifier attaches its subscriptions against the isolated test DB.
        with patch.dict(
            "os.environ",
            {"LEO_DB_PATH": str(self.db_path), "LEO_NO_NOTIFY": ""},
        ):
            self.assertTrue(notifier.start())
            # Seed baseline before expiry so reconcile would pick it up if unclaimed.
            await approval_outcome.ensure_outcome_baseline(now="2099-01-01T00:00:00+00:00")
            self.fake_db.insert(
                "exp-1",
                status="expired",
                kind="command",
                action="tool:shell",
                metadata={
                    "origin_channel": "telegram",
                    "origin_target": "op-1",
                    "delivered_target": "op-1",
                },
                resolved_at="2099-01-01T00:05:00+00:00",
            )

            await bus.emit("approval.resolved", approval_id="exp-1", status="expired")
            await bus.emit(
                "approval.expired",
                approval_id="exp-1",
                action="tool:shell",
                risk="high",
                origin_channel="telegram",
                origin_target="op-1",
            )
            reconciled = await notifier.reconcile_outcomes()

        self.assertEqual(len(telegram.sent), 1)
        self.assertIn("expired", telegram.sent[0][1].lower())
        self.assertEqual(reconciled, 0)

    async def test_notify_disabled_still_reports_to_reachable_origin(self) -> None:
        bus = EventBus(persist=False)
        telegram = _FakeAdapter()
        gateway = _FakeGateway({"telegram": telegram})
        notifier = ApprovalNotifier(gateway, _settings(self.db_path, enabled=False), events=bus)

        # conftest.py sets LEO_NO_NOTIFY=1 across pytest; clear it here so
        # only the disabled notify config is under test.
        with patch.dict(
            "os.environ",
            {"LEO_DB_PATH": str(self.db_path), "LEO_NO_NOTIFY": ""},
        ):
            # Operator notifications are disabled, so start() returns False,
            # yet outcome follow-ups still reach the card's origin chat.
            self.assertFalse(notifier.start())
            self.fake_db.insert(
                "orig-approved",
                status="approved",
                kind="schedule_edit",
                metadata={
                    "origin_channel": "telegram",
                    "origin_target": "group-77",
                    "origin_thread_id": "9",
                    "title": "Backup",
                    "outcome": "changed",
                },
                resolved_at="2099-01-01T00:05:00+00:00",
            )
            self.fake_db.insert(
                "orig-expired",
                status="expired",
                kind="command",
                action="tool:shell",
                metadata={
                    "origin_channel": "telegram",
                    "origin_target": "group-77",
                    "delivered_target": "group-77",
                },
                resolved_at="2099-01-01T00:06:00+00:00",
            )

            await bus.emit("approval.resolved", approval_id="orig-approved", status="approved")
            await bus.emit(
                "approval.expired",
                approval_id="orig-expired",
                action="tool:shell",
                risk="high",
                origin_channel="telegram",
                origin_target="group-77",
            )

        self.assertEqual(len(telegram.sent), 2)
        self.assertEqual(telegram.sent[0][0], "group-77")
        self.assertEqual(telegram.sent[0][2], "9")
        self.assertIn("Approved", telegram.sent[0][1])
        self.assertEqual(telegram.sent[1][0], "group-77")
        self.assertIn("expired", telegram.sent[1][1].lower())

    def test_startup_invokes_reconcile_outcomes_after_notifier_start(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "leo" / "core" / "app.py"
        tree = ast.parse(app_path.read_text(encoding="utf-8"))
        init_fn = None
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef) and node.name == "initialize":
                init_fn = node
                break
        self.assertIsNotNone(init_fn)

        call_lines: dict[str, int] = {}
        for node in ast.walk(init_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                val = node.func.value
                if isinstance(val, ast.Attribute) and val.attr == "approval_notifier":
                    call_lines[node.func.attr] = node.lineno
                if isinstance(val, ast.Attribute) and val.attr == "permissions":
                    call_lines[node.func.attr] = node.lineno

        self.assertIn("start", call_lines)
        self.assertIn("recover_pending_expiries", call_lines)
        self.assertIn("reconcile_outcomes", call_lines)
        self.assertLess(call_lines["start"], call_lines["reconcile_outcomes"])
        self.assertLess(call_lines["recover_pending_expiries"], call_lines["reconcile_outcomes"])


if __name__ == "__main__":
    unittest.main()
