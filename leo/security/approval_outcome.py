"""Idempotent, restart-safe follow-up reporting for resolved approval cards.

When an approval card reaches a terminal state (``approved``, ``consumed``,
``denied``, or ``expired``), the card itself is edited in place, which leaves
the originating conversation without an explicit follow-up message. This module
claims a durable marker (``outcome_reported_at`` inside ``approvals.metadata``)
inside a single conditional SQLite update so each resolved card produces
exactly one outcome report even across concurrent handlers or process restarts.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from typing import Any, Optional

from .. import db
from ..logging import get_logger
from .approval_cards import (
    KIND_SCHEDULE_CREATE,
    KIND_SCHEDULE_EDIT,
    is_schedule_kind,
)

_LOG = get_logger("security.approval_outcome")

TERMINAL_STATUSES = frozenset({"approved", "consumed", "denied", "expired"})
_APPROVED_STATUSES = frozenset({"approved", "consumed"})
_TERMINAL_SQL = "('approved', 'consumed', 'denied', 'expired')"
REPORTED_META_KEY = "outcome_reported_at"
BASELINE_KV_KEY = "approval_outcome_baseline_at"
_PLACEHOLDER_DENY_REASONS = frozenset({"", "no reason supplied"})

SendOutcomeFn = Callable[[str, str, Optional[str], str], Awaitable[bool]]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        keys = row.keys()
    except AttributeError:
        return default
    return row[key] if key in keys else default


def outcome_destination(row: Any) -> tuple[str, str, str | None] | None:
    """Return ``(channel, target, thread_id)`` for a resolved approval row."""
    meta = _parse_metadata(_row_get(row, "metadata"))
    channel = str(meta.get("origin_channel") or meta.get("delivered_channel") or "").strip()
    target = str(meta.get("origin_target") or meta.get("delivered_target") or "").strip()
    if not channel or not target:
        return None
    thread = str(meta.get("origin_thread_id") or "").strip() or None
    return channel, target, thread


def format_approval_outcome(row: Any) -> str | None:
    """Render a concise follow-up message for a terminal approval row."""
    status = str(_row_get(row, "status") or "").strip().lower()
    if status not in TERMINAL_STATUSES:
        return None

    kind = str(_row_get(row, "kind") or "").strip()
    meta = _parse_metadata(_row_get(row, "metadata"))
    action = str(_row_get(row, "action") or "").strip()
    title = str(
        meta.get("title")
        or meta.get("schedule_name")
        or meta.get("job_name")
        or meta.get("command_preview")
        or ""
    ).strip()
    if len(title) > 120:
        title = title[:117].rstrip() + "..."
    subject = title or action.removeprefix("tool:").replace(":", " ") or "requested action"

    outcome = str(meta.get("outcome") or "").strip()
    deny_reason = str(_row_get(row, "deny_reason") or meta.get("deny_reason") or "").strip()

    if kind == KIND_SCHEDULE_EDIT:
        if status in _APPROVED_STATUSES:
            if outcome:
                return f"Approved: schedule change applied for {subject} ({outcome})."
            return f"Approved: schedule change for {subject} can proceed."
        if status == "denied":
            base = f"Denied: schedule change for {subject} was stopped; nothing was changed."
            if deny_reason.lower() not in _PLACEHOLDER_DENY_REASONS:
                return f"{base} Reason: {deny_reason}"
            return base
        return f"Expired: approval card for schedule change ({subject}) timed out; nothing was changed."

    if kind == KIND_SCHEDULE_CREATE:
        if status in _APPROVED_STATUSES:
            if outcome:
                return f"Approved: scheduled job created for {subject} ({outcome})."
            return f"Approved: scheduled job {subject} can proceed."
        if status == "denied":
            base = f"Denied: scheduled job {subject} was stopped; nothing was created."
            if deny_reason.lower() not in _PLACEHOLDER_DENY_REASONS:
                return f"{base} Reason: {deny_reason}"
            return base
        return f"Expired: approval card for scheduled job ({subject}) timed out; nothing was created."

    if is_schedule_kind(kind):
        if status in _APPROVED_STATUSES:
            return f"Approved: schedule request ({subject}) can proceed."
        if status == "denied":
            return f"Denied: schedule request ({subject}) was stopped; nothing was changed."
        return f"Expired: approval card for schedule request ({subject}) timed out; nothing was changed."

    if status in _APPROVED_STATUSES:
        return f"Approved: {subject} can proceed."
    if status == "denied":
        base = f"Denied: {subject} was stopped and not executed."
        if deny_reason.lower() not in _PLACEHOLDER_DENY_REASONS:
            return f"{base} Reason: {deny_reason}"
        return base
    return f"Expired: approval card for {subject} timed out; nothing was changed."


async def claim_outcome_report(
    approval_id: str,
    *,
    reported_at: str | None = None,
    require_terminal: bool = True,
) -> dict[str, Any] | None:
    """Atomically claim outcome reporting for one approval row.

    Returns the row dict when this caller won the claim, or ``None`` when the
    row does not exist, is still pending (when *require_terminal* is True), or
    was already reported.
    """
    stamp = reported_at or _utc_now_iso()
    status_clause = f"AND status IN {_TERMINAL_SQL} " if require_terminal else ""
    cursor = await db.execute(
        "UPDATE approvals "
        "SET metadata = json_set(COALESCE(metadata, '{}'), '$.outcome_reported_at', ?) "
        "WHERE id = ? "
        f"{status_clause}"
        "AND json_extract(COALESCE(metadata, '{}'), '$.outcome_reported_at') IS NULL",
        (stamp, approval_id),
    )
    if int(getattr(cursor, "rowcount", 0) or 0) != 1:
        return None
    row = await db.fetchone("SELECT * FROM approvals WHERE id = ?", (approval_id,))
    return dict(row) if row is not None else None


async def ensure_outcome_baseline(*, now: str | None = None) -> tuple[str, bool]:
    """Return the persisted cutoff timestamp for outcome reconciliation.

    On first run, stores the current UTC timestamp in ``kv`` and marks all
    pre-existing unreported terminal approvals so upgrading does not spam old
    chats. Returns ``(baseline_iso, newly_seeded)``.
    """
    existing = await db.fetchone(
        "SELECT value FROM kv WHERE key = ?",
        (BASELINE_KV_KEY,),
    )
    if existing is not None and str(existing["value"] or "").strip():
        return str(existing["value"]).strip(), False

    stamp = now or _utc_now_iso()
    cursor = await db.execute(
        "INSERT OR IGNORE INTO kv(key, value, updated_at) VALUES(?, ?, ?)",
        (BASELINE_KV_KEY, stamp, stamp),
    )
    seeded = int(getattr(cursor, "rowcount", 0) or 0) == 1
    row = await db.fetchone(
        "SELECT value FROM kv WHERE key = ?",
        (BASELINE_KV_KEY,),
    )
    baseline = str(row["value"]).strip() if row is not None and row["value"] else stamp
    if seeded:
        await db.execute(
            "UPDATE approvals "
            "SET metadata = json_set(COALESCE(metadata, '{}'), '$.outcome_reported_at', ?) "
            f"WHERE status IN {_TERMINAL_SQL} "
            "AND json_extract(COALESCE(metadata, '{}'), '$.outcome_reported_at') IS NULL",
            (baseline,),
        )
    return baseline, seeded


async def release_outcome_claim(approval_id: str) -> None:
    """Release a claim after a transient send failure so a retry can report it."""
    await db.execute(
        "UPDATE approvals "
        "SET metadata = json_remove(COALESCE(metadata, '{}'), '$.outcome_reported_at') "
        "WHERE id = ?",
        (approval_id,),
    )


async def report_approval_outcome(
    approval_id: str,
    send: SendOutcomeFn,
    *,
    fallback_destination: tuple[str, str, str | None] | None = None,
) -> bool:
    """Claim and send the follow-up outcome message for *approval_id* once."""
    if not approval_id:
        return False
    row = await claim_outcome_report(approval_id)
    if row is None:
        return False
    destination = outcome_destination(row) or fallback_destination
    message = format_approval_outcome(row)
    if destination is None or not message:
        await release_outcome_claim(approval_id)
        return False
    channel, target, thread_id = destination
    try:
        delivered = await send(channel, target, thread_id, message)
    except Exception as exc:  # noqa: BLE001 - release claim for retry
        _LOG.warning(
            "approval outcome follow-up failed",
            extra={"approval_id": approval_id, "channel": channel, "error": type(exc).__name__},
        )
        await release_outcome_claim(approval_id)
        return False
    if not delivered:
        await release_outcome_claim(approval_id)
        return False
    return True


async def reconcile_unreported_outcomes(
    send: SendOutcomeFn,
    *,
    fallback_destination: tuple[str, str, str | None] | None = None,
    resolved_after: str | None = None,
    limit: int = 50,
) -> int:
    """Report terminal approvals that were resolved without a follow-up (e.g. during restart).

    On the very first startup (when no baseline exists in ``kv``), pre-existing
    terminal approvals are marked silently and ``0`` is returned so upgrading
    does not replay historical outcomes.
    """
    cutoff = resolved_after
    if cutoff is None:
        cutoff, newly_seeded = await ensure_outcome_baseline()
        if newly_seeded:
            return 0
    rows = await db.fetchall(
        "SELECT id FROM approvals "
        f"WHERE status IN {_TERMINAL_SQL} "
        "AND json_extract(COALESCE(metadata, '{}'), '$.outcome_reported_at') IS NULL "
        "AND COALESCE(resolved_at, created_at) >= ? "
        "ORDER BY COALESCE(resolved_at, created_at) ASC LIMIT ?",
        (cutoff, max(1, min(int(limit), 500))),
    )
    reported = 0
    for row in rows or []:
        if await report_approval_outcome(
            str(row["id"]),
            send,
            fallback_destination=fallback_destination,
        ):
            reported += 1
    return reported


__all__ = [
    "BASELINE_KV_KEY",
    "REPORTED_META_KEY",
    "TERMINAL_STATUSES",
    "claim_outcome_report",
    "ensure_outcome_baseline",
    "format_approval_outcome",
    "outcome_destination",
    "reconcile_unreported_outcomes",
    "release_outcome_claim",
    "report_approval_outcome",
]
