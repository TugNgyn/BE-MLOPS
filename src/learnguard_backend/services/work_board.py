"""Advisor work board rules (design: ba-srs/06-work-queue-design.md).

Pure rules and database work, no HTTP. One person has at most one open item. The
system never moves or removes an item an advisor has touched; it only adds labels.
All dates are board days: the real local date, or the demo clock when it is on.
"""

import hashlib
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from learnguard_backend.db.entities import (
    AdvisorAssignment,
    DemoClock,
    MLPrediction,
    StudentPerson,
    WorkBoardState,
    WorkItem,
    WorkItemEvent,
)
from learnguard_backend.services.alert_history import (
    STATE_ORDER,
    Alert,
    alert_states,
    as_utc,
    weekly_marker,
)
from learnguard_backend.services.oulad_signals import compute_signals
from learnguard_backend.services.person_work import (
    contact_states,
    person_of_students,
)
from learnguard_backend.services.query_batches import batches

LOCAL_TZ = timezone(timedelta(hours=7))
COURSE_DAY_START = 27
TODAY_SYSTEM_CAP = 8
WEEK_TO_BACKLOG_DAYS = 7
STALE_DAYS = 14
DONE_VISIBLE_DAYS = 14
CONTACTED_SUPPRESS_DAYS = 7
DISMISSED_SUPPRESS_DAYS = 14
MAX_SNOOZE_DAYS = 365
METRIC_WINDOW_DAYS = 7
MIN_GROUP = 10
OPEN_COLUMNS = ("today", "week", "backlog", "snoozed")
COLUMNS = (*OPEN_COLUMNS, "done")

REASON_LABELS = {
    "idle14_missed": "Không học 14 ngày và lỡ hạn nộp",
    "low_score": "Bài vừa nộp dưới 40 điểm",
    "follow_up_due": "Đến hẹn theo dõi",
    "idle14": "Không học 14 ngày",
    "missed_deadline": "Lỡ hạn nộp",
    "model_flag": "Mô hình tuần 4 gắn cờ",
    "manual": "Cố vấn tự thêm",
}
_REASON_ORDER = {code: index for index, code in enumerate(REASON_LABELS)}
_PRIORITY_RANK = {"P1": 0, "P2": 1, None: 2}
_ROSTER_UNSET = date(1970, 1, 1)
_END = 10**6


class BoardError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --- Demo clock -----------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    enabled: bool
    today: date
    course_day: int


def read_clock(session: Session, enabled: bool) -> Clock:
    real = datetime.now(LOCAL_TZ).date()
    offset = (session.scalar(select(DemoClock.offset_days).where(DemoClock.id == 1)) or 0) if enabled else 0
    return Clock(enabled, real + timedelta(days=offset), COURSE_DAY_START + offset)


def advance_clock(session: Session, days: int) -> None:
    """Add days to the demo clock atomically."""
    result = session.execute(update(DemoClock).where(DemoClock.id == 1).values(
        offset_days=DemoClock.offset_days + days))
    if result.rowcount == 0:  # type: ignore[attr-defined]
        try:
            with session.begin_nested():
                session.add(DemoClock(id=1, offset_days=days))
        except IntegrityError:
            session.execute(update(DemoClock).where(DemoClock.id == 1).values(
                offset_days=DemoClock.offset_days + days))


# --- Signals to priority ---------------------------------------------------------


@dataclass(frozen=True)
class Analysis:
    codes: list[str]
    priority: str | None
    modules: int
    state: str | None = None  # weekly data only, see alert_history
    level: int = 0
    weeks_open: int = 0
    weekly_at: datetime | None = None  # latest weekly run of this person
    reopened_at: datetime | None = None


def _person_alert(modules: list[dict[str, Any]], alerts: dict[tuple[str, str, str], Alert]) -> Alert | None:
    """The most urgent open alert of one person's modules (None state when all are closed)."""
    found = [alerts[key] for m in modules
             if (key := (m["code_module"], m["code_presentation"], m["student_key"])) in alerts]
    if not found:
        return None
    return min(found, key=lambda a: (STATE_ORDER.get(a.state or "", 9), -a.level, -a.weeks_open))


def analyse(
    session: Session, modules_by_person: dict[str, list[dict[str, Any]]], clock: Clock, data_dir: str,
) -> dict[str, Analysis]:
    """Reasons, priority and number of affected modules for each person."""
    enrolments = [(m["code_module"], m["code_presentation"], m["student_key"])
                  for modules in modules_by_person.values() for m in modules]
    signals = compute_signals(data_dir, enrolments, clock.course_day)
    student_person = {m["student_key"]: person for person, modules in modules_by_person.items()
                      for m in modules}
    follow_ups = contact_states(session, student_person)
    alerts = alert_states(session, set(student_person))
    result: dict[str, Analysis] = {}
    for person, modules in modules_by_person.items():
        idle = missed = low = False
        affected = 0
        flagged = False
        for module in modules:
            key = (module["code_module"], module["code_presentation"], module["student_key"])
            found = signals.get(key)
            # With weekly data the model flag is "an alert is open", not the current score.
            module_has = alerts[key].state is not None if key in alerts else module["flagged"]
            flagged = flagged or module_has
            if found is not None:
                idle, missed, low = idle or found.idle14, missed or found.missed_deadline, low or found.low_score
                module_has = module_has or found.idle14 or found.missed_deadline or found.low_score
            affected += module_has
        follow_up = follow_ups.get(person, ("", None, None))[2]
        due = follow_up is not None and follow_up <= clock.today
        codes = []
        if idle and missed:
            codes.append("idle14_missed")
        if low:
            codes.append("low_score")
        if due:
            codes.append("follow_up_due")
        if idle and not missed:
            codes.append("idle14")
        if missed and not idle:
            codes.append("missed_deadline")
        if flagged:
            codes.append("model_flag")
        priority = "P1" if (idle and missed) or low or due else "P2" if (idle or missed or flagged) else None
        alert = _person_alert(modules, alerts)
        result[person] = Analysis(codes, priority, affected) if alert is None else Analysis(
            codes, priority, affected, alert.state, alert.level, alert.weeks_open,
            max(alerts[key].scored_at for m in modules
                if (key := (m["code_module"], m["code_presentation"], m["student_key"])) in alerts),
            alert.reopened_at)
    return result


def _rank_key(
    item: WorkItem, today: date, analysis: dict[str, Analysis],
) -> tuple[int, int, int, int, int, int, int, date, int]:
    """Same priority first: alert state, new, more modules, model flag, longest waiting.

    Without weekly data every state is None, so the alert terms are equal for all items.
    """
    new = (today - item.created_day).days <= 1
    found = analysis.get(item.person_key)
    state = (1, 0, 0) if found is None or found.state is None else (
        STATE_ORDER[found.state], -found.level, -found.weeks_open)
    return (_PRIORITY_RANK[item.priority], *state, 0 if new else 1, -item.signal_modules,
            0 if "model_flag" in item.reasons else 1, item.created_day, item.id or 0)


# --- Events and placement ---------------------------------------------------------


def _event(session: Session, item: WorkItem, actor_id: int | None, action: str,
           from_column: str | None, to_column: str | None, detail: dict[str, Any] | None = None) -> None:
    session.add(WorkItemEvent(
        work_item_id=item.id, actor_id=actor_id, action=action, from_column=from_column,
        to_column=to_column, detail=detail or {}, at=_now(),
    ))


def _column_items(session: Session, advisor_id: int, column: str, exclude: int | None = None) -> list[WorkItem]:
    query = select(WorkItem).where(WorkItem.advisor_id == advisor_id, WorkItem.board_column == column,
                                   WorkItem.done_kind.is_(None))
    if exclude is not None:
        query = query.where(WorkItem.id != exclude)
    return list(session.scalars(query.order_by(WorkItem.position, WorkItem.id)))


def _place(session: Session, item: WorkItem, index: int | None) -> None:
    """Put an open item at ``index`` (end when None) of its column and renumber it."""
    others = _column_items(session, item.advisor_id, item.board_column, exclude=item.id)
    at = len(others) if index is None else min(index, len(others))
    others.insert(at, item)
    for position, member in enumerate(others):
        if member.position != position:
            member.position = position


def _finish(item: WorkItem, kind: str, today: date) -> None:
    item.board_column, item.done_kind, item.done_day = "done", kind, today
    item.pinned, item.snoozed_until, item.column_since_day = False, None, today
    item.position = 0


def _move(item: WorkItem, column: str, today: date) -> None:
    item.board_column, item.column_since_day = column, today
    if column != "today":
        item.pinned = False
    if column != "snoozed":
        item.snoozed_until = None


# --- Daily refresh ------------------------------------------------------------------


def _roster_hash(persons: list[str]) -> str:
    return hashlib.sha256(",".join(sorted(persons)).encode()).hexdigest()


def _lock_state(session: Session, advisor_id: int) -> WorkBoardState:
    state = session.get(WorkBoardState, advisor_id, with_for_update=True)
    if state is None:
        try:
            with session.begin_nested():
                session.add(WorkBoardState(advisor_id=advisor_id, board_day=_ROSTER_UNSET, roster_hash=""))
        except IntegrityError:
            pass
        state = session.get(WorkBoardState, advisor_id, with_for_update=True, populate_existing=True)
    assert state is not None
    return state


def refresh_board(
    session: Session, advisor_id: int, clock: Clock, data_dir: str,
    modules_by_person: dict[str, list[dict[str, Any]]],
) -> bool:
    """Recompute this advisor's items when the board day or the roster changed."""
    # A weekly run re-opens the refresh on the same board day; baseline data leaves the hash as is.
    marker = weekly_marker(session, {m["code_presentation"]
                                     for modules in modules_by_person.values() for m in modules})
    roster = _roster_hash([*modules_by_person, *([marker] if marker else [])])
    state = _lock_state(session, advisor_id)
    if state.board_day == clock.today and state.roster_hash == roster:
        return False
    today = clock.today
    analysis = analyse(session, modules_by_person, clock, data_dir)
    open_items = {item.person_key: item for item in session.scalars(select(WorkItem).where(
        WorkItem.advisor_id == advisor_id, WorkItem.done_kind.is_(None)))}

    # People who left this advisor are closed; people who arrived bring their open item along.
    leaving = {person: item for person, item in open_items.items() if person not in modules_by_person}
    heirs = _new_advisors(session, advisor_id, set(leaving))
    for person, item in leaving.items():
        del open_items[person]
        if person in heirs:  # still assigned, to someone else: the item goes with the person
            _event(session, item, None, "transferred", item.board_column, item.board_column,
                   {"from_advisor": advisor_id, "to_advisor": heirs[person]})
            item.advisor_id = heirs[person]
            continue
        before = item.board_column
        _finish(item, "closed", today)
        item.note = item.note or "Đã bỏ phân công"
        _event(session, item, None, "unassigned", before, "done")
    for batch in batches(modules_by_person):
        for item in session.scalars(select(WorkItem).where(
                WorkItem.person_key.in_(batch), WorkItem.advisor_id != advisor_id,
                WorkItem.done_kind.is_(None))):
            _event(session, item, None, "transferred", item.board_column, item.board_column,
                   {"from_advisor": item.advisor_id, "to_advisor": advisor_id})
            item.advisor_id = advisor_id
            open_items[item.person_key] = item

    recent_done: dict[str, WorkItem] = {}
    for item in session.scalars(select(WorkItem).where(
            WorkItem.advisor_id == advisor_id, WorkItem.done_kind.is_not(None),
            WorkItem.done_day >= today - timedelta(days=DISMISSED_SUPPRESS_DAYS)
    ).order_by(WorkItem.done_day, WorkItem.id)):
        recent_done[item.person_key] = item

    # 1-2. Create or update items from the fresh signals.
    created_items: list[tuple[WorkItem, list[str]]] = []
    for person in modules_by_person:
        found = analysis[person]
        existing = open_items.get(person)
        if existing is None:
            if found.priority is None or _suppressed(recent_done.get(person), found, today):
                continue
            created = WorkItem(
                person_key=person, advisor_id=advisor_id, board_column="week", priority=found.priority,
                source="system", reasons=found.codes, labels=[], signal_modules=found.modules,
                pinned=False, position=_END, touched=False, created_day=today, column_since_day=today,
                created_at=_now(), updated_at=_now(),
            )
            session.add(created)
            created_items.append((created, found.codes))
            open_items[person] = created
            continue
        _update_from_signals(session, existing, found, today)
    if created_items:
        session.flush()
        created_at = _now()
        session.add_all([
            WorkItemEvent(
                work_item_id=created.id, actor_id=None, action="created",
                from_column=None, to_column="week", detail={"reasons": codes}, at=created_at,
            )
            for created, codes in created_items
        ])

    # 3. Snoozed items whose day has come return: P1 to today, the rest to this week.
    for item in open_items.values():
        if item.board_column == "snoozed" and item.snoozed_until is not None and item.snoozed_until <= today:
            before = item.board_column
            _move(item, "today" if item.priority == "P1" else "week", today)
            item.position = _END
            _event(session, item, None, "unsnoozed", before, item.board_column)

    # 4. Top up today to the cap with untouched P1 items; keep the ones already there.
    system = [item for item in open_items.values()
              if item.source == "system" and not item.touched and item.board_column in ("today", "week")]
    for item in system:
        if item.board_column == "today" and item.priority != "P1":
            _move(item, "week", today)
            item.position = _END
            _event(session, item, None, "auto_week", "today", "week")
    p1_today = sorted((i for i in system if i.board_column == "today"), key=lambda i: _rank_key(i, today, analysis))
    for item in p1_today[TODAY_SYSTEM_CAP:]:
        _move(item, "week", today)
        item.position = _END
        _event(session, item, None, "auto_week", "today", "week")
    free = TODAY_SYSTEM_CAP - min(len(p1_today), TODAY_SYSTEM_CAP)
    waiting = sorted((i for i in system if i.board_column == "week" and i.priority == "P1"),
                     key=lambda i: _rank_key(i, today, analysis))
    for item in waiting[:free]:
        _move(item, "today", today)
        item.position = _END
        _event(session, item, None, "auto_today", "week", "today")

    # 5. Untouched items still in this week after 7 days go to the backlog.
    for item in system:
        if item.board_column == "week" and (today - item.column_since_day).days >= WEEK_TO_BACKLOG_DAYS:
            _move(item, "backlog", today)
            item.position = _END
            _event(session, item, None, "auto_backlog", "week", "backlog")

    _renumber(session, advisor_id, open_items, today, analysis)
    state.board_day, state.roster_hash = today, roster
    return True


def _new_advisors(session: Session, advisor_id: int, persons: set[str]) -> dict[str, int]:
    """person_key -> advisor now responsible, for persons assigned to another advisor."""
    found: dict[str, int] = {}
    for batch in batches(persons):
        for person, other in session.execute(
            select(StudentPerson.person_key, AdvisorAssignment.advisor_id)
            .join(AdvisorAssignment, AdvisorAssignment.student_key == StudentPerson.student_key)
            .where(StudentPerson.person_key.in_(batch), AdvisorAssignment.advisor_id != advisor_id)
            .order_by(AdvisorAssignment.advisor_id)
        ):
            found.setdefault(person, other)
    return found


def _suppressed(last: WorkItem | None, found: Analysis, today: date) -> bool:
    """A recent contact or dismissal keeps a person off the board unless a follow-up is due."""
    if last is None or "follow_up_due" in found.codes or last.done_day is None:
        return False
    # A rise reported by a weekly run after the item was finished reopens it.
    if found.state == "escalated" and found.weekly_at and as_utc(last.updated_at) < found.weekly_at:
        return False
    # A reopened case stays reopened when a later week drops back.
    if found.state and found.reopened_at and as_utc(last.updated_at) < found.reopened_at:
        return False
    days = (today - last.done_day).days
    return (last.done_kind == "contacted" and days < CONTACTED_SUPPRESS_DAYS) or (
        last.done_kind == "dismissed" and days < DISMISSED_SUPPRESS_DAYS)


def _update_from_signals(session: Session, item: WorkItem, found: Analysis, today: date) -> None:
    labels = [label for label in item.labels]
    # Weekly data: a model item only clears because it was handled, never because it recovered.
    handled = found.weekly_at is not None and "model_flag" in item.reasons
    if item.source == "system":
        if found.priority is None:
            if not item.touched:
                before = item.board_column
                _finish(item, "recovered", today)
                item.note = "Đã xử lý" if handled else "Tự phục hồi"
                _event(session, item, None, "auto_recovered", before, "done")
                return
            if "recovered" not in labels and not handled:
                labels.append("recovered")
                _event(session, item, None, "label_recovered", item.board_column, item.board_column)
            item.labels = labels
            return
        codes = found.codes
    else:
        codes = ["manual", *found.codes]
    worsened = _PRIORITY_RANK[found.priority] < _PRIORITY_RANK[item.priority]
    labels = [label for label in labels if label != "recovered"]
    if worsened and "worsened" not in labels:
        labels.append("worsened")
        _event(session, item, None, "label_worsened", item.board_column, item.board_column,
               {"from": item.priority, "to": found.priority})
    if (codes, found.priority, found.modules) != (item.reasons, item.priority, item.signal_modules):
        item.reasons, item.priority, item.signal_modules = codes, found.priority, found.modules
    item.labels = labels


def _renumber(session: Session, advisor_id: int, open_items: dict[str, WorkItem], today: date,
              analysis: dict[str, Analysis]) -> None:
    """Rank the untouched items of each column; touched items keep their place."""
    session.flush()
    for column in OPEN_COLUMNS:
        members = sorted((i for i in open_items.values() if i.board_column == column),
                         key=lambda i: (i.position, i.id))
        fixed = {index: item for index, item in enumerate(members) if item.touched or item.source == "advisor"}
        loose = sorted((i for i in members if i not in fixed.values()), key=lambda i: _rank_key(i, today, analysis))
        ordered = iter(loose)
        for index in range(len(members)):
            item = fixed.get(index) or next(ordered)
            if item.position != index:
                item.position = index


# --- Reading the board ----------------------------------------------------------------


def _labels(item: WorkItem, today: date) -> list[str]:
    labels = list(item.labels)
    if item.done_kind is None and (today - item.created_day).days >= STALE_DAYS:
        labels.append("stale")
    return labels


def item_view(
    item: WorkItem, modules: list[dict[str, Any]], today: date, alert: Alert | None = None,
) -> dict[str, Any]:
    end = item.done_day if item.done_kind and item.done_day else today
    state = None if alert is None or item.done_kind else alert.state
    weekly_label = {"model_flag": "Mô hình gắn cờ"} if alert else {}
    return {
        "id": item.id, "person_key": item.person_key, "column": item.board_column,
        "priority": item.priority, "source": item.source,
        "reasons": [{"code": code, "label": weekly_label.get(code, REASON_LABELS[code])}
                    for code in item.reasons],
        "alert_state": state, "weeks_open": alert.weeks_open if alert and state else None,
        "pinned": item.pinned, "position": item.position, "snoozed_until": item.snoozed_until,
        "dismiss_reason": item.dismiss_reason, "done_kind": item.done_kind,
        "labels": _labels(item, today), "age_days": (end - item.created_day).days,
        "note": item.note, "modules": modules,
    }


def board_view(
    session: Session, advisor_id: int, clock: Clock, modules_by_person: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    items = session.scalars(select(WorkItem).where(
        WorkItem.advisor_id == advisor_id,
        (WorkItem.done_kind.is_(None)) | (WorkItem.done_day >= clock.today - timedelta(days=DONE_VISIBLE_DAYS)),
    ).order_by(WorkItem.position, WorkItem.id))
    columns: dict[str, list[dict[str, Any]]] = {column: [] for column in COLUMNS}
    done: list[WorkItem] = []
    alerts = alert_states(session, {m["student_key"] for modules in modules_by_person.values() for m in modules})
    for item in items:
        if item.person_key not in modules_by_person:
            continue  # reassigned away: no longer this advisor's to see
        if item.done_kind:
            done.append(item)
        else:
            columns[item.board_column].append(
                item_view(item, modules_by_person[item.person_key], clock.today,
                          _person_alert(modules_by_person[item.person_key], alerts)))
    done.sort(key=lambda i: (i.done_day or clock.today, i.id), reverse=True)
    columns["done"] = [item_view(i, modules_by_person[i.person_key], clock.today) for i in done]
    return {
        "today": clock.today, "demo_clock": clock.enabled, "course_day": clock.course_day,
        "columns": columns, "totals": {column: len(rows) for column, rows in columns.items()},
    }


# --- Changes made by advisors --------------------------------------------------------------


def owned_item(session: Session, advisor_id: int, item_id: int, roster: dict[str, Any]) -> WorkItem:
    item = session.scalar(select(WorkItem).where(WorkItem.id == item_id).with_for_update())
    # Same denial for missing, someone else's and no-longer-assigned items.
    if item is None or item.advisor_id != advisor_id or item.person_key not in roster:
        raise BoardError(403, "FORBIDDEN", "You do not have access to this resource.")
    return item


def apply_change(
    session: Session, item: WorkItem, actor_id: int, clock: Clock, *, column: str | None = None,
    position: int | None = None, pinned: bool | None = None, snoozed_until: date | None = None,
    dismiss_reason: str | None = None, dismiss_note: str | None = None, bulk: bool = False,
) -> None:
    """One advisor change. The caller has validated the combination of fields."""
    if item.done_kind is not None:
        raise BoardError(409, "ITEM_DONE", "Việc này đã xong.")
    today, before = clock.today, item.board_column
    detail: dict[str, Any] = {"bulk": True} if bulk else {}
    item.touched, item.updated_at = True, _now()
    item.labels = [label for label in item.labels if label != "worsened"]
    if dismiss_reason is not None:
        _finish(item, "dismissed", today)
        item.dismiss_reason, item.dismiss_note = dismiss_reason, dismiss_note
        _event(session, item, actor_id, "dismissed", before, "done", {**detail, "reason": dismiss_reason})
        return
    if snoozed_until is not None or column == "snoozed":
        if snoozed_until is None:
            raise BoardError(422, "SNOOZE_DATE_REQUIRED", "Cần chọn ngày quay lại.")
        if not today < snoozed_until <= today + timedelta(days=MAX_SNOOZE_DAYS):
            raise BoardError(422, "SNOOZE_DATE_INVALID", "Ngày quay lại phải sau hôm nay và trong vòng một năm.")
        _move(item, "snoozed", today)
        item.snoozed_until = snoozed_until
        _place(session, item, None)
        _event(session, item, actor_id, "snoozed", before, "snoozed", {**detail, "until": snoozed_until.isoformat()})
        return
    if column == "done":
        _finish(item, "closed", today)
        _event(session, item, actor_id, "closed", before, "done", detail)
        return
    target = "today" if pinned else column or before
    if target != before:
        _move(item, target, today)
    if pinned is not None:
        item.pinned = pinned if target == "today" else False
    if pinned:
        position = 0 if position is None else position
    if target != before or position is not None:
        _place(session, item, position if position is not None else None)
        action = "moved" if target != before else "reordered"
        _event(session, item, actor_id, action, before, target, detail)
    if pinned is not None:
        _event(session, item, actor_id, "pinned" if pinned else "unpinned", before, target, detail)


def person_alert(session: Session, modules: list[dict[str, Any]]) -> Alert | None:
    return _person_alert(modules, alert_states(session, {m["student_key"] for m in modules}))


def create_manual_item(
    session: Session, advisor_id: int, person: str, modules: list[dict[str, Any]], column: str,
    note: str | None, clock: Clock, data_dir: str,
) -> WorkItem:
    found = analyse(session, {person: modules}, clock, data_dir)[person]
    item = WorkItem(
        person_key=person, advisor_id=advisor_id, board_column=column, priority=found.priority,
        source="advisor", reasons=["manual", *found.codes], labels=[], signal_modules=found.modules,
        pinned=False, position=_END, note=note, touched=True, created_day=clock.today,
        column_since_day=clock.today, created_at=_now(), updated_at=_now(),
    )
    try:
        with session.begin_nested():
            session.add(item)
            session.flush()
    except IntegrityError:
        raise BoardError(409, "OPEN_ITEM_EXISTS", "Sinh viên này đã có việc đang mở.") from None
    _place(session, item, None)
    _event(session, item, advisor_id, "created", None, column, {"source": "advisor"})
    return item


def on_intervention_saved(
    session: Session, actor_id: int, student_key: str, status: str, follow_up: date | None, clock: Clock,
) -> None:
    """A saved status update closes or snoozes the person's open item (if any)."""
    person = person_of_students(session, {student_key}).get(student_key)
    if person is None:
        return
    item = session.scalar(select(WorkItem).where(
        WorkItem.person_key == person, WorkItem.done_kind.is_(None)).with_for_update())
    if item is None:
        return
    before, today = item.board_column, clock.today
    if status == "closed":
        _finish(item, "closed", today)
        _event(session, item, actor_id, "closed", before, "done", {"via": "status_update"})
    elif follow_up is not None and follow_up > today:
        _move(item, "snoozed", today)
        item.snoozed_until = follow_up
        item.touched = True
        _place(session, item, None)
        _event(session, item, actor_id, "snoozed", before, "snoozed",
               {"via": "status_update", "until": follow_up.isoformat()})
    elif status == "contacted":
        _finish(item, "contacted", today)
        _event(session, item, actor_id, "contacted", before, "done", {"via": "status_update"})
    else:
        return
    item.updated_at = _now()


# --- Manager metrics ---------------------------------------------------------------------


def _hide_small(count: int) -> int | None:
    """Exact from ten and for zero; 1..9 is hidden."""
    return None if 0 < count < MIN_GROUP else count


def resolve_presentation(session: Session, role: str, requested: str | None, current: str) -> str:
    """The presentation a report covers: managers always get the current one.

    An admin may ask for another presentation, which must exist in the data (else 422).
    """
    if role != "admin" or requested is None:
        return current
    known = set(session.scalars(select(MLPrediction.code_presentation).distinct()))
    if requested not in known:
        raise BoardError(422, "UNKNOWN_PRESENTATION", "Đợt học không có trong dữ liệu.")
    return requested


def manager_metrics(session: Session, clock: Clock, presentation: str | None = None) -> dict[str, Any]:
    """Counts across all advisors, never per advisor; a count of 1..9 is hidden.

    Each count stands alone (no published figure is a sum of others), so only the
    counts themselves are hidden. ``presentation`` limits the items to people
    enrolled in it.
    """
    since = clock.today - timedelta(days=METRIC_WINDOW_DAYS)
    scope: list[Any] = []
    if presentation is not None:
        scope.append(WorkItem.person_key.in_(
            select(StudentPerson.person_key)
            .join(MLPrediction, MLPrediction.student_key == StudentPerson.student_key)
            .where(MLPrediction.code_presentation == presentation)))
    new = session.scalar(select(func.count()).select_from(WorkItem).where(
        WorkItem.created_day > since, *scope)) or 0
    backlog = session.scalar(select(func.count()).select_from(WorkItem).where(
        WorkItem.board_column == "backlog", WorkItem.done_kind.is_(None), *scope)) or 0
    finished = list(session.execute(select(
        WorkItem.done_kind, WorkItem.dismiss_reason, WorkItem.created_day, WorkItem.done_day,
    ).where(WorkItem.done_day > since, *scope)))
    contacted = [(row.done_day - row.created_day).days for row in finished if row.done_kind == "contacted"]
    handled = sum(row.done_kind in ("contacted", "closed") for row in finished)
    reasons: dict[str, int] = {}
    for row in finished:
        if row.done_kind == "dismissed" and row.dismiss_reason:
            reasons[row.dismiss_reason] = reasons.get(row.dismiss_reason, 0) + 1
    result: dict[str, Any] = {
        "new_7d": _hide_small(new), "handled_7d": _hide_small(handled),
        "open_backlog": _hide_small(backlog),
        "median_days_to_first_contact": median(contacted) if len(contacted) >= MIN_GROUP else None,
        "dismissed_by_reason": {reason: _hide_small(count) for reason, count in sorted(reasons.items())},
    }
    hidden = {"new_7d": new, "handled_7d": handled, "open_backlog": backlog,
              "median_days_to_first_contact": len(contacted)}
    hidden.update({f"dismissed_by_reason.{reason}": count for reason, count in reasons.items()})
    result["suppressed_reasons"] = {
        field: "small" for field, count in hidden.items() if 0 < count < MIN_GROUP}
    result["code_presentation"] = presentation
    return result
