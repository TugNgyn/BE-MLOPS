"""Feedback analytics (E4), risk trajectory (F5) and weekly priority list (F6).

Everything here informs people. Nothing retrains, relabels or re-scores.
"""
from collections import Counter
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from heapq import heappop, heappush
from itertools import count
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Response
from sqlalchemy import and_, exists, func, or_, select, tuple_
from sqlalchemy.orm import Session, aliased, sessionmaker

from learnguard_backend.api.advisor_workflow import (
    LOCAL_TZ,
    MAX_EXPORT_ROWS,
    STUDENT_PATH,
    Actor,
    _audit,
    _by_profile,
    _csv_response,
    _error,
    _iso,
    _prediction,
    _profile,
    _require_admin,
    assigned_filter,
)
from learnguard_backend.api.authorization import advisor_term
from learnguard_backend.db.entities import (
    AdvisorAssignment,
    AuditLog,
    Brief,
    Decision,
    Intervention,
    ManualFlag,
    MLPrediction,
    MLRiskTrajectory,
    PredictionAssessment,
    StudentDeferral,
    User,
)
from learnguard_backend.db.repository import assigned_condition
from learnguard_backend.services.action_data import (
    class_medians,
    contact_history,
    facts_of,
    key_of,
    last_contact,
    reasons_of,
)
from learnguard_backend.services.alert_history import (
    BASELINE_CUTOFF,
    STATE_ORDER,
    alert_states,
)
from learnguard_backend.services.csv_export import render_csv
from learnguard_backend.services.person_work import (
    LEVEL_RANK,
    NEAR_THRESHOLD_MARGIN,
    load_modules,
    module_entry,
    person_of_students,
    risk_band,
    summarize_modules,
)
from learnguard_backend.services.query_batches import QUERY_BATCH_SIZE, batches
from learnguard_backend.services.student_activity import assessment_days
from learnguard_backend.services.work_board import BoardError, resolve_presentation
from learnguard_backend.settings import BackendSettings

# Groups smaller than this show counts only, never percentages.
MIN_GROUP_SIZE = 10
_COVERAGE_COMPLEMENTS = (
    ("students", ("needs_review",)),
    ("students", ("needing_contact",)),
    ("students", ("not_yet_contacted",)),
    ("students", ("contacted_last_7d",)),
    ("students", ("needing_contact", "needs_review")),
    ("students", ("not_yet_contacted", "needs_review")),
    ("students", ("contacted_last_7d", "needs_review")),
    ("needing_contact", ("not_yet_contacted",)),
    ("needing_contact", ("contacted_last_7d",)),
    ("needing_contact", ("not_yet_contacted", "contacted_last_7d")),
    ("open_cases", ("follow_ups_overdue",)),
)
MAX_REASONS = 200
RISK_BAND_LABELS = {
    "at_or_above_threshold": "Từ ngưỡng trở lên",
    "near_threshold": "Gần ngưỡng",
    "below_threshold": "Dưới ngưỡng",
    "unknown": "Không có dữ liệu",
}
FLAT_TOLERANCE = 0.05


_FEEDBACK_HEADER = (
    "Loại phản hồi", "Thời điểm", "Mã học phần", "Đợt học", "Mã sinh viên",
    "Mã người thực hiện", "Mức rủi ro", "Giá trị", "Lý do", "Mã lý do",
)
_VALUE_LABELS = {
    "agree": "Đồng ý", "disagree": "Không đồng ý",
    "accept": "Chấp nhận", "reject": "Từ chối", "edit": "Chỉnh sửa",
    "planned": "Đã lên kế hoạch", "contacted": "Đã liên hệ",
    "no_response": "Chưa phản hồi", "closed": "Đã đóng",
}


def trend_of(scores: list[float]) -> tuple[str, float | None]:
    """Latest scored point against the one before it."""
    if len(scores) < 2:
        return "unknown", None
    delta = round(scores[-1] - scores[-2], 6)
    if abs(delta) <= FLAT_TOLERANCE:
        return "flat", delta
    return ("rising" if delta > 0 else "falling"), delta


def _group(verdicts: Iterable[str]) -> dict[str, Any]:
    counts = Counter(verdicts)
    total = counts["agree"] + counts["disagree"]
    enough = total >= MIN_GROUP_SIZE
    return {
        "total": total,
        "agree": counts["agree"],
        "disagree": counts["disagree"],
        "agree_rate": counts["agree"] / total if enough else None,
        "disagree_rate": counts["disagree"] / total if enough else None,
    }


def _grouped(rows: list[PredictionAssessment], *names: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[str]] = {}
    for row in rows:
        values = {
            "code_module": row.code_module,
            "risk_band": risk_band(row.risk_score, row.threshold),
        }
        groups.setdefault(tuple(values[name] for name in names), []).append(row.verdict)
    result = []
    for key, verdicts in sorted(groups.items()):
        item: dict[str, Any] = dict(zip(names, key))
        if "risk_band" in item:
            item["risk_band_label"] = RISK_BAND_LABELS[item["risk_band"]]
        result.append({**item, **_group(verdicts)})
    return result


def _scope(model: Any, code_module: str | None, code_presentation: str | None) -> list[Any]:
    return [
        column == value for column, value in (
            (model.code_module, code_module),
            (model.code_presentation, code_presentation),
        ) if value is not None
    ]


def _brief_events(
    session: Session, code_module: str | None, code_presentation: str | None
) -> list[tuple[str, datetime, int | None, str, str, str]]:
    """(action, time, user, module, presentation, student) for accept/reject/edit."""
    scope = _scope(Brief, code_module, code_presentation)
    events: list[tuple[str, datetime, int | None, str, str, str]] = [
        (action, at, user, brief.code_module, brief.code_presentation, brief.student_key)
        for action, at, user, brief in session.execute(
            select(Decision.action, Decision.decided_at, Decision.user_id, Brief)
            .join(Brief, Brief.brief_id == Decision.brief_id).where(*scope)
        )
    ]
    # Edits are recorded in the audit log, not in ``decisions``.
    edits = session.execute(
        select(AuditLog.at, AuditLog.user_id, AuditLog.entity_id)
        .where(AuditLog.action == "brief_edit")
    ).all()
    ids = {int(entity) for _, _, entity in edits if entity and entity.isdigit()}
    briefs = {
        str(brief.brief_id): brief
        for brief in session.scalars(select(Brief).where(Brief.brief_id.in_(ids), *scope))
    }
    for at, user, entity in edits:
        brief = briefs.get(entity or "")
        if brief is not None:
            events.append(("edit", at, user, brief.code_module,
                           brief.code_presentation, brief.student_key))
    return events


def _not_future() -> Any:
    """Exclude trajectory rows past the enrolment's current prediction cutoff (backfilled weeks)."""
    return exists().where(
        MLPrediction.code_module == MLRiskTrajectory.code_module,
        MLPrediction.code_presentation == MLRiskTrajectory.code_presentation,
        MLPrediction.student_key == MLRiskTrajectory.student_key,
        MLPrediction.cutoff_day >= MLRiskTrajectory.cutoff_day,
    )


def scored_series(session: Session, keys: set[tuple[str, str, str]]) -> dict[tuple, list[float]]:
    """Scored trajectory points per student, in cutoff order."""
    if len(keys) > QUERY_BATCH_SIZE:
        result: dict[tuple, list[float]] = {}
        for batch in batches(keys):
            result.update(scored_series(session, set(batch)))
        return result
    series: dict[tuple, list[float]] = {}
    if not keys:
        return series
    for row in session.scalars(
        select(MLRiskTrajectory).where(
            tuple_(
                MLRiskTrajectory.code_module,
                MLRiskTrajectory.code_presentation,
                MLRiskTrajectory.student_key,
            ).in_(keys),
            MLRiskTrajectory.status == "scored",
            MLRiskTrajectory.risk_score.is_not(None),
            _not_future(),
        ).order_by(MLRiskTrajectory.cutoff_day)
    ):
        series.setdefault(
            (row.code_module, row.code_presentation, row.student_key), []
        ).append(row.risk_score)  # type: ignore[arg-type]
    return series


def _due_follow_ups(
    session: Session, advisor_id: int, today: date, *scope: Any
) -> dict[tuple[str, str, str], tuple[date, MLPrediction]]:
    """The advisor's unclosed follow-ups due today or earlier; the oldest date per student."""
    due: dict[tuple[str, str, str], tuple[date, MLPrediction]] = {}
    for follow_up, prediction in session.execute(
        select(Intervention, MLPrediction)
        .join(MLPrediction, (MLPrediction.code_module == Intervention.code_module)
              & (MLPrediction.code_presentation == Intervention.code_presentation)
              & (MLPrediction.student_key == Intervention.student_key))
        .where(func.coalesce(Intervention.owner_id, Intervention.advisor_id) == advisor_id,
               Intervention.status != "closed",
               Intervention.follow_up_date <= today, *scope)
        .order_by(Intervention.follow_up_date, Intervention.intervention_id)
    ):
        due.setdefault(key_of(prediction), (follow_up.follow_up_date, prediction))  # type: ignore[arg-type]
    return due


def action_data(
    session: Session,
    rows: list[Any],
    *,
    user_id: int,
    window_days: int,
    series: dict[tuple, list[float]] | None = None,
    due: dict[tuple[str, str, str], tuple[date, MLPrediction]] | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """``reasons``, ``last_contact`` and ``facts`` for prediction rows or records."""
    if not rows:
        return {}
    keys = {key_of(row) for row in rows}
    today = datetime.now(LOCAL_TZ).date()
    medians = class_medians(session, rows)
    history = contact_history(session, keys)
    if series is None:
        series = scored_series(session, keys)
    if due is None:
        due = {}
        for batch in batches({key[2] for key in keys}):
            due.update(_due_follow_ups(session, user_id, today, MLPrediction.student_key.in_(batch)))

    def due_reason(key: tuple[str, str, str]) -> str | None:
        if key not in due:
            return None
        day = due[key][0]
        if day == today:
            return f"Đến hạn theo dõi hôm nay (hẹn {day:%d/%m/%Y})"
        return f"Quá hạn theo dõi {(today - day).days} ngày (hẹn {day:%d/%m/%Y})"

    result = {}
    for row in rows:
        key = key_of(row)
        middle = medians[(row.code_module, row.code_presentation, row.cutoff_day)]
        records = history.get(key, [])
        result[key] = {
            "reasons": reasons_of(
                row, middle, records, due_reason=due_reason(key),
                rising=trend_of(series.get(key, []))[0] == "rising", window_days=window_days,
            ),
            "last_contact": last_contact(records),
            "facts": facts_of(row, middle),
        }
    return result


def _suppressed(now: datetime, today: date, contacted_days: int, no_response_days: int) -> Any:
    """True when the student's latest intervention (any advisor) keeps them off the list."""
    latest, newer = aliased(Intervention), aliased(Intervention)
    superseded = exists().where(
        newer.code_module == latest.code_module,
        newer.code_presentation == latest.code_presentation,
        newer.student_key == latest.student_key,
        or_(
            newer.created_at > latest.created_at,
            and_(newer.created_at == latest.created_at,
                 newer.intervention_id > latest.intervention_id),
        ),
    ).correlate(latest)
    return exists().where(
        latest.code_module == MLPrediction.code_module,
        latest.code_presentation == MLPrediction.code_presentation,
        latest.student_key == MLPrediction.student_key,
        ~superseded,
        or_(
            and_(latest.status.in_(("contacted", "closed")),
                 latest.contacted_at.is_not(None),
                 latest.contacted_at > now - timedelta(days=contacted_days)),
            and_(latest.status == "no_response",
                 latest.status_changed_at > now - timedelta(days=no_response_days)),
            and_(latest.status != "closed",
                 latest.follow_up_date.is_not(None),
                 latest.follow_up_date > today),
        ),
    ).correlate(MLPrediction)


# --- Coverage table suppression ---
#
# The coverage numbers form one table per field: advisor x module cells, their
# advisor and module margins and a grand total. Every view (unfiltered, filtered by
# module, JSON, CSV) is a slice of ONE published table, so combining views never
# reveals more than the table itself.

COUNT_FIELDS = ("students", "needing_contact", "not_yet_contacted", "needs_review",
                "follow_ups_overdue", "contacted_last_7d", "open_cases")
OUTCOME_CODES = ("resolved", "referred", "declined", "withdrawn", "other")
COVERAGE_FIELDS = (*COUNT_FIELDS, *(f"closed_by_outcome.{code}" for code in OUTCOME_CODES))
Entity = tuple[Any, ...]  # ("cell", advisor, module) | ("advisor", a) | ("module", m) | ("total",)
# Cost of hiding one more entry, by kind; a zero costs more than any cycle of counts.
_KIND_WEIGHT = {"cell": 1, "advisor": 4, "module": 4, "total": 16}
_ZERO_WEIGHT = 1000


def coverage_equations(advisors: list[Any], modules: list[str]) -> list[tuple[Entity, list[Entity]]]:
    """Every published sum: margin == sum of its parts."""
    equations: list[tuple[Entity, list[Entity]]] = [
        (("advisor", a), [("cell", a, m) for m in modules]) for a in advisors]
    equations += [(("module", m), [("cell", a, m) for a in advisors]) for m in modules]
    equations.append((("total",), [("advisor", a) for a in advisors]))
    equations.append((("total",), [("module", m) for m in modules]))
    return equations


def coverage_values(
    cells: dict[tuple[Any, str], dict[str, int]], advisors: list[Any], modules: list[str],
) -> dict[Entity, dict[str, int]]:
    """True counts of every cell and margin; a missing cell is a true zero."""
    values: dict[Entity, dict[str, int]] = {}
    for a in advisors:
        for m in modules:
            values[("cell", a, m)] = dict(cells.get((a, m)) or dict.fromkeys(COVERAGE_FIELDS, 0))
    def add(key: Entity, parts: list[Entity]) -> None:
        values[key] = {f: sum(values[p][f] for p in parts) for f in COVERAGE_FIELDS}
    for a in advisors:
        add(("advisor", a), [("cell", a, m) for m in modules])
    for m in modules:
        add(("module", m), [("cell", a, m) for a in advisors])
    add(("total",), [("advisor", a) for a in advisors])
    return values


def _bridges(
    hidden: set[Entity], equations: list[tuple[Entity, list[Entity]]],
) -> set[Entity]:
    """Hidden entries that lie on no cycle of hidden entries.

    Every entry occurs in exactly two sums, so the table is a flow network (sums are
    nodes, entries are edges) and an entry is fixed by the published ones exactly when
    it is a bridge of the hidden edges.
    """
    ends: dict[Entity, list[int]] = {}
    for node, (margin, parts) in enumerate(equations):
        for entity in (margin, *parts):
            if entity in hidden:
                ends.setdefault(entity, []).append(node)
    links: dict[int, list[tuple[int, Entity]]] = {}
    for entity, (left, right) in ends.items():
        links.setdefault(left, []).append((right, entity))
        links.setdefault(right, []).append((left, entity))
    found: set[Entity] = set()
    seen: dict[int, int] = {}
    low: dict[int, int] = {}
    for root, first in links.items():
        if root in seen:
            continue
        seen[root] = low[root] = len(seen)
        stack: list[tuple[int, Entity | None, Any]] = [(root, None, iter(first))]
        while stack:
            node, via, rest = stack[-1]
            for other, entity in rest:
                if entity == via:
                    continue
                if other not in seen:
                    seen[other] = low[other] = len(seen)
                    stack.append((other, entity, iter(links[other])))
                    break
                low[node] = min(low[node], seen[other])
            else:
                stack.pop()
                if via is not None:
                    parent = stack[-1][0]
                    low[parent] = min(low[parent], low[node])
                    if low[node] > seen[parent]:
                        found.add(via)
    return found


def _recoverable(
    hidden: set[Entity], values: dict[Entity, int], equations: list[tuple[Entity, list[Entity]]],
) -> set[Entity]:
    """Hidden entries a reader can compute from the published ones.

    Exact subtraction (``_bridges``), plus what one sum gives away through bounds: the
    reader knows a ``<10`` entry is 1..9, any other hidden entry is 0 or at least 10,
    and no count is negative.
    """
    found = _bridges(hidden, equations)
    for margin, parts in equations:
        if margin in hidden:
            continue
        unknown = [p for p in parts if p in hidden]
        if not unknown:
            continue
        remainder = values[margin] - sum(values[p] for p in parts if p not in hidden)
        if remainder == 0:
            found.update(unknown)
            continue
        small = [p for p in unknown if 0 < values[p] < MIN_GROUP_SIZE]
        if not small:
            continue
        others, large = len(small) - 1, len(unknown) > len(small)
        possible = sum(
            1 for x in range(1, MIN_GROUP_SIZE)
            if others <= remainder - x <= others * (MIN_GROUP_SIZE - 1)
            or (large and remainder - x - others >= MIN_GROUP_SIZE))
        if possible == 1:
            found.update(small)
    return found


def _cheapest_cycle(
    broken: Entity, hidden: set[Entity], values: dict[Entity, int],
    ends: dict[Entity, list[int]], links: list[list[tuple[int, Entity]]],
) -> list[Entity]:
    """Visible entries which, once hidden, put ``broken`` on a cycle of hidden entries.

    Cells are preferred to margins and the grand total, and zeros come last, so a
    shown zero is only hidden when no other cycle exists.
    """
    start, goal = ends[broken]
    order = count()  # ties never compare paths: an advisor id may be None
    queue: list[tuple[int, int, int, int, list[Entity]]] = [(0, 0, next(order), start, [])]
    done: set[int] = set()
    while queue:
        weight, size, _, node, path = heappop(queue)
        if node == goal:
            return path
        if node in done:
            continue
        done.add(node)
        for other, entity in links[node]:
            if entity == broken or other in done:
                continue
            if entity in hidden:
                heappush(queue, (weight, size, next(order), other, path))
            else:
                extra = _KIND_WEIGHT[entity[0]] + (_ZERO_WEIGHT if values[entity] == 0 else 0)
                heappush(queue, (weight + extra, size + values[entity], next(order), other,
                                 [*path, entity]))
    return []


def _close_hidden(
    primary: set[Entity], values: dict[Entity, int], equations: list[tuple[Entity, list[Entity]]],
) -> set[Entity]:
    """``primary`` plus a small set of other entries so that nothing hidden is recoverable."""
    ends: dict[Entity, list[int]] = {}
    links: list[list[tuple[int, Entity]]] = [[] for _ in equations]
    for node, (margin, parts) in enumerate(equations):
        for entity in (margin, *parts):
            ends.setdefault(entity, []).append(node)
    for entity, (left, right) in ends.items():
        links[left].append((right, entity))
        links[right].append((left, entity))

    def cost(entity: Entity) -> tuple[int, int, str]:
        weight = _KIND_WEIGHT[entity[0]] + (_ZERO_WEIGHT if values[entity] == 0 else 0)
        return weight, values[entity], repr(entity)

    hidden = set(primary)
    while bad := _recoverable(hidden, values, equations):
        exposed = _bridges(hidden, equations)
        if exposed:
            added = _cheapest_cycle(min(exposed, key=repr), hidden, values, ends, links)
        else:  # pinned by the bounds of one sum: widen that sum
            visible = {
                e for margin, parts in equations if bad & set(parts)
                for e in (margin, *parts) if e not in hidden
            }
            added = [min(visible, key=cost)] if visible else []
        if not added:
            break
        hidden.update(added)
    for entity in sorted(hidden - primary, key=cost, reverse=True):
        if not _recoverable(hidden - {entity}, values, equations):
            hidden.discard(entity)
    return hidden


def suppress_coverage(
    cells: dict[tuple[Any, str], dict[str, int]], advisors: list[Any], modules: list[str],
) -> tuple[dict[Entity, dict[str, int]], dict[str, dict[Entity, str]]]:
    """(true values, hidden entries by field) for the one table all views are cut from.

    A count of 1..9 is hidden (``small``); 10 and above and zero are exact. Beyond
    that only the entries needed to stop subtraction are hidden (``complementary``),
    per field.
    """
    values = coverage_values(cells, advisors, modules)
    equations = coverage_equations(advisors, modules)
    hidden: dict[str, set[Entity]] = {field: set() for field in COVERAGE_FIELDS}
    for entity, row in values.items():
        for field in COVERAGE_FIELDS:
            if 0 < row[field] < MIN_GROUP_SIZE:
                hidden[field].add(entity)
    for entity, row in values.items():  # a small difference of two shown counts
        for total, parts in _COVERAGE_COMPLEMENTS:
            if entity in hidden[total] or any(entity in hidden[p] for p in parts):
                continue
            if 0 < row[total] - sum(row[p] for p in parts) < MIN_GROUP_SIZE:
                nonzero = [p for p in parts if row[p] > 0]
                if nonzero:
                    hidden[min(nonzero, key=lambda p: row[p])].add(entity)
    reasons: dict[str, dict[Entity, str]] = {}
    for field in COVERAGE_FIELDS:
        closed = _close_hidden(
            hidden[field], {e: row[field] for e, row in values.items()}, equations)
        reasons[field] = {
            e: "small" if 0 < values[e][field] < MIN_GROUP_SIZE else "complementary"
            for e in closed}
    return values, reasons


def _published_row(
    entity: Entity, values: dict[Entity, dict[str, int]], reasons: dict[str, dict[Entity, str]],
) -> dict[str, Any]:
    shown = {field: (None if entity in reasons[field] else values[entity][field])
             for field in COVERAGE_FIELDS}
    row: dict[str, Any] = {field: shown[field] for field in COUNT_FIELDS}
    row["closed_by_outcome"] = {code: shown[f"closed_by_outcome.{code}"] for code in OUTCOME_CODES}
    students = values[entity]["students"]
    row["suppressed"] = 0 < students < MIN_GROUP_SIZE
    row["suppressed_reasons"] = {
        field: reasons[field][entity] for field in COVERAGE_FIELDS if entity in reasons[field]}
    return row


def _csv_count(row: dict[str, Any], field: str) -> Any:
    if field.startswith("closed_by_outcome."):
        value = (row.get("closed_by_outcome") or {}).get(field.split(".", 1)[1])
    else:
        value = row.get(field)
    if value is not None:
        return value
    return "<10" if (row.get("suppressed_reasons") or {}).get(field) == "small" else "ẩn"


def register_insights(
    app: FastAPI, settings: BackendSettings, session_factory: sessionmaker[Session] | None
) -> None:
    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return session_factory

    # --- E4 feedback (the "feedback" route group is admin only) ---

    @app.get("/feedback/summary", tags=["admin"])
    def feedback_summary(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> dict[str, Any]:
        _require_admin(actor)
        with factory().begin() as session:
            history = session.scalars(
                select(PredictionAssessment)
                .where(*_scope(PredictionAssessment, code_module, code_presentation))
                .order_by(PredictionAssessment.assessment_id)
            ).all()
            # One opinion per advisor, student and prediction run: the latest one.
            latest = list({
                (row.advisor_id, row.code_module, row.code_presentation,
                 row.student_key, row.prediction_run_id): row
                for row in history
            }.values())
            disagreements = [row for row in reversed(latest) if row.verdict == "disagree"]
            briefs = Counter(
                event[0] for event in _brief_events(session, code_module, code_presentation)
            )
            scope = _scope(Intervention, code_module, code_presentation)
            counted = {
                name: dict(session.execute(
                    select(column, func.count()).where(*scope).group_by(column)
                ).all())
                for name, column in (("status", Intervention.status), ("channel", Intervention.channel))
            }
            with_outcome = session.scalar(
                select(func.count()).select_from(Intervention)
                .where(*scope, Intervention.outcome.is_not(None), Intervention.outcome != "")
            )
            deferrals = dict(session.execute(
                select(StudentDeferral.reason_code, func.count())
                .where(*_scope(StudentDeferral, code_module, code_presentation))
                .group_by(StudentDeferral.reason_code)
            ).all())
            manual_flags = session.scalar(select(func.count()).select_from(ManualFlag).where(
                *_scope(ManualFlag, code_module, code_presentation))) or 0
            _audit(session, actor, "feedback_summary", "feedback", None, {
                "code_module": code_module, "code_presentation": code_presentation,
            })
            return {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "deferrals": {"total": sum(deferrals.values()), "by_reason": deferrals},
                "manual_flags": {"total": manual_flags},
                "min_group_size": MIN_GROUP_SIZE,
                "assessments": {
                    "overall": _group(row.verdict for row in latest),
                    "by_module": _grouped(latest, "code_module"),
                    "by_risk_band": _grouped(latest, "risk_band"),
                    "by_module_and_risk_band": _grouped(latest, "code_module", "risk_band"),
                },
                "disagreement_reasons": {
                    "total": len(disagreements),
                    "items": [{
                        "code_module": row.code_module,
                        "risk_band": risk_band(row.risk_score, row.threshold),
                        "reason_code": row.reason_code,
                        "reason": row.reason,
                        "created_at": _iso(row.created_at),
                    } for row in disagreements[:MAX_REASONS]],
                },
                "brief_decisions": {name: briefs[name] for name in ("accept", "reject", "edit")},
                "interventions": {
                    "total": sum(counted["status"].values()),
                    "by_status": counted["status"],
                    "by_channel": counted["channel"],
                    "with_outcome": with_outcome or 0,
                },
            }

    @app.get("/feedback/export.csv", tags=["admin"], response_class=Response)
    def feedback_export(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> Response:
        _require_admin(actor)
        with factory().begin() as session:
            # Of the free text only the assessment reason is exported.
            rows: list[tuple[Any, ...]] = [(
                "Đánh giá dự đoán", _iso(r.created_at), r.code_module, r.code_presentation,
                r.student_key, r.advisor_id, RISK_BAND_LABELS[risk_band(r.risk_score, r.threshold)],
                _VALUE_LABELS[r.verdict], r.reason or "", r.reason_code or "",
            ) for r in session.scalars(
                select(PredictionAssessment)
                .where(*_scope(PredictionAssessment, code_module, code_presentation))
                .order_by(PredictionAssessment.assessment_id)
            )]
            rows += [(
                "Quyết định bản tóm tắt", _iso(at), module, presentation, student, user,
                "", _VALUE_LABELS[action], "", "",
            ) for action, at, user, module, presentation, student
                in _brief_events(session, code_module, code_presentation)]
            rows += [(
                "Liên hệ sinh viên", _iso(r.updated_at), r.code_module, r.code_presentation,
                r.student_key, r.advisor_id, "", _VALUE_LABELS[r.status], "", "",
            ) for r in session.scalars(
                select(Intervention)
                .where(*_scope(Intervention, code_module, code_presentation))
                .order_by(Intervention.intervention_id)
            )]
            if len(rows) > MAX_EXPORT_ROWS:
                raise _error(400, "EXPORT_TOO_LARGE",
                             "Danh sách quá lớn. Vui lòng lọc bớt trước khi xuất.")
            _audit(session, actor, "feedback_export", "feedback", None, {
                "code_module": code_module, "code_presentation": code_presentation,
                "returned": len(rows),
            })
        return _csv_response(render_csv(_FEEDBACK_HEADER, rows), "phan-hoi-co-van.csv")

    # --- Coverage: are the students who need contact being reached? (admin, manager) ---

    def coverage_grid(
        session: Session, code_module: str | None, code_presentation: str,
    ) -> dict[tuple[int | None, str], dict[str, int]]:
        """Counts per (advisor, module) for one presentation."""
        now = datetime.now(timezone.utc)
        today = now.astimezone(LOCAL_TZ).date()
        cells: dict[tuple[int | None, str], dict[str, int]] = {}
        predictions = session.execute(
            select(
                MLPrediction.code_module,
                MLPrediction.code_presentation,
                MLPrediction.student_key,
                MLPrediction.status,
                MLPrediction.risk_score,
                MLPrediction.threshold,
                AdvisorAssignment.advisor_id,
            )
            .outerjoin(AdvisorAssignment, and_(
                AdvisorAssignment.code_module == MLPrediction.code_module,
                AdvisorAssignment.code_presentation == MLPrediction.code_presentation,
                AdvisorAssignment.student_key == MLPrediction.student_key))
            .where(*_scope(MLPrediction, code_module, code_presentation))
        ).all()
        alerts = alert_states(session, {row.student_key for row in predictions})
        interventions = session.execute(
            select(
                Intervention.code_module,
                Intervention.code_presentation,
                Intervention.student_key,
                Intervention.contacted_at,
                Intervention.status,
                Intervention.follow_up_date,
                Intervention.outcome_code,
            ).where(*_scope(Intervention, code_module, code_presentation))
        ).all()
        by_student: dict[tuple[str, str, str], list[Any]] = {}
        for case in interventions:
            by_student.setdefault(key_of(case), []).append(case)
        for row in predictions:
            cases = by_student.get(key_of(row), [])
            needs = (row.status == "scored" and row.risk_score is not None
                     and row.threshold is not None and row.risk_score >= row.threshold)
            # An open case that was once at the threshold still needs contact (BE-20).
            alert = alerts.get(key_of(row))
            needs = needs or (alert is not None and alert.state is not None and alert.peak == 2)
            reached = any(case.contacted_at is not None for case in cases)
            recent = any(case.contacted_at is not None and
                         (case.contacted_at.replace(tzinfo=timezone.utc) if case.contacted_at.tzinfo is None
                          else case.contacted_at) >= now - timedelta(days=7) for case in cases)
            counts = cells.setdefault((row.advisor_id, row.code_module),
                                      dict.fromkeys(COVERAGE_FIELDS, 0))
            counts["students"] += 1
            counts["needing_contact"] += needs
            counts["not_yet_contacted"] += needs and not reached
            counts["contacted_last_7d"] += needs and recent
            counts["needs_review"] += row.status != "scored"
            for case in cases:
                counts["open_cases"] += case.status != "closed"
                counts["follow_ups_overdue"] += (case.status != "closed" and
                                                 case.follow_up_date is not None and
                                                 case.follow_up_date < today)
                if case.status == "closed" and case.outcome_code in OUTCOME_CODES:
                    counts[f"closed_by_outcome.{case.outcome_code}"] += 1
        return cells

    def coverage_data(
        session: Session, actor: Any, code_module: str | None, code_presentation: str | None,
    ) -> dict[str, Any]:
        try:
            presentation = resolve_presentation(
                session, actor.role, code_presentation, settings.current_presentation)
        except BoardError as error:
            raise _error(error.status, error.code, error.message) from None
        now = datetime.now(timezone.utc)
        manager = actor.role == "manager"
        # A manager always reads the whole presentation: one table is suppressed once
        # and every module view is a slice of it.
        cells = coverage_grid(session, None if manager else code_module, presentation)
        advisors = sorted({a for a, _ in cells}, key=lambda a: (a is None, a or 0))
        modules = sorted({m for _, m in cells})
        names = dict(session.execute(select(User.user_id, User.full_name).where(
            User.user_id.in_([key for key in advisors if key is not None]))).all())

        def name_of(advisor_id: int | None) -> str | None:
            return names.get(advisor_id) if advisor_id is not None else None

        if manager:
            values, reasons = suppress_coverage(cells, advisors, modules)

            def row_of(entity: Entity) -> dict[str, Any]:
                return _published_row(entity, values, reasons)

            def alive(entity: Entity) -> bool:
                return values[entity]["students"] > 0

            if code_module is None:
                total = row_of(("total",))
                module_rows = [{"code_module": m, **row_of(("module", m))} for m in modules]
                advisor_rows = [{"advisor_id": a, "advisor_name": name_of(a), **row_of(("advisor", a))}
                                for a in advisors]
            else:
                total = (row_of(("module", code_module)) if code_module in modules
                         else _published_row(("total",), coverage_values({}, [], []), {
                             field: {} for field in COVERAGE_FIELDS}))
                module_rows = ([{"code_module": code_module, **total}] if code_module in modules else [])
                advisor_rows = [{"advisor_id": a, "advisor_name": name_of(a),
                                 **row_of(("cell", a, code_module))}
                                for a in advisors
                                if code_module in modules and alive(("cell", a, code_module))]
        else:
            def raw_row(entries: list[dict[str, int]]) -> dict[str, Any]:
                flat = {f: sum(e[f] for e in entries) for f in COVERAGE_FIELDS}
                row: dict[str, Any] = {f: flat[f] for f in COUNT_FIELDS}
                row["closed_by_outcome"] = {c: flat[f"closed_by_outcome.{c}"] for c in OUTCOME_CODES}
                return row

            total = raw_row(list(cells.values()))
            module_rows = [{"code_module": m, **raw_row([v for (_, k), v in cells.items() if k == m])}
                           for m in modules]
            advisor_rows = [{"advisor_id": a, "advisor_name": name_of(a),
                             **raw_row([v for (k, _), v in cells.items() if k == a])}
                            for a in advisors]
        return {"generated_at": now.isoformat(), "today": now.astimezone(LOCAL_TZ).date().isoformat(),
                "min_group_size": MIN_GROUP_SIZE, "code_presentation": presentation,
                "totals": total, "by_module": module_rows, "by_advisor": advisor_rows}

    @app.get("/coverage/summary", tags=["admin"])
    def coverage_summary(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> dict[str, Any]:
        with factory().begin() as session:
            result = coverage_data(session, actor, code_module, code_presentation)
            _audit(session, actor, "coverage_summary", "ml_prediction", None,
                   {"code_module": code_module, "code_presentation": result["code_presentation"]})
            return result

    @app.get("/coverage/export.csv", tags=["admin"], response_class=Response)
    def coverage_export(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> Response:
        with factory().begin() as session:
            result = coverage_data(session, actor, code_module, code_presentation)
            rows = []
            for group, entries in (("total", [result["totals"]]),
                                   ("module", result["by_module"]),
                                   ("advisor", result["by_advisor"])):
                for entry in entries:
                    rows.append((group, entry.get("code_module"), entry.get("advisor_id"),
                                 entry.get("advisor_name"), entry.get("suppressed", False),
                                 *(_csv_count(entry, field) for field in COVERAGE_FIELDS)))
            _audit(session, actor, "coverage_export", "ml_prediction", None,
                   {"code_module": code_module, "code_presentation": result["code_presentation"]})
        header = ("group", "code_module", "advisor_id", "advisor_name", "suppressed",
                  *COUNT_FIELDS, *OUTCOME_CODES)
        return _csv_response(render_csv(header, rows), "coverage.csv")

    # --- F5 trajectory ---

    @app.get(STUDENT_PATH + "/trajectory", tags=["advisor"])
    def trajectory(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> dict[str, Any]:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            _prediction(session, key)
            points: list[dict[str, Any]] = [{
                "cutoff_day": row.cutoff_day,
                "week": row.cutoff_day // 7 + 1,  # course days are 0-based
                "risk_score": row.risk_score,
                "threshold": row.threshold,
                "status": row.status,
                "model_version": row.model_version,
                "scored_at": _iso(row.scored_at),
            } for row in session.scalars(
                select(MLRiskTrajectory).where(*_by_profile(MLRiskTrajectory, key), _not_future())
                .order_by(MLRiskTrajectory.cutoff_day)
            )]
            trend, delta = trend_of(scored_series(session, {key}).get(key, []))
            _audit(session, actor, "trajectory_read", "ml_prediction", student_key, _profile(*key))
        if actor.role == "advisor":
            for point in points:
                band = risk_band(point.pop("risk_score"), point.pop("threshold")) if point["status"] == "scored" else "unknown"
                point.pop("risk_score", None)
                point.pop("threshold", None)
                point.pop("model_version", None)
                point["risk_level"] = {"at_or_above_threshold": "Cao", "near_threshold": "Trung bình",
                                       "below_threshold": "Thấp", "unknown": "Cần xem xét thủ công"}[band]
            return {**_profile(*key), "points": points, "trend": trend,
                    "assessment_days": assessment_days(settings.oulad_data_dir, code_module, code_presentation)}
        return {**_profile(*key), "points": points, "trend": trend, "trend_delta": delta,
                "assessment_days": assessment_days(settings.oulad_data_dir, code_module, code_presentation)}

    # --- F6 weekly priority list ---

    @app.get("/priority-list", tags=["advisor"])
    def priority_list(
        actor: Actor,
        assigned: str | None = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> dict[str, Any]:
        assigned_to = assigned_filter(assigned, actor)
        now = datetime.now(timezone.utc)
        today = now.astimezone(LOCAL_TZ).date()
        scope = _scope(MLPrediction, code_module, code_presentation)
        if assigned_to is not None:
            scope.append(assigned_condition(assigned_to))
        term = advisor_term(actor, settings.current_presentation)
        if term is not None:
            scope.append(MLPrediction.code_presentation == term)
        contacted_days = settings.priority_contacted_suppress_days
        suppressed = _suppressed(
            now, today, contacted_days, settings.priority_no_response_suppress_days
        )
        with factory().begin() as session:
            due_follow_ups = _due_follow_ups(session, actor.user_id, today, *scope)

            query = select(MLPrediction).where(
                    MLPrediction.status == "scored", MLPrediction.risk_score.is_not(None),
                    MLPrediction.threshold.is_not(None),
                    MLPrediction.risk_score >= MLPrediction.threshold - NEAR_THRESHOLD_MARGIN,
                    ~exists(select(1).where(
                        PredictionAssessment.code_module == MLPrediction.code_module,
                        PredictionAssessment.code_presentation == MLPrediction.code_presentation,
                        PredictionAssessment.student_key == MLPrediction.student_key,
                        PredictionAssessment.prediction_run_id == MLPrediction.run_id,
                        PredictionAssessment.verdict == "disagree",
                    )),
                    ~exists(select(1).where(
                        StudentDeferral.code_module == MLPrediction.code_module,
                        StudentDeferral.code_presentation == MLPrediction.code_presentation,
                        StudentDeferral.student_key == MLPrediction.student_key,
                        StudentDeferral.prediction_run_id == MLPrediction.run_id,
                        StudentDeferral.reason_code.in_(("already_supported", "not_needed")),
                    )),
                    ~suppressed, MLPrediction.cutoff_day <= BASELINE_CUTOFF, *scope,
            )
            weekly_rows = list(session.scalars(select(MLPrediction).where(
                MLPrediction.cutoff_day > BASELINE_CUTOFF, *scope)))
            alerts = alert_states(session, {row.student_key for row in weekly_rows})
            candidates = [row for row in session.scalars(query)
                          if key_of(row) not in due_follow_ups]
            candidates += [row for row in weekly_rows
                           if row.status == "scored" and alerts[key_of(row)].state is not None
                           and key_of(row) not in due_follow_ups]
            due_rows = list(due_follow_ups.values())
            review_rows = [
                row for row in session.scalars(
                    select(MLPrediction)
                    .where(MLPrediction.status != "scored", ~suppressed, *scope)
                    .order_by(MLPrediction.code_module, MLPrediction.code_presentation,
                              MLPrediction.student_key)
                ) if key_of(row) not in due_follow_ups
            ]
            series = scored_series(
                session,
                set(due_follow_ups)
                | {key_of(row) for row in candidates}
                | {key_of(row) for row in review_rows},
            )
            trends = {key: trend_of(values)[0] for key, values in series.items()}
            def order(row: MLPrediction) -> tuple:
                alert = alerts.get(key_of(row))
                state = (1, 0, 0) if alert is None or alert.state is None else (
                    STATE_ORDER[alert.state], -alert.level, -alert.weeks_open)
                return (*state, -row.risk_score, trends.get(key_of(row)) != "rising",  # type: ignore[operator]
                        key_of(row))

            candidates.sort(key=order)

            def item(row: MLPrediction) -> dict[str, Any]:
                scored = row.status == "scored"
                result: dict[str, Any] = {
                    **_profile(*key_of(row)),
                    "status": row.status,
                    "trend": trends.get(key_of(row), "unknown"),
                }
                alert = alerts.get(key_of(row))
                if alert is not None and alert.state is not None:
                    result.update(alert_state=alert.state, weeks_open=alert.weeks_open)
                if actor.role == "advisor":
                    band = risk_band(row.risk_score, row.threshold) if scored else "unknown"
                    result["risk_level"] = {
                        "at_or_above_threshold": "Cao", "near_threshold": "Trung bình",
                        "below_threshold": "Thấp", "unknown": "Cần xem xét thủ công",
                    }[band]
                else:
                    result.update(risk_score=row.risk_score if scored else None,
                                  threshold=row.threshold)
                return result

            listed = [row for _, row in due_rows] + candidates + review_rows
            data = action_data(
                session,
                listed,
                user_id=actor.user_id,
                window_days=contacted_days,
                series=series,
                due=due_follow_ups,
            )
            keys = {key_of(row) for row in listed}
            runs = {key_of(row): row.run_id for row in listed}
            weekly = set(alerts)
            deferrals: dict[tuple[str, str, str], Any] = {}
            assessments: dict[tuple[str, str, str], Any] = {}
            if keys:
                for model, target, identifier in (
                    (StudentDeferral, deferrals, StudentDeferral.deferral_id),
                    (PredictionAssessment, assessments, PredictionAssessment.assessment_id),
                ):
                    for batch in batches(keys):
                        records = session.scalars(select(model).where(tuple_(
                            model.code_module, model.code_presentation, model.student_key,
                        ).in_(batch)).order_by(model.created_at.desc(), identifier.desc()))
                        for record in records:
                            key = key_of(record)
                            if (key in weekly or record.prediction_run_id == runs[key]) and key not in target:  # type: ignore[attr-defined]
                                target[key] = record

            def entry(row: MLPrediction) -> dict[str, Any]:
                extra = data[key_of(row)]
                deferral = deferrals.get(key_of(row))
                assessment = assessments.get(key_of(row))
                return {**item(row), "reasons": extra["reasons"],
                        "last_contact": extra["last_contact"],
                        "cutoff_day": row.cutoff_day, "scored_at": _iso(row.scored_at),
                        "last_deferral": {"reason_code": deferral.reason_code,
                                          "created_at": _iso(deferral.created_at)} if deferral else None,
                        "last_assessment": {"verdict": assessment.verdict,
                                            "created_at": _iso(assessment.created_at)} if assessment else None}

            module_items = [{
                **entry(row), "category": "follow_up_due", "follow_up_date": due.isoformat(),
            } for due, row in due_rows]
            module_items += [{
                **entry(row), "category": "not_recently_contacted", "follow_up_date": None,
            } for row in candidates]
            # One row per person (PROD-01b). The row keeps the worst actionable module's
            # fields; people without a mapping stay one row per module.
            person_of = person_of_students(session, {key[2] for key in keys})
            modules_by_person = load_modules(
                session, person_keys=set(person_of.values()), code_presentation=term
            )
            module_of: dict[tuple[str, str, str], dict[str, Any]] = {}
            for row in listed:
                module_of[key_of(row)] = module_entry(
                    row.code_module, row.code_presentation, row.student_key,
                    row.status, row.risk_score, row.threshold,
                )
            grouped: dict[Any, list[dict[str, Any]]] = {}
            for listed_item in module_items:
                student = listed_item["student_key"]
                group = person_of.get(student)
                grouped.setdefault(
                    group if group is not None else ("student", student), []
                ).append(listed_item)
            items = []
            for group, members in grouped.items():
                person = group if isinstance(group, str) else None
                modules = modules_by_person.get(person) if person is not None else None
                if not modules:
                    modules = [module_of[key_of_item] for key_of_item in {
                        (m["code_module"], m["code_presentation"], m["student_key"]) for m in members
                    }]
                primary = min(members, key=lambda m: LEVEL_RANK[
                    module_of[(m["code_module"], m["code_presentation"], m["student_key"])]["level"]
                ])
                level, flagged, total = summarize_modules(modules)
                due_dates = [m["follow_up_date"] for m in members if m["follow_up_date"]]
                items.append({
                    **primary,
                    "category": "follow_up_due" if due_dates else "not_recently_contacted",
                    "follow_up_date": min(due_dates) if due_dates else None,
                    "person_key": person,
                    "modules": modules,
                    "level": level,
                    "flagged_modules": flagged,
                    "total_modules": total,
                })
                open_states = [m for m in members if "alert_state" in m]
                if open_states:  # the person shows the most urgent state of their modules
                    urgent = min(open_states, key=lambda m: STATE_ORDER[m["alert_state"]])
                    items[-1].update(alert_state=urgent["alert_state"],
                                     weeks_open=max(m["weeks_open"] for m in open_states))
            for rank, listed_item in enumerate(items, start=1):
                listed_item["rank"] = rank
            needs_review = [
                {**entry(row), "review_reason": row.review_reason}
                for row in review_rows
            ]
            _audit(session, actor, "priority_list", "ml_prediction", None, {
                "assigned": assigned, "code_module": code_module,
                "code_presentation": code_presentation, "returned": len(items),
            })
        return {
            "generated_at": now.isoformat(),
            "today": today.isoformat(),
            "items": items,
            "follow_up_total": len(due_follow_ups),
            "needs_review": {"total": len(review_rows), "items": needs_review},
        }

    @app.get("/priority-list/export.csv", tags=["advisor"], response_class=Response)
    def export_priority_list(
        actor: Actor,
        assigned: str | None = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        limit: Annotated[int | None, Query(ge=1, le=MAX_EXPORT_ROWS)] = None,
    ) -> Response:
        result = priority_list(actor, assigned, code_module, code_presentation)
        items = result["items"]
        if limit is None and len(items) > MAX_EXPORT_ROWS:
            raise _error(400, "EXPORT_TOO_LARGE", "Danh sách quá lớn. Vui lòng lọc bớt trước khi xuất.")
        rows = ((item["person_key"], item["level"], item["category"], item["follow_up_date"])
                for item in items[:limit])
        return _csv_response(render_csv(("Mã sinh viên", "Mức độ", "Danh mục", "Ngày theo dõi"), rows),
                             "danh-sach-cong-viec.csv")
