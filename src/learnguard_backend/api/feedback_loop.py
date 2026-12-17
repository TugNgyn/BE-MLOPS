"""Advisor feedback used to evaluate the model, never to evaluate advisors.

Deferrals, manual flags, simulated final results, the observation aggregates and
the export for the offline ML report. Nothing here retrains, relabels or
re-scores, and observations are never exported to ML.
"""
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.api.advisor_workflow import (
    MAX_EXPORT_ROWS,
    STUDENT_PATH,
    Actor,
    _audit,
    _by_profile,
    _error,
    _iso,
    _now,
    _prediction,
    _profile,
    _Request,
    _require_admin,
)
from learnguard_backend.api.auth import Principal
from learnguard_backend.db.entities import (
    MAIN_BARRIERS,
    NEEDS_SUPPORT_VALUES,
    SUPPORT_TYPES,
    Intervention,
    ManualFlag,
    MLPrediction,
    PredictionAssessment,
    StudentDeferral,
    StudentOutcome,
    User,
)
from learnguard_backend.services.alert_history import BASELINE_CUTOFF
from learnguard_backend.services.outcomes import replayed_results
from learnguard_backend.settings import BackendSettings

# A module's observation counts are shown only from this many students.
MIN_GROUP_SIZE = 10
ML_EXPORT_SCHEMA = "feedback-ml-export.v1"
REPLAY_SOURCE = "oulad_replay"
OBSERVATION_FIELDS = (
    ("needs_support", NEEDS_SUPPORT_VALUES),
    ("main_barrier", MAIN_BARRIERS),
    ("support_given", SUPPORT_TYPES),
)


class DeferralCreate(_Request):
    reason_code: Literal["overloaded", "already_supported", "not_needed"]


class CoursePresentation(_Request):
    code_module: str = Field(min_length=1, max_length=8)
    code_presentation: str = Field(min_length=1, max_length=8)


class _AdvisorRecordOut(BaseModel):
    code_module: str
    code_presentation: str
    student_key: str
    advisor_id: int
    advisor_name: str
    prediction_run_id: str
    model_version: str
    risk_score: float | None
    threshold: float | None
    prediction_status: str
    created_at: str


class DeferralOut(_AdvisorRecordOut):
    deferral_id: int
    reason_code: str


class DeferralListOut(BaseModel):
    items: list[DeferralOut]
    total: int


class ManualFlagOut(_AdvisorRecordOut):
    flag_id: int


class ManualFlagListOut(BaseModel):
    items: list[ManualFlagOut]
    total: int


def _snapshot(prediction: MLPrediction) -> dict[str, Any]:
    """What the model said, kept next to a piece of feedback."""
    return {
        "prediction_run_id": prediction.run_id,
        "model_version": prediction.model_version,
        "risk_score": prediction.risk_score,
        "threshold": prediction.threshold,
        "prediction_status": prediction.status,
    }


def _stored(row: Any) -> dict[str, Any]:
    """Profile and prediction columns of a feedback row: no person, no free text."""
    return {
        **_profile(row.code_module, row.code_presentation, row.student_key),
        "prediction_run_id": row.prediction_run_id,
        "model_version": row.model_version,
        "risk_score": row.risk_score,
        "threshold": row.threshold,
    }


def _record(row: Any, advisor_name: str) -> dict[str, Any]:
    return {
        **_stored(row), "prediction_status": row.prediction_status,
        "advisor_id": row.advisor_id, "advisor_name": advisor_name,
        "created_at": _iso(row.created_at),
    }


def _deferral_out(row: StudentDeferral, advisor_name: str) -> DeferralOut:
    return DeferralOut(
        **_record(row, advisor_name), deferral_id=row.deferral_id, reason_code=row.reason_code
    )


def _flag_out(row: ManualFlag, advisor_name: str) -> ManualFlagOut:
    return ManualFlagOut(**_record(row, advisor_name), flag_id=row.flag_id)


def _advisor_response(result: BaseModel, actor: Principal, status_code: int = 200) -> Any:
    if actor.role != "advisor":
        return result
    data = result.model_dump()
    records = data.get("items", [data])
    for record in records:
        record.pop("risk_score", None)
        record.pop("threshold", None)
    return JSONResponse(data, status_code=status_code)


def _history(
    session: Session, model: Any, id_column: Any, key: tuple[str, str, str]
) -> Sequence[Any]:
    """(row, advisor name) for one student, newest first."""
    return session.execute(
        select(model, User.full_name)
        .join(User, User.user_id == model.advisor_id)
        .where(*_by_profile(model, key))
        .order_by(model.created_at.desc(), id_column.desc())
    ).all()


def _observation_counts(session: Session) -> list[dict[str, Any]]:
    """Per module, the latest value of each field per student; small groups omitted."""
    latest: dict[str, dict[tuple[str, str, str], str]] = {name: {} for name, _ in OBSERVATION_FIELDS}
    for row in session.execute(
        select(
            Intervention.code_module, Intervention.code_presentation, Intervention.student_key,
            Intervention.needs_support, Intervention.main_barrier, Intervention.support_given,
        ).order_by(Intervention.intervention_id)
    ):
        key = (row.code_module, row.code_presentation, row.student_key)
        for name, _ in OBSERVATION_FIELDS:
            value = getattr(row, name)
            if value is not None:
                latest[name][key] = value

    modules: dict[str, dict[str, Any]] = {}
    for name, allowed in OBSERVATION_FIELDS:
        by_module: dict[str, Counter[str]] = {}
        for key, value in latest[name].items():
            by_module.setdefault(key[0], Counter())[value] += 1
        for module, counts in by_module.items():
            students = sum(counts.values())
            if students >= MIN_GROUP_SIZE:
                # The published student total makes even a hidden zero
                # recoverable if the other categories are shown.
                published_students: int | None = students
                hidden = {value for value in allowed if counts[value] < MIN_GROUP_SIZE}
                if hidden:
                    small_count = len(hidden)
                    candidates = [value for value in allowed if value not in hidden]
                    if candidates:
                        complement = min(candidates, key=lambda value: counts[value])
                        hidden.add(complement)
                        concealed_sum = sum(counts[value] for value in hidden)
                        visible = [counts[value] for value in candidates if value != complement]
                        upper_complement = min(visible) if visible else concealed_sum
                        lower_small = max(0, concealed_sum - upper_complement)
                        upper_small = min(9 * small_count, concealed_sum - MIN_GROUP_SIZE)
                        if lower_small >= upper_small or upper_small == 0:
                            published_students = None
                    elif students == 9 * small_count:
                        published_students = None
                fields = modules.setdefault(module, {field: None for field, _ in OBSERVATION_FIELDS})
                fields[name] = {
                    "students": published_students,
                    "counts": {value: None if value in hidden else counts[value] for value in allowed},
                }
    return [{"code_module": module, **modules[module]} for module in sorted(modules)]


def _ml_records(
    session: Session, code_module: str | None, code_presentation: str | None
) -> dict[str, list[dict[str, Any]]]:
    def rows(model: Any, *order: Any) -> Sequence[Any]:
        conditions = [
            column == value for column, value in (
                (model.code_module, code_module),
                (model.code_presentation, code_presentation),
            ) if value is not None
        ]
        return session.scalars(select(model).where(*conditions).order_by(*order)).all()

    # One opinion per advisor, student and prediction run: the latest one.
    latest = {
        (row.advisor_id, row.code_module, row.code_presentation, row.student_key,
         row.prediction_run_id): row
        for row in rows(PredictionAssessment, PredictionAssessment.assessment_id)
    }
    contacted = {
        (row.code_module, row.code_presentation, row.student_key)
        for row in rows(Intervention, Intervention.intervention_id)
        if row.contacted_at is not None
    }
    return {
        "assessments": [{
            **_stored(row), "verdict": row.verdict, "reason_code": row.reason_code,
            "created_at": _iso(row.created_at),
        } for row in sorted(latest.values(), key=lambda item: item.assessment_id)],
        "deferrals": [{
            **_stored(row), "prediction_status": row.prediction_status,
            "reason_code": row.reason_code, "created_at": _iso(row.created_at),
        } for row in rows(StudentDeferral, StudentDeferral.deferral_id)],
        "manual_flags": [{
            **_stored(row), "prediction_status": row.prediction_status,
            "created_at": _iso(row.created_at),
        } for row in rows(ManualFlag, ManualFlag.flag_id)],
        "outcomes": [{
            **_stored(row), "prediction_status": row.prediction_status,
            "final_result": row.final_result, "source": row.source, "simulated": row.simulated,
            "contacted": (row.code_module, row.code_presentation, row.student_key) in contacted,
        } for row in rows(StudentOutcome, StudentOutcome.code_module,
                          StudentOutcome.code_presentation, StudentOutcome.student_key)],
    }


def register_feedback_loop(
    app: FastAPI, settings: BackendSettings, session_factory: sessionmaker[Session] | None
) -> None:
    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return session_factory

    # --- "Not handled" ---

    @app.post(STUDENT_PATH + "/deferrals", response_model=DeferralOut,
              status_code=201, tags=["advisor"])
    def create_deferral(
        code_module: str, code_presentation: str, student_key: str,
        body: DeferralCreate, actor: Actor,
    ) -> DeferralOut:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            row = StudentDeferral(
                **_profile(*key), **_snapshot(_prediction(session, key)),
                advisor_id=actor.user_id, reason_code=body.reason_code, created_at=_now(),
            )
            session.add(row)
            session.flush()
            _audit(session, actor, "deferral_create", "deferral", str(row.deferral_id), {
                **_profile(*key), "reason_code": row.reason_code,
            })
            return _advisor_response(_deferral_out(row, actor.display_name), actor, 201)

    @app.get(STUDENT_PATH + "/deferrals", response_model=DeferralListOut, tags=["advisor"])
    def list_deferrals(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> DeferralListOut:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            _prediction(session, key)
            items = [_deferral_out(row, name) for row, name in
                     _history(session, StudentDeferral, StudentDeferral.deferral_id, key)]
            _audit(session, actor, "deferral_list", "deferral", None,
                   {**_profile(*key), "returned": len(items)})
        return _advisor_response(DeferralListOut(items=items, total=len(items)), actor)

    # --- Students the model did not flag ---

    @app.post(STUDENT_PATH + "/manual-flags", response_model=ManualFlagOut,
              status_code=201, tags=["advisor"])
    def create_manual_flag(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> ManualFlagOut:
        key = (code_module, code_presentation, student_key)
        exists = _error(409, "MANUAL_FLAG_EXISTS", "Bạn đã thêm sinh viên này.")
        try:
            with factory().begin() as session:
                prediction = _prediction(session, key)
                if (prediction.status == "scored" and prediction.risk_score is not None
                        and prediction.threshold is not None
                        and prediction.risk_score >= prediction.threshold):
                    raise _error(409, "STUDENT_ALREADY_FLAGGED",
                                 "Mô hình đã đưa sinh viên này vào danh sách.")
                if session.scalar(select(ManualFlag.flag_id).where(
                    *_by_profile(ManualFlag, key), ManualFlag.advisor_id == actor.user_id,
                    # A weekly re-score keeps the advisor's flag (BE-20).
                    *([] if prediction.cutoff_day > BASELINE_CUTOFF
                      else [ManualFlag.prediction_run_id == prediction.run_id]),
                ).limit(1)) is not None:
                    raise exists
                row = ManualFlag(
                    **_profile(*key), **_snapshot(prediction),
                    advisor_id=actor.user_id, created_at=_now(),
                )
                session.add(row)
                session.flush()
                _audit(session, actor, "manual_flag_create", "manual_flag", str(row.flag_id), {
                    **_profile(*key), "run_id": row.prediction_run_id,
                })
                return _advisor_response(_flag_out(row, actor.display_name), actor, 201)
        except IntegrityError as exc:
            raise exists from exc

    @app.get(STUDENT_PATH + "/manual-flags", response_model=ManualFlagListOut, tags=["advisor"])
    def list_manual_flags(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> ManualFlagListOut:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            _prediction(session, key)
            items = [_flag_out(row, name) for row, name in
                     _history(session, ManualFlag, ManualFlag.flag_id, key)]
            _audit(session, actor, "manual_flag_list", "manual_flag", None,
                   {**_profile(*key), "returned": len(items)})
        return _advisor_response(ManualFlagListOut(items=items, total=len(items)), actor)

    # --- Final results (simulated by replaying OULAD) ---

    @app.post("/outcomes/replay", tags=["admin"])
    def replay_outcomes(body: CoursePresentation, actor: Actor) -> dict[str, Any]:
        _require_admin(actor)
        if not settings.oulad_data_dir:
            raise HTTPException(503, detail="oulad_data_not_configured (set OULAD_DATA_DIR)")
        try:
            results = replayed_results(
                Path(settings.oulad_data_dir), body.code_module, body.code_presentation
            )
        except (OSError, ValueError) as exc:
            raise HTTPException(
                503, detail="oulad_data_not_configured (studentInfo.csv unreadable)"
            ) from exc
        try:
            counts = _store_outcomes(factory(), actor, body, results)
        except IntegrityError as exc:
            raise _error(409, "OUTCOME_CONFLICT", "Kết quả vừa thay đổi. Vui lòng thử lại.") from exc
        return {**body.model_dump(), "source": REPLAY_SOURCE, "simulated": True, **counts}

    # --- Observation aggregates (admin and manager) ---

    @app.get("/observations/summary", tags=["admin"])
    def observation_summary(actor: Actor) -> dict[str, Any]:
        with factory().begin() as session:
            by_module = _observation_counts(session)
            _audit(session, actor, "observation_summary", "intervention", None, {})
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "min_group_size": MIN_GROUP_SIZE,
            "by_module": by_module,
        }

    # --- Export for the offline ML report (the "feedback" group is admin only) ---

    @app.get("/feedback/ml-export", tags=["admin"])
    def ml_export(
        actor: Actor, response: Response,
        code_module: str | None = None, code_presentation: str | None = None,
    ) -> dict[str, Any]:
        _require_admin(actor)
        with factory().begin() as session:
            records = _ml_records(session, code_module, code_presentation)
            returned = {name: len(items) for name, items in records.items()}
            if sum(returned.values()) > MAX_EXPORT_ROWS:
                raise _error(400, "EXPORT_TOO_LARGE",
                             "Danh sách quá lớn. Vui lòng lọc bớt trước khi xuất.")
            _audit(session, actor, "feedback_ml_export", "feedback", None, {
                "code_module": code_module, "code_presentation": code_presentation,
                "returned": returned,
            })
        response.headers["Cache-Control"] = "no-store"
        return {
            "schema_version": ML_EXPORT_SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **records,
        }


def _store_outcomes(
    factory: sessionmaker[Session], actor: Principal, body: CoursePresentation,
    results: dict[str, str],
) -> dict[str, int]:
    """Insert or correct the results of students that have a prediction."""
    created = updated = without_result = 0
    with factory.begin() as session:
        predictions = session.scalars(select(MLPrediction).where(
            MLPrediction.code_module == body.code_module,
            MLPrediction.code_presentation == body.code_presentation,
        )).all()
        stored = {
            row.student_key: row for row in session.scalars(select(StudentOutcome).where(
                StudentOutcome.code_module == body.code_module,
                StudentOutcome.code_presentation == body.code_presentation,
            ))
        }
        now = _now()
        for prediction in predictions:
            result = results.get(prediction.student_key)
            row = stored.get(prediction.student_key)
            if result is None:
                without_result += 1
            elif row is None:
                created += 1
                session.add(StudentOutcome(
                    **_profile(body.code_module, body.code_presentation, prediction.student_key),
                    **_snapshot(prediction), final_result=result, source=REPLAY_SOURCE,
                    simulated=True, imported_by=actor.user_id, imported_at=now,
                ))
            elif row.final_result != result:
                updated += 1
                row.final_result, row.imported_by, row.imported_at = result, actor.user_id, now
        counts = {"created": created, "updated": updated, "without_result": without_result}
        _audit(session, actor, "outcome_replay", "outcome", None, {**body.model_dump(), **counts})
    return counts
