"""Advisor workflow routes: assignments, interventions, follow-ups, assessments, CSV export.

Every read of student data and every write is audited; audit payloads never
contain the free text an advisor typed. Assignments organise work only and do
not restrict access.
"""
from datetime import date, datetime, timedelta, timezone
from typing import Annotated, Any, Literal, cast

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import exists, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.api.auth import Principal, auth_error, request_principal
from learnguard_backend.api.authorization import advisor_scope, advisor_term
from learnguard_backend.db.entities import (
    AdvisorAssignment,
    AssignmentSettings,
    AuditLog,
    Intervention,
    MLPrediction,
    PredictionAssessment,
    StudentPerson,
    User,
)
from learnguard_backend.db.repository import (
    SQLMLPredictionRepository,
    assigned_condition,
)
from learnguard_backend.services.auto_assignment import (
    lock_assignments,
    max_students,
    unassigned_count,
)
from learnguard_backend.services.csv_export import render_csv
from learnguard_backend.services.person_work import person_of_students
from learnguard_backend.services.work_board import on_intervention_saved, read_clock

Actor = Annotated[Principal, Depends(request_principal)]
Channel = Literal["email", "phone", "in_person", "online_meeting", "other"]
InterventionStatus = Literal["planned", "contacted", "no_response", "closed"]
InterventionSource = Literal["list", "manual"]
OutcomeCode = Literal["resolved", "referred", "declined", "withdrawn", "other"]
Verdict = Literal["agree", "disagree"]
DisagreeReason = Literal[
    "not_at_risk", "valid_circumstance", "data_incomplete", "already_supported", "other"
]
NeedsSupport = Literal["yes", "no", "unclear"]
MainBarrier = Literal[
    "work", "course_difficulty", "technical", "motivation", "health_family", "other"
]
SupportType = Literal["reminder", "study_guidance", "extension", "referral"]

MAX_ASSIGNMENT_BATCH = 500
MAX_EXPORT_ROWS = 50_000
# Follow-up dates are calendar days for advisors in Vietnam (no DST).
LOCAL_TZ = timezone(timedelta(hours=7))
STUDENT_PATH = "/predictions/{code_module}/{code_presentation}/{student_key}"

_STATUS_LABELS = {
    "scored": "Đã chấm điểm",
    "insufficient_data": "Thiếu dữ liệu",
    "manual_review": "Cần xem xét thủ công",
    "no_prediction": "Chưa có dự đoán",
}
_REVIEW_LABELS = {
    "insufficient_data": "Thiếu dữ liệu",
    "high_uncertainty": "Độ bất định cao",
    "no_prediction": "Chưa có dự đoán",
}
_VERDICT_LABELS = {"agree": "Đồng ý", "disagree": "Không đồng ý"}
_QUEUE_HEADER = (
    "Mã học phần", "Đợt học", "Mã sinh viên", "Trạng thái", "Điểm rủi ro", "Ngưỡng",
    "Độ bất định", "Dự đoán", "Lý do cần xem lại", "Phiên bản mô hình",
    "Thời điểm chấm điểm", "Cố vấn phụ trách",
)
_ADVISOR_QUEUE_HEADER = (
    "Mã học phần", "Đợt học", "Mã sinh viên", "Trạng thái",
    "Lý do cần xem lại", "Thời điểm chấm điểm", "Cố vấn phụ trách",
)
_ASSESSMENT_HEADER = (
    "Mã đánh giá", "Mã học phần", "Đợt học", "Mã sinh viên", "Cố vấn", "Đánh giá", "Lý do",
    "Điểm rủi ro khi đánh giá", "Phiên bản mô hình", "Lần chạy dự đoán", "Thời điểm đánh giá",
    "Mã lý do",
)


# --- Request / response models ------------------------------------------------


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class StudentRef(_Request):
    code_module: str = Field(min_length=1, max_length=8)
    code_presentation: str = Field(min_length=1, max_length=8)
    student_key: str = Field(min_length=1, max_length=16)

    def key(self) -> tuple[str, str, str]:
        return (self.code_module, self.code_presentation, self.student_key)


class AssignRequest(_Request):
    advisor_id: int = Field(gt=0, lt=2**63)
    students: list[StudentRef] = Field(min_length=1, max_length=MAX_ASSIGNMENT_BATCH)


class AssignmentSettingsRequest(_Request):
    max_students_per_advisor: int = Field(ge=1, le=1000)


class AssignmentSettingsOut(BaseModel):
    max_students_per_advisor: int
    unassigned_count: int


class UnassignRequest(_Request):
    students: list[StudentRef] = Field(min_length=1, max_length=MAX_ASSIGNMENT_BATCH)


class AssignResult(BaseModel):
    advisor_id: int
    assigned: int


class UnassignResult(BaseModel):
    removed: int


class AdvisorOut(BaseModel):
    user_id: int
    full_name: str
    email: str


class AdvisorListOut(BaseModel):
    items: list[AdvisorOut]


class AssignmentOut(BaseModel):
    code_module: str
    code_presentation: str
    student_key: str
    person_key: str | None = None
    advisor_id: int
    advisor_name: str
    assigned_by: int
    assigned_at: str


class AssignmentListOut(BaseModel):
    items: list[AssignmentOut]
    total: int
    limit: int
    offset: int


class UnassignedListOut(BaseModel):
    items: list[StudentRef]
    total: int
    limit: int
    offset: int


class InterventionCreate(_Request):
    source: InterventionSource = "list"
    channel: Channel
    status: InterventionStatus
    note: str | None = Field(default=None, max_length=2000)
    outcome: str | None = Field(default=None, max_length=2000)
    outcome_code: OutcomeCode | None = None
    follow_up_date: date | None = None
    needs_support: NeedsSupport | None = None
    main_barrier: MainBarrier | None = None
    support_given: SupportType | None = None


class InterventionUpdate(_Request):
    channel: Channel | None = None
    status: InterventionStatus | None = None
    note: str | None = Field(default=None, max_length=2000)
    outcome: str | None = Field(default=None, max_length=2000)
    outcome_code: OutcomeCode | None = None
    follow_up_date: date | None = None
    needs_support: NeedsSupport | None = None
    main_barrier: MainBarrier | None = None
    support_given: SupportType | None = None

    @model_validator(mode="after")
    def _check(self) -> "InterventionUpdate":
        if not self.model_fields_set:
            raise ValueError("Cần ít nhất một trường để cập nhật.")
        for name in ("channel", "status"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"Trường {name} không được để trống.")
        return self


class InterventionOut(BaseModel):
    source: InterventionSource
    intervention_id: int
    code_module: str
    code_presentation: str
    student_key: str
    advisor_id: int
    owner_id: int
    advisor_name: str
    channel: str
    note: str | None
    status: str
    outcome: str | None
    outcome_code: str | None
    follow_up_date: date | None
    contacted_at: str | None
    created_at: str
    updated_at: str
    needs_support: str | None
    main_barrier: str | None
    support_given: str | None


class InterventionListOut(BaseModel):
    items: list[InterventionOut]
    total: int


class FollowUpOut(InterventionOut):
    due_state: Literal["overdue", "due_today", "upcoming"]
    person_key: str | None = None


class FollowUpListOut(BaseModel):
    items: list[FollowUpOut]
    total: int
    overdue: int
    due_today: int
    today: date


class AssessmentCreate(_Request):
    verdict: Verdict
    reason_code: DisagreeReason | None = None
    reason: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _check(self) -> "AssessmentCreate":
        if self.verdict == "agree":
            if self.reason_code is not None:
                raise ValueError("Mã lý do chỉ dùng khi không đồng ý.")
        elif self.reason_code is None:
            raise ValueError("Cần chọn lý do khi không đồng ý.")
        elif self.reason_code == "other" and not self.reason:
            raise ValueError("Cần ghi rõ lý do khi chọn lý do khác.")
        return self


class AssessmentOut(BaseModel):
    assessment_id: int
    code_module: str
    code_presentation: str
    student_key: str
    advisor_id: int
    advisor_name: str
    verdict: str
    reason_code: str | None
    reason: str | None
    prediction_run_id: str
    model_version: str
    risk_score: float | None
    created_at: str


class AssessmentListOut(BaseModel):
    items: list[AssessmentOut]
    total: int


# --- Helpers ------------------------------------------------------------------


def _iso(value: datetime) -> str:
    # SQLite (tests) drops the timezone; stored values are always UTC.
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})


def _require_admin(actor: Principal) -> None:
    if actor.role != "admin":
        raise auth_error(403, "FORBIDDEN", "Chỉ quản trị viên được thực hiện thao tác này.")


def _audit(
    session: Session, actor: Principal, action: str, entity: str,
    entity_id: str | None, payload: dict[str, Any],
) -> None:
    session.add(AuditLog(
        user_id=actor.user_id, action=action, entity=entity, entity_id=entity_id,
        payload={**payload, "actor_email": actor.email},
    ))


def _profile(code_module: str, code_presentation: str, student_key: str) -> dict[str, str]:
    return {
        "code_module": code_module,
        "code_presentation": code_presentation,
        "student_key": student_key,
    }


def _prediction(session: Session, key: tuple[str, str, str]) -> MLPrediction:
    row = session.get(MLPrediction, key)
    if row is None:
        raise _error(404, "PREDICTION_NOT_FOUND", "Không tìm thấy dự đoán của sinh viên.")
    return row


def _by_profile(model: Any, key: tuple[str, str, str]) -> tuple[Any, Any, Any]:
    return (
        model.code_module == key[0],
        model.code_presentation == key[1],
        model.student_key == key[2],
    )


def _intervention_out(row: Intervention, advisor_name: str) -> InterventionOut:
    return InterventionOut(
        source=cast(InterventionSource, row.source),
        intervention_id=row.intervention_id, code_module=row.code_module,
        code_presentation=row.code_presentation, student_key=row.student_key,
        advisor_id=row.advisor_id, owner_id=row.owner_id or row.advisor_id,
        advisor_name=advisor_name, channel=row.channel,
        note=row.note, status=row.status, outcome=row.outcome, outcome_code=row.outcome_code,
        follow_up_date=row.follow_up_date,
        contacted_at=_iso(row.contacted_at) if row.contacted_at else None,
        created_at=_iso(row.created_at),
        updated_at=_iso(row.updated_at),
        needs_support=row.needs_support, main_barrier=row.main_barrier,
        support_given=row.support_given,
    )


def _assessment_out(row: PredictionAssessment, advisor_name: str) -> AssessmentOut:
    return AssessmentOut(
        assessment_id=row.assessment_id, code_module=row.code_module,
        code_presentation=row.code_presentation, student_key=row.student_key,
        advisor_id=row.advisor_id, advisor_name=advisor_name, verdict=row.verdict,
        reason_code=row.reason_code, reason=row.reason, prediction_run_id=row.prediction_run_id,
        model_version=row.model_version, risk_score=row.risk_score,
        created_at=_iso(row.created_at),
    )


def _csv_response(content: bytes, filename: str) -> Response:
    return Response(
        content,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


def assigned_filter(assigned: str | None, actor: Principal) -> int | None:
    """Translate the ``assigned`` query value into an advisor id."""
    if assigned is not None and assigned != "me":
        raise _error(400, "INVALID_ASSIGNED_FILTER", "Bộ lọc assigned chỉ nhận giá trị 'me'.")
    return actor.user_id if assigned == "me" else advisor_scope(actor)


# --- Routes -------------------------------------------------------------------


def register_advisor_workflow(
    app: FastAPI, session_factory: sessionmaker[Session] | None, current_presentation: str,
    demo_clock: bool = False,
) -> None:
    """Register before the app's ``/predictions/{...}`` routes are matched."""

    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return session_factory

    @app.get("/admin/assignment-settings", response_model=AssignmentSettingsOut, tags=["admin"])
    def get_assignment_settings(actor: Actor) -> AssignmentSettingsOut:
        _require_admin(actor)
        with factory()() as session:
            return AssignmentSettingsOut(max_students_per_advisor=max_students(session),
                                         unassigned_count=unassigned_count(session, current_presentation))

    @app.put("/admin/assignment-settings", response_model=AssignmentSettingsOut, tags=["admin"])
    def put_assignment_settings(body: AssignmentSettingsRequest, actor: Actor) -> AssignmentSettingsOut:
        _require_admin(actor)
        with factory().begin() as session:
            lock_assignments(session)
            setting = session.get(AssignmentSettings, 1)
            if setting is None:
                setting = AssignmentSettings(id=1, max_students_per_advisor=body.max_students_per_advisor)
                session.add(setting)
            else:
                setting.max_students_per_advisor = body.max_students_per_advisor
            _audit(session, actor, "assignment_settings_update", "assignment_settings", "1",
                   {"max_students_per_advisor": body.max_students_per_advisor})
            return AssignmentSettingsOut(max_students_per_advisor=body.max_students_per_advisor,
                                         unassigned_count=unassigned_count(session, current_presentation))

    # --- A1 assignments ---

    @app.get("/assignments/unassigned", response_model=UnassignedListOut, tags=["admin"])
    def unassigned(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> UnassignedListOut:
        _require_admin(actor)
        conditions = [~exists().where(
            AdvisorAssignment.code_module == MLPrediction.code_module,
            AdvisorAssignment.code_presentation == MLPrediction.code_presentation,
            AdvisorAssignment.student_key == MLPrediction.student_key,
        )]
        if code_module is not None:
            conditions.append(MLPrediction.code_module == code_module)
        if code_presentation is not None:
            conditions.append(MLPrediction.code_presentation == code_presentation)
        with factory().begin() as session:
            total = session.scalar(select(func.count()).select_from(MLPrediction).where(*conditions)) or 0
            rows = session.execute(select(MLPrediction.code_module, MLPrediction.code_presentation,
                                          MLPrediction.student_key).where(*conditions).order_by(
                MLPrediction.code_module, MLPrediction.code_presentation, MLPrediction.student_key
            ).limit(limit).offset(offset)).all()
            _audit(session, actor, "unassigned_list", "assignment", None,
                   {"code_module": code_module, "code_presentation": code_presentation, "returned": len(rows)})
            return UnassignedListOut(items=[StudentRef(code_module=m, code_presentation=p, student_key=k)
                                            for m, p, k in rows], total=total, limit=limit, offset=offset)

    @app.get("/assignments/advisors", response_model=AdvisorListOut, tags=["admin"])
    def list_advisors(actor: Actor) -> AdvisorListOut:
        _require_admin(actor)
        with factory()() as session:
            users = session.scalars(
                select(User).where(User.role == "advisor", User.active.is_(True))
                .order_by(User.user_id)
            )
            return AdvisorListOut(items=[
                AdvisorOut(user_id=u.user_id, full_name=u.full_name, email=u.email) for u in users
            ])

    @app.put("/assignments", response_model=AssignResult, tags=["admin"])
    def assign(body: AssignRequest, actor: Actor) -> AssignResult:
        _require_admin(actor)
        students = {student.key(): student for student in body.students}
        try:
            with factory().begin() as session:
                advisor = session.get(User, body.advisor_id)
                if advisor is None or advisor.role != "advisor" or not advisor.active:
                    raise _error(404, "ADVISOR_NOT_FOUND", "Không tìm thấy cố vấn đang hoạt động.")
                lock_assignments(session)
                for key in list(students):
                    _prediction(session, key)
                    mapping = session.get(StudentPerson, key[2])
                    if mapping is not None:
                        related = session.execute(select(
                            MLPrediction.code_module, MLPrediction.code_presentation,
                            MLPrediction.student_key,
                        ).join(StudentPerson, StudentPerson.student_key == MLPrediction.student_key)
                            .where(StudentPerson.person_key == mapping.person_key)).all()
                        existing = session.execute(select(
                            AdvisorAssignment.code_module, AdvisorAssignment.code_presentation,
                            AdvisorAssignment.student_key,
                        ).join(StudentPerson, StudentPerson.student_key == AdvisorAssignment.student_key)
                            .where(StudentPerson.person_key == mapping.person_key)).all()
                        for module, presentation, student_key in [*related, *existing]:
                            ref = StudentRef(code_module=module, code_presentation=presentation,
                                             student_key=student_key)
                            students[ref.key()] = ref
                now = _now()
                for key, student in students.items():
                    row = session.get(AdvisorAssignment, key)
                    previous = row.advisor_id if row else None
                    if row is None:
                        row = AdvisorAssignment(**student.model_dump())
                        session.add(row)
                    row.advisor_id, row.assigned_by, row.assigned_at = body.advisor_id, actor.user_id, now
                    session.execute(update(Intervention).where(
                        *_by_profile(Intervention, key), Intervention.status != "closed",
                    ).values(owner_id=body.advisor_id))
                    _audit(session, actor, "assignment_upsert", "assignment", student.student_key, {
                        **student.model_dump(), "advisor_id": body.advisor_id,
                        "previous_advisor_id": previous,
                    })
        except IntegrityError as exc:
            raise _error(409, "ASSIGNMENT_CONFLICT", "Phân công vừa thay đổi. Vui lòng thử lại.") from exc
        return AssignResult(advisor_id=body.advisor_id, assigned=len(students))

    @app.post("/assignments/remove", response_model=UnassignResult, tags=["admin"])
    def unassign(body: UnassignRequest, actor: Actor) -> UnassignResult:
        _require_admin(actor)
        removed = 0
        with factory().begin() as session:
            for key, student in {s.key(): s for s in body.students}.items():
                row = session.get(AdvisorAssignment, key)
                if row is None:
                    continue
                _audit(session, actor, "assignment_remove", "assignment", student.student_key, {
                    **student.model_dump(), "advisor_id": row.advisor_id,
                })
                session.delete(row)
                removed += 1
        return UnassignResult(removed=removed)

    @app.get("/assignments", response_model=AssignmentListOut, tags=["advisor"])
    def list_assignments(
        actor: Actor,
        advisor_id: Annotated[int | None, Query(gt=0, lt=2**63)] = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        student_key: Annotated[str | None, Query(max_length=16)] = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> AssignmentListOut:
        # Student filters never broaden an advisor's assignment scope.
        if actor.role != "admin":
            advisor_id = actor.user_id
        conditions = [
            column == value for column, value in (
                (AdvisorAssignment.advisor_id, advisor_id),
                (AdvisorAssignment.code_module, code_module),
                (AdvisorAssignment.code_presentation, code_presentation),
                (AdvisorAssignment.student_key, student_key),
            ) if value is not None
        ]
        if (term := advisor_term(actor, current_presentation)) is not None:
            conditions.append(AdvisorAssignment.code_presentation == term)
        with factory().begin() as session:
            total = session.scalar(
                select(func.count()).select_from(AdvisorAssignment).where(*conditions)
            )
            rows = session.execute(
                select(AdvisorAssignment, User.full_name)
                .join(User, User.user_id == AdvisorAssignment.advisor_id)
                .where(*conditions)
                .order_by(AdvisorAssignment.code_module, AdvisorAssignment.code_presentation,
                          AdvisorAssignment.student_key)
                .limit(limit).offset(offset)
            ).all()
            persons = person_of_students(session, {row.student_key for row, _ in rows})
            items = [AssignmentOut(
                code_module=row.code_module, code_presentation=row.code_presentation,
                student_key=row.student_key, person_key=persons.get(row.student_key),
                advisor_id=row.advisor_id, advisor_name=name,
                assigned_by=row.assigned_by, assigned_at=_iso(row.assigned_at),
            ) for row, name in rows]
            _audit(session, actor, "assignment_list", "assignment", student_key,
                   {"advisor_id": advisor_id, "returned": len(items)})
        return AssignmentListOut(items=items, total=total or 0, limit=limit, offset=offset)

    # --- A2 interventions ---

    @app.post(STUDENT_PATH + "/interventions", response_model=InterventionOut,
              status_code=201, tags=["advisor"])
    def create_intervention(
        code_module: str, code_presentation: str, student_key: str,
        body: InterventionCreate, actor: Actor,
    ) -> InterventionOut:
        key = (code_module, code_presentation, student_key)
        if body.follow_up_date is not None and body.follow_up_date < datetime.now(LOCAL_TZ).date():
            raise HTTPException(422, detail="Ngày hẹn không được ở quá khứ.")
        if body.status == "closed" and (not body.outcome_code or
                (body.outcome_code == "other" and not body.outcome)):
            raise HTTPException(422, detail="Cần kết quả khi đóng ca.")
        with factory().begin() as session:
            _prediction(session, key)
            now = _now()
            row = Intervention(**_profile(*key), advisor_id=actor.user_id, owner_id=actor.user_id,
                               created_at=now, updated_at=now, status_changed_at=now,
                               contacted_at=now if body.status == "contacted" else None,
                               **body.model_dump())
            session.add(row)
            session.flush()
            _audit(session, actor, "intervention_create", "intervention", str(row.intervention_id), {
                **_profile(*key), "channel": row.channel, "status": row.status,
            })
            on_intervention_saved(session, actor.user_id, row.student_key, row.status,
                                  row.follow_up_date, read_clock(session, demo_clock))
            return _intervention_out(row, actor.display_name)

    @app.get(STUDENT_PATH + "/interventions", response_model=InterventionListOut, tags=["advisor"])
    def list_interventions(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> InterventionListOut:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            _prediction(session, key)
            rows = session.execute(
                select(Intervention, User.full_name)
                .join(User, User.user_id == Intervention.advisor_id)
                .where(*_by_profile(Intervention, key))
                .order_by(Intervention.created_at.desc(), Intervention.intervention_id.desc())
            ).all()
            items = [_intervention_out(row, name) for row, name in rows]
            _audit(session, actor, "intervention_list", "intervention", None,
                   {**_profile(*key), "returned": len(items)})
        return InterventionListOut(items=items, total=len(items))

    @app.put(STUDENT_PATH + "/interventions/{intervention_id}",
             response_model=InterventionOut, tags=["advisor"])
    def update_intervention(
        code_module: str, code_presentation: str, student_key: str,
        intervention_id: int, body: InterventionUpdate, actor: Actor,
    ) -> InterventionOut:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            row = session.scalar(select(Intervention).where(
                Intervention.intervention_id == intervention_id,
                *_by_profile(Intervention, key),
            ).with_for_update())
            if row is None:
                raise _error(404, "INTERVENTION_NOT_FOUND", "Không tìm thấy lần liên hệ.")
            if (row.owner_id or row.advisor_id) != actor.user_id and actor.role != "admin":
                raise _error(403, "INTERVENTION_OWNER_REQUIRED",
                             "Chỉ người ghi nhận hoặc quản trị viên được cập nhật.")
            if ("follow_up_date" in body.model_fields_set and body.follow_up_date is not None
                    and body.follow_up_date < datetime.now(LOCAL_TZ).date()):
                raise HTTPException(422, detail="Ngày hẹn không được ở quá khứ.")
            status = body.status if "status" in body.model_fields_set else row.status
            code = body.outcome_code if "outcome_code" in body.model_fields_set else row.outcome_code
            outcome = body.outcome if "outcome" in body.model_fields_set else row.outcome
            if status == "closed" and (not code or (code == "other" and not outcome)):
                raise HTTPException(422, detail="Cần kết quả khi đóng ca.")
            now = _now()
            if body.status is not None and body.status != row.status:
                row.status_changed_at = now
                if body.status == "contacted" and row.contacted_at is None:
                    row.contacted_at = now
            for name in body.model_fields_set:
                setattr(row, name, getattr(body, name))
            row.updated_at = now
            _audit(session, actor, "intervention_update", "intervention", str(intervention_id), {
                **_profile(*key), "fields": sorted(body.model_fields_set), "status": row.status,
            })
            session.flush()
            on_intervention_saved(session, actor.user_id, row.student_key, row.status,
                                  row.follow_up_date, read_clock(session, demo_clock))
            owner = session.get(User, row.advisor_id)
            return _intervention_out(row, owner.full_name if owner else actor.display_name)

    # --- E1 follow-ups ---

    @app.get("/follow-ups", response_model=FollowUpListOut, tags=["advisor"])
    def list_follow_ups(
        actor: Actor,
        days_ahead: Annotated[int, Query(ge=0, le=90)] = 0,
    ) -> FollowUpListOut:
        today = datetime.now(LOCAL_TZ).date()
        assigned_to = advisor_scope(actor)
        scope = [] if assigned_to is None else [assigned_condition(assigned_to, Intervention)]
        if (term := advisor_term(actor, current_presentation)) is not None:
            scope.append(Intervention.code_presentation == term)
        with factory().begin() as session:
            rows = session.scalars(select(Intervention).where(
                func.coalesce(Intervention.owner_id, Intervention.advisor_id) == actor.user_id,
                *scope,
                Intervention.status != "closed",
                Intervention.follow_up_date.is_not(None),
                Intervention.follow_up_date <= today + timedelta(days=days_ahead),
            ).order_by(Intervention.follow_up_date, Intervention.intervention_id)).all()
            author_names = dict(session.execute(select(User.user_id, User.full_name).where(
                User.user_id.in_({row.advisor_id for row in rows})
            )).all())
            persons = person_of_students(session, {row.student_key for row in rows})
            items = []
            for row in rows:
                assert row.follow_up_date is not None
                state: Literal["overdue", "due_today", "upcoming"] = "upcoming"
                if row.follow_up_date < today:
                    state = "overdue"
                elif row.follow_up_date == today:
                    state = "due_today"
                items.append(FollowUpOut(
                    **_intervention_out(row, author_names.get(row.advisor_id, "")).model_dump(), due_state=state,
                    person_key=persons.get(row.student_key),
                ))
            _audit(session, actor, "follow_up_list", "intervention", None,
                   {"days_ahead": days_ahead, "returned": len(items)})
        return FollowUpListOut(
            items=items, total=len(items), today=today,
            overdue=sum(item.due_state == "overdue" for item in items),
            due_today=sum(item.due_state == "due_today" for item in items),
        )

    # --- A3 queue export ---

    @app.get("/predictions/export.csv", tags=["advisor"], response_class=Response)
    def export_queue(
        actor: Actor,
        status: str | None = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        order_by: str = "risk_score",
        order: str | None = None,
        assigned: str | None = None,
    ) -> Response:
        assigned_to = assigned_filter(assigned, actor)
        try:
            page = SQLMLPredictionRepository(factory()).list(
                status=status, code_module=code_module, code_presentation=code_presentation,
                order_by=order or order_by, limit=MAX_EXPORT_ROWS, assigned_to=assigned_to,
                term=advisor_term(actor, current_presentation), include_payload=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if page.total > MAX_EXPORT_ROWS:
            raise _error(400, "EXPORT_TOO_LARGE", "Danh sách quá lớn. Vui lòng lọc bớt trước khi xuất.")
        student_keys = {item.student_key for item in page.items}
        with factory().begin() as session:
            advisors = (
                {
                    (code_module_, code_pres_, student_key_): name
                    for code_module_, code_pres_, student_key_, name in session.execute(
                        select(
                            AdvisorAssignment.code_module,
                            AdvisorAssignment.code_presentation,
                            AdvisorAssignment.student_key,
                            User.full_name,
                        )
                        .join(User, User.user_id == AdvisorAssignment.advisor_id)
                        .where(AdvisorAssignment.student_key.in_(student_keys))
                    )
                }
                if student_keys
                else {}
            )
            _audit(session, actor, "prediction_export", "ml_prediction", None, {
                "status": status, "code_module": code_module,
                "code_presentation": code_presentation, "assigned": assigned,
                "returned": len(page.items),
            })
        is_advisor = actor.role == "advisor"
        header = _ADVISOR_QUEUE_HEADER if is_advisor else _QUEUE_HEADER
        rows: list[tuple[Any, ...]] = []
        for item in page.items:
            key = (item.code_module, item.code_presentation, item.student_key)
            identity = (*key, _STATUS_LABELS.get(item.status, item.status))
            review = _REVIEW_LABELS.get(item.review_reason, item.review_reason) if item.review_reason else ""
            contact = (_iso(item.scored_at) if item.scored_at else None,
                       advisors.get(key, "Chưa phân công"))
            if is_advisor:
                rows.append((*identity, review, *contact))
            else:
                prediction = None
                if item.predicted_label is not None:
                    prediction = "Có nguy cơ" if item.predicted_label == 1 else "Không có nguy cơ"
                rows.append((*identity, item.risk_score, item.threshold, item.uncertainty,
                             prediction, review, item.model_version, *contact))
        return _csv_response(render_csv(header, rows), "danh-sach-sinh-vien.csv")

    # --- E3 assessments ---

    @app.post(STUDENT_PATH + "/assessments", response_model=AssessmentOut,
              status_code=201, tags=["advisor"])
    def create_assessment(
        code_module: str, code_presentation: str, student_key: str,
        body: AssessmentCreate, actor: Actor,
    ) -> AssessmentOut | JSONResponse:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            prediction = _prediction(session, key)
            row = PredictionAssessment(
                **_profile(*key), advisor_id=actor.user_id, verdict=body.verdict,
                reason_code=body.reason_code, reason=body.reason or None,
                prediction_run_id=prediction.run_id,
                model_version=prediction.model_version, risk_score=prediction.risk_score,
                threshold=prediction.threshold,
                created_at=_now(),
            )
            session.add(row)
            session.flush()
            _audit(session, actor, "assessment_create", "assessment", str(row.assessment_id), {
                **_profile(*key), "verdict": row.verdict, "run_id": row.prediction_run_id,
            })
            result = _assessment_out(row, actor.display_name)
            if actor.role == "advisor":
                data = result.model_dump(exclude={"risk_score", "model_version", "prediction_run_id"})
                return JSONResponse(data, status_code=201)
            return result

    @app.get(STUDENT_PATH + "/assessments", response_model=AssessmentListOut, tags=["advisor"])
    def list_assessments(
        code_module: str, code_presentation: str, student_key: str, actor: Actor,
    ) -> AssessmentListOut | JSONResponse:
        key = (code_module, code_presentation, student_key)
        with factory().begin() as session:
            _prediction(session, key)
            rows = session.execute(
                select(PredictionAssessment, User.full_name)
                .join(User, User.user_id == PredictionAssessment.advisor_id)
                .where(*_by_profile(PredictionAssessment, key))
                .order_by(PredictionAssessment.created_at.desc(),
                          PredictionAssessment.assessment_id.desc())
            ).all()
            items = [_assessment_out(row, name) for row, name in rows]
            _audit(session, actor, "assessment_list", "assessment", None,
                   {**_profile(*key), "returned": len(items)})
        result = AssessmentListOut(items=items, total=len(items))
        if actor.role == "advisor":
            data = result.model_dump()
            for item in data["items"]:
                for field in ("risk_score", "model_version", "prediction_run_id"):
                    item.pop(field, None)
            return JSONResponse(data)
        return result

    # "assessments" is not an advisor route group, so the middleware already
    # rejects advisors; the explicit check keeps the rule visible here.
    @app.get("/assessments/export.csv", tags=["admin"], response_class=Response)
    def export_assessments(
        actor: Actor,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> Response:
        _require_admin(actor)
        conditions = [
            column == value for column, value in (
                (PredictionAssessment.code_module, code_module),
                (PredictionAssessment.code_presentation, code_presentation),
            ) if value is not None
        ]
        with factory().begin() as session:
            records = session.execute(
                select(PredictionAssessment, User.full_name)
                .join(User, User.user_id == PredictionAssessment.advisor_id)
                .where(*conditions)
                .order_by(PredictionAssessment.assessment_id)
                .limit(MAX_EXPORT_ROWS + 1)
            ).all()
            if len(records) > MAX_EXPORT_ROWS:
                raise _error(400, "EXPORT_TOO_LARGE", "Danh sách quá lớn. Vui lòng lọc bớt trước khi xuất.")
            rows = [(
                row.assessment_id, row.code_module, row.code_presentation, row.student_key, name,
                _VERDICT_LABELS.get(row.verdict, row.verdict), row.reason or "", row.risk_score,
                row.model_version, row.prediction_run_id, _iso(row.created_at),
                row.reason_code or "",
            ) for row, name in records]
            _audit(session, actor, "assessment_export", "assessment", None, {
                "code_module": code_module, "code_presentation": code_presentation,
                "returned": len(rows),
            })
        return _csv_response(render_csv(_ASSESSMENT_HEADER, rows), "danh-gia-cua-co-van.csv")
