"""Advisor work board routes (docs/API_BOARD.md).

An advisor only sees and changes items of people assigned to them. Every change is
written to ``work_item_event`` and to the audit log (ids and codes, never free text).
"""

from datetime import date
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Path, Query, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.api.advisor_workflow import Actor, _audit, _csv_response, _error
from learnguard_backend.api.auth import auth_error
from learnguard_backend.services.csv_export import render_csv
from learnguard_backend.services.person_work import load_modules
from learnguard_backend.services.work_board import (
    BoardError,
    Clock,
    advance_clock,
    apply_change,
    board_view,
    create_manual_item,
    item_view,
    manager_metrics,
    owned_item,
    person_alert,
    read_clock,
    refresh_board,
    resolve_presentation,
)
from learnguard_backend.settings import BackendSettings

OpenColumn = Literal["today", "week", "backlog"]
DismissReason = Literal["already_contacted", "not_enrolled", "not_a_concern", "other"]
MAX_BULK = 100
_EXPORT_HEADER = ("Mã sinh viên", "Cột", "Ưu tiên", "Lý do", "Số ngày", "Học phần")


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModuleOut(BaseModel):
    code_module: str
    code_presentation: str
    student_key: str
    level: str
    flagged: bool


class ReasonOut(BaseModel):
    code: str
    label: str


class ItemOut(BaseModel):
    id: int
    person_key: str
    column: str
    priority: str | None
    source: str
    reasons: list[ReasonOut]
    pinned: bool
    position: int
    snoozed_until: date | None
    dismiss_reason: str | None
    done_kind: str | None
    labels: list[str]
    age_days: int
    note: str | None
    modules: list[ModuleOut]
    alert_state: str | None = None
    weeks_open: int | None = None


class BoardOut(BaseModel):
    today: date
    demo_clock: bool
    course_day: int
    columns: dict[str, list[ItemOut]]
    totals: dict[str, int]


class ItemPatch(_Body):
    column: Literal["today", "week", "backlog", "snoozed", "done"] | None = None
    position: int | None = Field(default=None, ge=0, le=10_000)
    pinned: bool | None = None
    snoozed_until: date | None = None
    dismiss_reason: DismissReason | None = None
    dismiss_note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _check(self) -> "ItemPatch":
        if not self.model_fields_set:
            raise ValueError("Cần ít nhất một trường để cập nhật.")
        _check_dismiss(self.dismiss_reason, self.dismiss_note)
        if self.dismiss_reason is not None and (
            self.column is not None or self.snoozed_until is not None
            or self.pinned is not None or self.position is not None
        ):
            raise ValueError("Bỏ qua không đi kèm thay đổi khác.")
        return self


class ItemCreate(_Body):
    person_key: str = Field(min_length=16, max_length=16)
    column: OpenColumn = "today"
    note: str | None = Field(default=None, max_length=500)


class BulkRequest(_Body):
    ids: list[int] = Field(min_length=1, max_length=MAX_BULK)
    action: Literal["move", "snooze", "dismiss"]
    column: OpenColumn | None = None
    snoozed_until: date | None = None
    dismiss_reason: DismissReason | None = None
    dismiss_note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _check(self) -> "BulkRequest":
        if self.action == "move" and self.column is None:
            raise ValueError("Cần chọn cột đích.")
        if self.action == "snooze" and self.snoozed_until is None:
            raise ValueError("Cần chọn ngày quay lại.")
        if self.action == "dismiss":
            if self.dismiss_reason is None:
                raise ValueError("Cần chọn lý do bỏ qua.")
            _check_dismiss(self.dismiss_reason, self.dismiss_note)
        return self


class BulkOut(BaseModel):
    updated: int


class DemoClockOut(BaseModel):
    enabled: bool
    today: date
    course_day: int


class AdvanceRequest(_Body):
    days: int = Field(ge=1, le=7)


class MetricsOut(BaseModel):
    new_7d: int | None
    handled_7d: int | None
    open_backlog: int | None
    median_days_to_first_contact: float | None
    dismissed_by_reason: dict[str, int | None]
    suppressed_reasons: dict[str, str] = {}
    code_presentation: str | None = None


def _check_dismiss(reason: str | None, note: str | None) -> None:
    if reason == "other" and not (note and note.strip()):
        raise ValueError("Cần ghi rõ lý do khi chọn lý do khác.")


def _http(error: BoardError) -> HTTPException:
    if error.status == 403:
        return auth_error(403, "FORBIDDEN", error.message)
    return _error(error.status, error.code, error.message)


def register_work_board(
    app: FastAPI, settings: BackendSettings, session_factory: sessionmaker[Session] | None
) -> None:
    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return session_factory

    def term_roster(
        session: Session, actor: Actor, person_key: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        # Other presentations never reach the board: a foreign person_key finds no roster (403).
        return load_modules(session, advisor_id=actor.user_id, person_key=person_key,
                            code_presentation=settings.current_presentation)

    def refreshed(session: Session, actor: Actor) -> tuple[Clock, dict[str, list[dict[str, Any]]]]:
        clock = read_clock(session, settings.demo_clock)
        roster = term_roster(session, actor)
        refresh_board(session, actor.user_id, clock, settings.oulad_data_dir, roster)
        return clock, roster

    @app.get("/me/board", response_model=BoardOut, tags=["advisor"])
    def get_board(actor: Actor) -> BoardOut:
        with factory().begin() as session:
            clock, roster = refreshed(session, actor)
            view = board_view(session, actor.user_id, clock, roster)
            _audit(session, actor, "board_read", "work_item", None, {"totals": view["totals"]})
        return BoardOut(**view)

    @app.patch("/me/board/items/{item_id}", response_model=ItemOut, tags=["advisor"])
    def patch_item(
        actor: Actor, body: ItemPatch, item_id: Annotated[int, Path(gt=0, lt=2**63)],
    ) -> ItemOut:
        try:
            with factory().begin() as session:
                clock = read_clock(session, settings.demo_clock)
                roster = term_roster(session, actor)
                item = owned_item(session, actor.user_id, item_id, roster)
                apply_change(
                    session, item, actor.user_id, clock, column=body.column, position=body.position,
                    pinned=body.pinned, snoozed_until=body.snoozed_until,
                    dismiss_reason=body.dismiss_reason, dismiss_note=body.dismiss_note,
                )
                session.flush()
                _audit(session, actor, "board_item_update", "work_item", str(item_id),
                       {"fields": sorted(body.model_fields_set)})
                return ItemOut(**item_view(item, roster[item.person_key], clock.today,
                                           person_alert(session, roster[item.person_key])))
        except BoardError as error:
            raise _http(error) from None

    @app.post("/me/board/items", response_model=ItemOut, status_code=201, tags=["advisor"])
    def create_item(actor: Actor, body: ItemCreate) -> ItemOut:
        try:
            with factory().begin() as session:
                clock = read_clock(session, settings.demo_clock)
                roster = term_roster(session, actor, body.person_key)
                if not roster.get(body.person_key):
                    raise auth_error(403, "FORBIDDEN", "You do not have access to this resource.")
                item = create_manual_item(
                    session, actor.user_id, body.person_key, roster[body.person_key], body.column,
                    body.note, clock, settings.oulad_data_dir,
                )
                _audit(session, actor, "board_item_create", "work_item", str(item.id),
                       {"column": body.column})
                return ItemOut(**item_view(item, roster[body.person_key], clock.today,
                                           person_alert(session, roster[body.person_key])))
        except BoardError as error:
            raise _http(error) from None

    @app.post("/me/board/bulk", response_model=BulkOut, tags=["advisor"])
    def bulk(actor: Actor, body: BulkRequest) -> BulkOut:
        ids = list(dict.fromkeys(body.ids))
        try:
            with factory().begin() as session:  # all or nothing
                clock = read_clock(session, settings.demo_clock)
                roster = term_roster(session, actor)
                for item_id in sorted(ids):  # fixed lock order
                    item = owned_item(session, actor.user_id, item_id, roster)
                    apply_change(
                        session, item, actor.user_id, clock,
                        column=body.column if body.action == "move" else None,
                        snoozed_until=body.snoozed_until if body.action == "snooze" else None,
                        dismiss_reason=body.dismiss_reason if body.action == "dismiss" else None,
                        dismiss_note=body.dismiss_note if body.action == "dismiss" else None,
                        bulk=True,
                    )
                _audit(session, actor, "board_bulk", "work_item", None,
                       {"action": body.action, "count": len(ids)})
        except BoardError as error:
            raise _http(error) from None
        return BulkOut(updated=len(ids))

    @app.get("/me/board/export.csv", tags=["advisor"], response_class=Response)
    def export_board(actor: Actor) -> Response:
        with factory().begin() as session:
            clock, roster = refreshed(session, actor)
            view = board_view(session, actor.user_id, clock, roster)
            rows = [
                (item["person_key"], column, item["priority"] or "",
                 "; ".join(reason["label"] for reason in item["reasons"]), item["age_days"],
                 ", ".join(module["code_module"] for module in item["modules"]))
                for column in ("today", "week") for item in view["columns"][column]
            ]
            _audit(session, actor, "board_export", "work_item", None, {"returned": len(rows)})
        return _csv_response(render_csv(_EXPORT_HEADER, rows), "bang-cong-viec.csv")

    # --- Demo clock (admin) ---

    def require_admin(actor: Actor) -> None:
        if actor.role != "admin":
            raise auth_error(403, "FORBIDDEN", "Chỉ quản trị viên được thực hiện thao tác này.")

    @app.get("/admin/demo-clock", response_model=DemoClockOut, tags=["admin"])
    def get_demo_clock(actor: Actor) -> DemoClockOut:
        require_admin(actor)
        with factory()() as session:
            clock = read_clock(session, settings.demo_clock)
        return DemoClockOut(enabled=clock.enabled, today=clock.today, course_day=clock.course_day)

    @app.post("/admin/demo-clock/advance", response_model=DemoClockOut, tags=["admin"])
    def advance_demo_clock(actor: Actor, body: AdvanceRequest) -> DemoClockOut:
        require_admin(actor)
        if not settings.demo_clock:
            raise _error(404, "DEMO_CLOCK_DISABLED", "Đồng hồ demo đang tắt.")
        with factory().begin() as session:
            advance_clock(session, body.days)
            clock = read_clock(session, True)
            _audit(session, actor, "demo_clock_advance", "demo_clock", "1",
                   {"days": body.days, "today": clock.today.isoformat()})
        return DemoClockOut(enabled=True, today=clock.today, course_day=clock.course_day)

    @app.get("/manager/board-metrics", response_model=MetricsOut, tags=["manager"])
    def board_metrics(
        actor: Actor, presentation: Annotated[str | None, Query(max_length=8)] = None,
    ) -> MetricsOut:
        try:
            with factory().begin() as session:
                clock = read_clock(session, settings.demo_clock)
                chosen = resolve_presentation(
                    session, actor.role, presentation, settings.current_presentation)
                data = manager_metrics(session, clock, chosen)
                _audit(session, actor, "board_metrics_read", "work_item", None,
                       {"code_presentation": chosen})
        except BoardError as error:
            raise _http(error) from None
        return MetricsOut(**data)
