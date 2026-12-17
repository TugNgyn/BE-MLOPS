"""Advisor person-level list: GET /me/students and GET /me/students/{person_key}.

Scope is always the calling advisor's own assignments in the current presentation.
Responses carry no model scores, no raw student id and no intervention notes.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Path, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.api.advisor_workflow import LOCAL_TZ, Actor, _audit
from learnguard_backend.api.auth import auth_error
from learnguard_backend.db.entities import WorkItem
from learnguard_backend.services.person_work import (
    LEVEL_RANK,
    build_people,
    load_modules,
)
from learnguard_backend.services.query_batches import batches
from learnguard_backend.services.work_board import REASON_LABELS, analyse, read_clock
from learnguard_backend.settings import BackendSettings

PersonStatus = Literal["not_contacted", "planned", "contacted", "no_response", "closed"]
PersonLevel = Literal["Cao", "Trung bình", "Thấp", "Cần xem xét thủ công"]


class ModuleOut(BaseModel):
    code_module: str
    code_presentation: str
    student_key: str
    level: str
    flagged: bool


class ReasonOut(BaseModel):
    code: str
    label: str


class PersonOut(BaseModel):
    person_key: str
    modules: list[ModuleOut]
    level: str
    flagged_modules: int
    total_modules: int
    last_contact: str | None
    follow_up_date: date | None
    status: str
    reasons: list[ReasonOut] = []
    board_state: Literal["on_board"] | None = None


class PersonSummaryOut(BaseModel):
    total: int
    needs_attention: int
    not_contacted: int
    due_follow_up: int


class PersonPageOut(BaseModel):
    summary: PersonSummaryOut
    total: int
    page: int
    page_size: int
    items: list[PersonOut]


def _person_out(
    person: dict[str, Any], reasons: list[str] | None = None, on_board: bool = False,
) -> PersonOut:
    return PersonOut(
        person_key=person["person_key"],
        modules=[ModuleOut(**module) for module in person["modules"]],
        level=person["level"],
        flagged_modules=person["flagged_modules"],
        total_modules=person["total_modules"],
        last_contact=person["last_contact"],
        follow_up_date=person["follow_up_date"],
        status=person["status"],
        reasons=[ReasonOut(code=code, label=REASON_LABELS[code]) for code in reasons or []],
        board_state="on_board" if on_board else None,
    )


def _sort_key(person: dict[str, Any]) -> int:
    return LEVEL_RANK[person["level"]]


def _dedupe_modules(modules_by_person: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """One entry per (module, presentation): the worst level wins, flagged if any copy is."""
    result: dict[str, list[dict[str, Any]]] = {}
    for person, modules in modules_by_person.items():
        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for module in modules:
            key = (module["code_module"], module["code_presentation"])
            kept = merged.get(key)
            if kept is None:
                merged[key] = dict(module)
                continue
            if LEVEL_RANK[module["level"]] < LEVEL_RANK[kept["level"]]:
                kept["level"], kept["student_key"] = module["level"], module["student_key"]
            kept["flagged"] = kept["flagged"] or module["flagged"]
        result[person] = list(merged.values())
    return result


def _open_item_people(session: Session, advisor_id: int, persons: list[str]) -> set[str]:
    found: set[str] = set()
    for batch in batches(persons):
        found.update(session.scalars(select(WorkItem.person_key).where(
            WorkItem.advisor_id == advisor_id, WorkItem.person_key.in_(batch),
            WorkItem.done_kind.is_(None))))
    return found


def register_my_students(
    app: FastAPI, settings: BackendSettings, session_factory: sessionmaker[Session] | None,
) -> None:
    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return session_factory

    def decorate(session: Session, actor: Actor, people: list[dict[str, Any]]) -> list[PersonOut]:
        """Reasons and board state for these people, from the same rules as the board."""
        if not people:
            return []
        clock = read_clock(session, settings.demo_clock)
        analysis = analyse(
            session, {person["person_key"]: person["modules"] for person in people},
            clock, settings.oulad_data_dir,
        )
        on_board = _open_item_people(session, actor.user_id, [person["person_key"] for person in people])
        return [
            _person_out(person, analysis[person["person_key"]].codes, person["person_key"] in on_board)
            for person in people
        ]

    @app.get("/me/students", response_model=PersonPageOut, tags=["advisor"])
    def list_my_students(
        actor: Actor,
        search: Annotated[str | None, Query(max_length=64)] = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        status: PersonStatus | None = None,
        level: PersonLevel | None = None,
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> PersonPageOut:
        today = datetime.now(LOCAL_TZ).date()
        needle = search.strip().lower() if search and search.strip() else None
        with factory().begin() as session:
            roster = _dedupe_modules(load_modules(
                session, advisor_id=actor.user_id, code_presentation=settings.current_presentation,
            ))
            people = build_people(session, roster, today)
            summary = PersonSummaryOut(
                total=len(people),
                needs_attention=sum(person["flagged_modules"] > 0 for person in people),
                not_contacted=sum(person["status"] == "not_contacted" for person in people),
                due_follow_up=sum(person["due_follow_up"] for person in people),
            )
            matched = [
                person for person in people
                if (status is None or person["status"] == status)
                and (level is None or person["level"] == level)
                and (code_module is None or any(m["code_module"] == code_module for m in person["modules"]))
                and (needle is None or needle in person["person_key"].lower()
                     or any(needle in m["code_module"].lower() or needle in m["student_key"].lower()
                            for m in person["modules"]))
            ]
            matched.sort(key=_sort_key)
            window = matched[(page - 1) * page_size: page * page_size]
            items = decorate(session, actor, window)
            _audit(session, actor, "my_students_list", "student_person", None, {
                "code_module": code_module, "status": status, "level": level, "search_used": needle is not None,
                "page": page, "page_size": page_size, "returned": len(window),
            })
        return PersonPageOut(
            summary=summary, total=len(matched), page=page, page_size=page_size, items=items,
        )

    @app.get("/me/students/{person_key}", response_model=PersonOut, tags=["advisor"])
    def get_my_student(
        actor: Actor,
        person_key: Annotated[str, Path(min_length=16, max_length=16)],
    ) -> PersonOut:
        today = datetime.now(LOCAL_TZ).date()
        with factory().begin() as session:
            modules = _dedupe_modules(load_modules(
                session, advisor_id=actor.user_id, person_key=person_key,
                code_presentation=settings.current_presentation,
            ))
            if not modules.get(person_key):
                raise auth_error(403, "FORBIDDEN", "You do not have access to this resource.")
            person = build_people(session, modules, today)[0]
            out = decorate(session, actor, [person])[0]
            _audit(session, actor, "my_student_read", "student_person", None, {
                "modules": len(person["modules"]),
            })
        return out
