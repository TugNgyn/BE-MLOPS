"""Endpoint permissions and advisor access to assigned student profiles.

Profile, object and list access for advisors is limited to the current presentation.
"""

import logging
from typing import Any

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exception_handlers import http_exception_handler
from sqlalchemy import Select, exists, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from learnguard_backend.api.auth import (
    PUBLIC_ROUTES,
    Principal,
    auth_error,
    request_principal,
)
from learnguard_backend.db.entities import (
    AdvisorAssignment,
    AuditLog,
    Brief,
    ChatSession,
    StudentPerson,
)

STUDENT_PATH = "/predictions/{code_module}/{code_presentation}/{student_key}"
CLASS_STATISTICS_PATH = "/predictions/{code_module}/{code_presentation}/class-statistics"
COVERAGE_ROUTE = ("GET", "/coverage/summary")
# Aggregates a manager may read. Coverage handles privacy for filtered requests.
MANAGER_AGGREGATE_ROUTES = {COVERAGE_ROUTE, ("GET", "/coverage/export.csv"), ("GET", "/observations/summary"),
                           ("GET", "/manager/board-metrics")}
IDENTITY_ROUTE = ("GET", "/auth/me")
# Version stamp (ids and dates only) for every logged-in role.
SYSTEM_INFO_ROUTE = ("GET", "/system/info")
ADVISOR_ROUTES = {
    IDENTITY_ROUTE,
    SYSTEM_INFO_ROUTE,
    ("GET", "/assignments"),
    ("GET", "/follow-ups"),
    ("GET", "/predictions"),
    ("GET", "/predictions/stats"),
    ("GET", "/predictions/export.csv"),
    ("GET", CLASS_STATISTICS_PATH),
    ("GET", "/predictions/by-student/{student_key}"),
    ("GET", "/priority-list"),
    ("GET", "/priority-list/export.csv"),
    ("GET", "/me/students"),
    ("GET", "/me/students/{person_key}"),
    ("GET", "/me/board"),
    ("GET", "/me/board/export.csv"),
    ("POST", "/me/board/items"),
    ("PATCH", "/me/board/items/{item_id}"),
    ("POST", "/me/board/bulk"),
    ("GET", STUDENT_PATH),
    ("GET", STUDENT_PATH + "/activity"),
    ("GET", STUDENT_PATH + "/trajectory"),
    ("GET", STUDENT_PATH + "/support"),
    ("POST", STUDENT_PATH + "/support"),
    ("GET", STUDENT_PATH + "/history"),
    ("GET", STUDENT_PATH + "/brief"),
    ("GET", STUDENT_PATH + "/interventions"),
    ("POST", STUDENT_PATH + "/interventions"),
    ("PUT", STUDENT_PATH + "/interventions/{intervention_id}"),
    ("GET", STUDENT_PATH + "/assessments"),
    ("POST", STUDENT_PATH + "/assessments"),
    ("GET", STUDENT_PATH + "/deferrals"),
    ("POST", STUDENT_PATH + "/deferrals"),
    ("GET", STUDENT_PATH + "/manual-flags"),
    ("POST", STUDENT_PATH + "/manual-flags"),
    ("POST", "/briefs/generate"),
    ("GET", "/briefs/{brief_id}"),
    ("PUT", "/briefs/{brief_id}"),
    ("POST", "/briefs/{brief_id}/decision"),
    ("GET", "/briefs/chat/quick-prompts"),
    ("POST", "/briefs/chat/sessions"),
    ("GET", "/briefs/chat/sessions/{session_id}"),
    ("GET", "/briefs/chat/sessions/{session_id}/messages"),
    ("POST", "/briefs/chat/sessions/{session_id}/messages"),
    ("POST", "/briefs/chat/sessions/{session_id}/suggest-update"),
    ("POST", "/briefs/chat/sessions/{session_id}/finalize-brief"),
}

PROFILE_FIELDS = ("code_module", "code_presentation", "student_key")
logger = logging.getLogger(__name__)


def _forbidden() -> HTTPException:
    return auth_error(403, "FORBIDDEN", "You do not have access to this resource.")


def advisor_scope(actor: Principal) -> int | None:
    """Return the mandatory assignment filter for an advisor's collections."""
    return actor.user_id if actor.role == "advisor" else None


def advisor_term(actor: Principal, current_presentation: str) -> str | None:
    """Return the mandatory presentation filter for an advisor's collections."""
    return current_presentation if actor.role == "advisor" else None


def _assignment_query(advisor_id: int, current_presentation: str) -> Select[Any]:
    # A past-term assignment is kept in the data but grants no profile access.
    return select(AdvisorAssignment.advisor_id).where(
        AdvisorAssignment.advisor_id == advisor_id,
        AdvisorAssignment.code_presentation == current_presentation,
    )


def _check_assignment(session: Session, query: Select[Any]) -> None:
    if session.scalar(query.limit(1)) is None:
        raise _forbidden()


def _check_object(
    session: Session, advisor_id: int, current_presentation: str, identifier: str, *, chat: bool
) -> None:
    # Use the same denial for invalid, missing and inaccessible object IDs.
    try:
        object_id = int(identifier)
    except ValueError:
        raise _forbidden() from None
    if not 0 < object_id < 2**63:
        raise _forbidden()
    if chat:
        lookup = exists().where(
            ChatSession.session_id == object_id, ChatSession.user_id == advisor_id,
            AdvisorAssignment.code_module == ChatSession.code_module,
            AdvisorAssignment.code_presentation == ChatSession.code_presentation,
            AdvisorAssignment.student_key == ChatSession.student_key,
        )
    else:
        lookup = exists().where(
            Brief.brief_id == object_id,
            AdvisorAssignment.code_module == Brief.code_module,
            AdvisorAssignment.code_presentation == Brief.code_presentation,
            AdvisorAssignment.student_key == Brief.student_key,
        )
    _check_assignment(session, _assignment_query(advisor_id, current_presentation).where(lookup))


class Authorization:
    def __init__(self, factory: sessionmaker[Session] | None, current_presentation: str) -> None:
        self.factory = factory
        self.current_presentation = current_presentation

    def _session(self) -> Session:
        if self.factory is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        return self.factory()

    def authorize(self, request: Request) -> None:
        route = (request.method, request.scope["route"].path)
        if route in PUBLIC_ROUTES:
            return

        actor = request_principal(request)
        if actor.role == "admin":
            return
        if actor.role == "manager" and route in {IDENTITY_ROUTE, SYSTEM_INFO_ROUTE, *MANAGER_AGGREGATE_ROUTES}:
            if route == ("GET", "/observations/summary") and request.query_params:
                raise _forbidden()
            return
        if actor.role != "advisor" or route not in ADVISOR_ROUTES:
            raise _forbidden()

        params = request.path_params
        if route == ("GET", CLASS_STATISTICS_PATH):
            # Class aggregates: any current assignment in that module and presentation.
            with self._session() as session:
                _check_assignment(session, _assignment_query(actor.user_id, self.current_presentation).where(
                    AdvisorAssignment.code_module == params["code_module"],
                    AdvisorAssignment.code_presentation == params["code_presentation"],
                ))
        elif "code_module" in params:
            self.require_student(actor, *(params[field] for field in PROFILE_FIELDS))
        elif "person_key" in params:
            # A person is reachable only through a module the advisor is assigned.
            with self._session() as session:
                _check_assignment(session, _assignment_query(actor.user_id, self.current_presentation).join(
                    StudentPerson, StudentPerson.student_key == AdvisorAssignment.student_key,
                ).where(StudentPerson.person_key == params["person_key"]))
        elif "student_key" in params:
            with self._session() as session:
                _check_assignment(session, _assignment_query(actor.user_id, self.current_presentation).where(
                    AdvisorAssignment.student_key == params["student_key"],
                ))
        elif "brief_id" in params or "session_id" in params:
            with self._session() as session:
                if "brief_id" in params:
                    _check_object(session, actor.user_id, self.current_presentation,
                                  params["brief_id"], chat=False)
                else:
                    _check_object(session, actor.user_id, self.current_presentation,
                                  params["session_id"], chat=True)

    def require_student(
        self, actor: Principal, code_module: str, code_presentation: str, student_key: str
    ) -> None:
        if actor.role == "admin":
            return
        if actor.role != "advisor":
            raise _forbidden()
        with self._session() as session:
            _check_assignment(
                session,
                _assignment_query(actor.user_id, self.current_presentation).where(
                    AdvisorAssignment.code_module == code_module,
                    AdvisorAssignment.code_presentation == code_presentation,
                    AdvisorAssignment.student_key == student_key,
                ),
            )

    def _record_denial(self, request: Request) -> None:
        actor = request_principal(request)
        route = request.scope["route"].path
        logger.info("Access denied user_id=%s method=%s route=%s", actor.user_id, request.method, route)
        if self.factory is not None:
            with self.factory.begin() as session:
                session.add(AuditLog(
                    user_id=actor.user_id, action="authorization_denied", entity="endpoint",
                    payload={"method": request.method, "route": route},
                ))

    async def handle_http_error(
        self, request: Request, exc: Exception
    ) -> Response:
        assert isinstance(exc, StarletteHTTPException)
        if exc.status_code == 403 and hasattr(request.state, "principal"):
            try:
                await run_in_threadpool(self._record_denial, request)
            except SQLAlchemyError as error:
                logger.error("Unable to persist authorization audit (%s)", type(error).__name__)
        return await http_exception_handler(request, exc)
