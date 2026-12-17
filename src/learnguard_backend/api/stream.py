"""GET /admin/stream and POST /admin/stream/commands: the live data stream (admin only).

The stream service writes the ``stream_*`` tables; the API reads them and queues commands.
Admin-only access comes from the default deny in ``authorization``.
"""
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.api.auth import Principal, request_principal
from learnguard_backend.db.entities import (
    AuditLog,
    StreamCommand,
    StreamDailyStats,
    StreamStatus,
    StreamWeeklyRun,
)

HEARTBEAT_TIMEOUT = timedelta(seconds=30)
RECENT_COMMANDS = 10
OPEN_STATUSES = ("pending", "running")
STALE_MESSAGE = "Dịch vụ stream ngừng hoạt động; lệnh này đã bị hủy để nhận lệnh mới."


class StreamCommandIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["next_week", "rescore", "restore"]


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _row(row: Any) -> dict[str, Any]:
    values = {column.name: getattr(row, column.name) for column in row.__table__.columns}
    return {name: _utc(value).isoformat() if isinstance(value, datetime) else value
            for name, value in values.items()}


def _online(status: StreamStatus | None) -> bool:
    return status is not None and datetime.now(UTC) - _utc(status.heartbeat_at) < HEARTBEAT_TIMEOUT


def _in_progress() -> HTTPException:
    return HTTPException(409, {
        "code": "stream_command_in_progress",
        "message": "Đang có một lệnh chờ hoặc đang chạy. Vui lòng đợi lệnh đó hoàn tất.",
    })


def queue_command(sessions: sessionmaker[Session], action: str, actor: Principal) -> dict[str, Any]:
    """Queue one command for the stream service; 409 while another one is open."""
    try:
        with sessions.begin() as session:
            is_open = StreamCommand.status.in_(OPEN_STATUSES)
            if not _online(session.get(StreamStatus, 1)):
                # A dead service never closes its commands. The UPDATE runs before the
                # insert below, so the one-open-command index stays satisfied.
                session.execute(update(StreamCommand).where(is_open).values(
                    status="failed", finished_at=datetime.now(UTC), message=STALE_MESSAGE))
            elif session.scalar(select(StreamCommand.id).where(is_open).limit(1)) is not None:
                raise _in_progress()
            command = StreamCommand(action=action, status="pending",
                                    requested_by=actor.user_id, requested_at=datetime.now(UTC))
            session.add(command)
            session.flush()
            session.add(AuditLog(
                user_id=actor.user_id, action="stream_command", entity="stream_command",
                entity_id=str(command.id),
                payload={"action": action, "actor_email": actor.email}))
            return _row(command)
    except IntegrityError:  # another request queued first
        raise _in_progress() from None


def register_stream(app: FastAPI, session_factory: sessionmaker[Session] | None = None) -> None:
    def factory() -> sessionmaker[Session]:
        if session_factory is None:
            raise HTTPException(503, "database_not_configured (set DATABASE_URL)")
        return session_factory

    @app.get("/admin/stream", tags=["admin"])
    def stream_overview() -> dict[str, Any]:
        with factory()() as session:
            status = session.get(StreamStatus, 1)
            return {
                "service_online": _online(status),
                "current_day": status.current_day if status else None,
                "days": [_row(row) for row in session.scalars(
                    select(StreamDailyStats).order_by(StreamDailyStats.sim_day))],
                "runs": [_row(row) for row in session.scalars(
                    select(StreamWeeklyRun).order_by(StreamWeeklyRun.id))],
                "commands": [_row(row) for row in session.scalars(
                    select(StreamCommand).order_by(StreamCommand.id.desc()).limit(RECENT_COMMANDS))],
            }

    @app.post("/admin/stream/commands", status_code=202, tags=["admin"])
    def queue_stream_command(
        body: StreamCommandIn, actor: Annotated[Principal, Depends(request_principal)],
    ) -> dict[str, Any]:
        return queue_command(factory(), body.action, actor)
