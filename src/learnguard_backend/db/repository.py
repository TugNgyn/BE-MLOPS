"""M7 repository: read-only access to ``ml_predictions`` + append services.

The ML prediction repository is STRICTLY read-only (DB_CONTRACT.md v1.0
rev2 §4/§10.4) — no save/update method exists by design. Backend-owned
tables expose append-only writers where the workflow requires them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, cast

from sqlalchemy import Select, case, exists, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, defer, sessionmaker

from learnguard_backend.db.entities import (
    PREDICTION_STATUSES,
    AdvisorAssignment,
    AuditLog,
    Brief,
    ChatMessage,
    ChatSession,
    Decision,
    LLMCall,
    MLPrediction,
    User,
)
from learnguard_backend.db.models import (
    AuditLogEntry,
    AuditLogRecord,
    BriefRecord,
    ChatMessageRecord,
    ChatSessionRecord,
    DecisionRecord,
    LLMCallRecord,
    MLPredictionRecord,
    UserRecord,
)


@dataclass(frozen=True)
class PredictionPage:
    items: list[MLPredictionRecord]
    total: int
    limit: int
    offset: int


@dataclass(frozen=True)
class PredictionStats:
    """Aggregate counts for the dashboard stat cards.

    ``flagged_total`` respects every filter (including ``status``);
    the per-status counts and ``above_threshold`` deliberately ignore the
    ``status`` parameter so the UI always receives all four card numbers.
    """

    flagged_total: int
    scored: int
    insufficient_data: int
    manual_review: int
    no_prediction: int
    above_threshold: int


@dataclass(frozen=True)
class AuditLogPage:
    items: list[AuditLogEntry]
    total: int
    limit: int


class MLPredictionRepository(Protocol):
    """Read-only contract over ``ml_predictions``."""

    def get(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> MLPredictionRecord | None: ...

    def list(
        self,
        *,
        status: str | None = None,
        code_module: str | None = None,
        code_presentation: str | None = None,
        student_key: str | None = None,
        order_by: str = "risk_score",
        limit: int = 50,
        offset: int = 0,
        assigned_to: int | None = None,
        term: str | None = None,
        include_payload: bool = True,
    ) -> PredictionPage: ...

    def stats(
        self,
        *,
        status: str | None = None,
        code_module: str | None = None,
        code_presentation: str | None = None,
        threshold: float | None = None,
        assigned_to: int | None = None,
        term: str | None = None,
    ) -> PredictionStats: ...


_ORDER_COLUMNS = {
    "risk_score": MLPrediction.risk_score,
    "uncertainty": MLPrediction.uncertainty,
    "scored_at": MLPrediction.scored_at,
}


def assigned_condition(advisor_id: int, model=MLPrediction):
    """Condition: the prediction's student is assigned to ``advisor_id``."""
    return exists().where(
        AdvisorAssignment.advisor_id == advisor_id,
        AdvisorAssignment.code_module == model.code_module,
        AdvisorAssignment.code_presentation == model.code_presentation,
        AdvisorAssignment.student_key == model.student_key,
    )


class SQLMLPredictionRepository:
    """SQLAlchemy implementation of the read-only prediction repository."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(row: MLPrediction, *, include_payload: bool = True) -> MLPredictionRecord:
        return MLPredictionRecord(
            code_module=row.code_module,
            code_presentation=row.code_presentation,
            student_key=row.student_key,
            split=row.split,
            risk_score=row.risk_score,
            predicted_label=row.predicted_label,
            threshold=row.threshold,
            uncertainty=row.uncertainty,
            status=row.status,
            review_reason=row.review_reason,
            model_version=row.model_version,
            snapshot_version=row.snapshot_version,
            cutoff_day=row.cutoff_day,
            top_signals_json=row.top_signals_json if include_payload else None,
            features_json=row.features_json if include_payload else None,
            run_id=row.run_id,
            scored_at=row.scored_at,
        )

    def count_by_status(self) -> dict[str, int]:
        """Row count per prediction status (aggregate only, for /metrics)."""
        with self._session_factory() as session:
            rows = session.execute(
                select(MLPrediction.status, func.count()).group_by(MLPrediction.status)
            ).all()
            return {status: count for status, count in rows}

    def get(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> MLPredictionRecord | None:
        with self._session_factory() as session:
            row = session.execute(
                select(MLPrediction).where(
                    MLPrediction.code_module == code_module,
                    MLPrediction.code_presentation == code_presentation,
                    MLPrediction.student_key == student_key,
                )
            ).scalar_one_or_none()
            return self._to_record(row) if row is not None else None

    def list(
        self,
        *,
        status: str | None = None,
        code_module: str | None = None,
        code_presentation: str | None = None,
        student_key: str | None = None,
        order_by: str = "risk_score",
        limit: int = 50,
        offset: int = 0,
        assigned_to: int | None = None,
        term: str | None = None,
        include_payload: bool = True,
    ) -> PredictionPage:
        """``term`` is a mandatory presentation limit on top of the caller's filters."""
        if status is not None and status not in PREDICTION_STATUSES:
            raise ValueError(
                f"status must be one of {PREDICTION_STATUSES}, got '{status}'"
            )
        if order_by not in _ORDER_COLUMNS:
            raise ValueError(f"order_by must be one of {sorted(_ORDER_COLUMNS)}")
        if limit < 1 or offset < 0:
            raise ValueError("limit must be >= 1 and offset must be >= 0")

        column = _ORDER_COLUMNS[order_by]
        filters = []
        if status is not None:
            filters.append(MLPrediction.status == status)
        if code_module is not None:
            filters.append(MLPrediction.code_module == code_module)
        if code_presentation is not None:
            filters.append(MLPrediction.code_presentation == code_presentation)
        if student_key is not None:
            filters.append(MLPrediction.student_key == student_key)
        if assigned_to is not None:
            filters.append(assigned_condition(assigned_to))
        if term is not None:
            filters.append(MLPrediction.code_presentation == term)

        statement = select(MLPrediction).where(*filters)
        if not include_payload:
            statement = statement.options(
                defer(MLPrediction.top_signals_json),
                defer(MLPrediction.features_json),
            )
        count_statement = select(func.count()).select_from(MLPrediction).where(*filters)

        # Tiered trust ranking cho risk_score: scored (điểm có bằng chứng
        # SHAP thật) trước, rồi manual_review (uncertainty cao), cuối cùng
        # insufficient_data (điểm ngoại suy trên dữ liệu impute — không có
        # tín hiệu hành vi để giải thích, không dẫn dắt hàng đợi). NULLs
        # last để dòng chưa chấm không chen lên.
        if order_by == "risk_score":
            trust_tier = case(
                (MLPrediction.status == "scored", 0),
                (MLPrediction.status == "manual_review", 1),
                else_=2,
            )
            statement = statement.order_by(
                trust_tier.asc(), column.desc().nulls_last(), MLPrediction.student_key
            )
        else:
            statement = (
                statement.order_by(column.desc().nulls_last(), MLPrediction.student_key)
            )
        statement = statement.limit(limit).offset(offset)

        with self._session_factory() as session:
            total = session.execute(count_statement).scalar_one()
            rows: Sequence[MLPrediction] = session.execute(statement).scalars().all()
            return PredictionPage(
                items=[self._to_record(row, include_payload=include_payload) for row in rows],
                total=total,
                limit=limit,
                offset=offset,
            )

    def stats(
        self,
        *,
        status: str | None = None,
        code_module: str | None = None,
        code_presentation: str | None = None,
        threshold: float | None = None,
        assigned_to: int | None = None,
        term: str | None = None,
    ) -> PredictionStats:
        """Aggregate counts for the dashboard stat cards (no pagination).

        ``flagged_total`` counts every prediction matching ALL filters —
        when ``status`` is given it is the count of that status only
        ("total after filters"). The four per-status counts and
        ``above_threshold`` respect ``code_module``/``code_presentation``
        but deliberately IGNORE the ``status`` parameter: the frontend
        always needs all four numbers to render its four cards.
        ``above_threshold`` counts ``status='scored'`` rows whose
        ``risk_score`` is >= ``threshold`` (frontend: "vượt ngưỡng 60%").
        """
        if status is not None and status not in PREDICTION_STATUSES:
            raise ValueError(
                f"status must be one of {PREDICTION_STATUSES}, got '{status}'"
            )

        # Filters shared by every aggregate below.
        scope_filters = []
        if code_module is not None:
            scope_filters.append(MLPrediction.code_module == code_module)
        if code_presentation is not None:
            scope_filters.append(
                MLPrediction.code_presentation == code_presentation
            )
        if assigned_to is not None:
            scope_filters.append(assigned_condition(assigned_to))
        if term is not None:
            scope_filters.append(MLPrediction.code_presentation == term)

        # flagged_total: applies the status filter as well (after filters).
        flagged_statement = select(MLPrediction)
        if status is not None:
            flagged_statement = flagged_statement.where(
                MLPrediction.status == status
            )
        for condition in scope_filters:
            flagged_statement = flagged_statement.where(condition)
        flagged_count = select(func.count()).select_from(
            flagged_statement.subquery()
        )

        # Per-status tally: module/presentation filters only — no status.
        status_statement = (
            select(MLPrediction.status, func.count())
            .where(*scope_filters)
            .group_by(MLPrediction.status)
        )

        # above_threshold: scored rows at/above the risk alert threshold
        # (module/presentation filters only — no status, same as the cards).
        above_statement = select(func.count()).select_from(
            select(MLPrediction)
            .where(
                MLPrediction.status == "scored",
                MLPrediction.risk_score >= (MLPrediction.threshold if threshold is None else threshold),
                *scope_filters,
            )
            .subquery()
        )

        with self._session_factory() as session:
            flagged_total = session.execute(flagged_count).scalar_one()
            counts = dict(
                session.execute(status_statement).all()
            )
            above_threshold = session.execute(above_statement).scalar_one()
            return PredictionStats(
                flagged_total=flagged_total,
                scored=counts.get("scored", 0),
                insufficient_data=counts.get("insufficient_data", 0),
                manual_review=counts.get("manual_review", 0),
                no_prediction=counts.get("no_prediction", 0),
                above_threshold=above_threshold,
            )


class DecisionRepository(Protocol):
    def save(self, decision: DecisionRecord) -> DecisionRecord: ...


class AuditLogRepository(Protocol):
    def append(self, event: AuditLogRecord) -> None: ...


class SQLAuditLogRepository:
    """Append-only audit writer (DB_CONTRACT.md §6.7) with a read side
    for the admin system journal (reading is NOT audited — no noise)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def append(self, event: AuditLogRecord) -> None:
        with self._session_factory() as session, session.begin():
            session.add(
                AuditLog(
                    user_id=event.user_id,
                    action=event.action,
                    entity=event.entity,
                    entity_id=event.entity_id,
                    payload=event.payload,
                )
            )

    @staticmethod
    def _to_entry(
        row: tuple[AuditLog, str | None, str | None],
    ) -> AuditLogEntry:
        log, actor_email, actor_name = row
        return AuditLogEntry(
            log_id=log.log_id,
            at=log.at,
            user_id=log.user_id,
            actor_email=actor_email,
            actor_name=actor_name,
            action=log.action,
            entity=log.entity,
            entity_id=log.entity_id,
            payload=log.payload or {},
        )

    def list_logs(
        self,
        *,
        limit: int = 50,
        action: str | None = None,
        entity: str | None = None,
        user_id: int | None = None,
        student_key: str | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        offset: int = 0,
    ) -> AuditLogPage:
        """Newest-first page of audit logs; ``total`` counts every row
        matching the exact ``action``/``entity`` filters (no limit)."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        statement = (
            select(AuditLog, User.email, User.full_name)
            .outerjoin(User, AuditLog.user_id == User.user_id)
        )
        if action is not None:
            statement = statement.where(AuditLog.action == action)
        if entity is not None:
            statement = statement.where(AuditLog.entity == entity)
        if user_id is not None:
            statement = statement.where(AuditLog.user_id == user_id)
        if student_key is not None:
            statement = statement.where(or_(AuditLog.entity_id == student_key,
                AuditLog.payload["student_key"].as_string() == student_key))
        if from_time is not None:
            statement = statement.where(AuditLog.at >= from_time)
        if to_time is not None:
            statement = statement.where(AuditLog.at <= to_time)
        count_statement = select(func.count()).select_from(
            statement.subquery()
        )
        # log_id as the tie-breaker so rows sharing the same ``at``
        # timestamp keep a stable, insertion-consistent order.
        statement = (
            statement.order_by(AuditLog.at.desc(), AuditLog.log_id.desc())
            .limit(limit)
            .offset(offset)
        )

        with self._session_factory() as session:
            total = session.execute(count_statement).scalar_one()
            rows: Sequence[tuple[AuditLog, str | None, str | None]] = (
                session.execute(statement).all()
            )
            return AuditLogPage(
                items=[self._to_entry(row) for row in rows],
                total=total,
                limit=limit,
            )

    def distinct_actions(self) -> list[str]:
        with self._session_factory() as session:
            return list(
                session.execute(
                    select(AuditLog.action).distinct().order_by(AuditLog.action)
                ).scalars()
            )

    def distinct_entities(self) -> list[str]:
        with self._session_factory() as session:
            return list(
                session.execute(
                    select(AuditLog.entity).distinct().order_by(AuditLog.entity)
                ).scalars()
            )


class SQLDecisionRepository:
    """Append-only decision writer (DB_CONTRACT.md §6.5)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, decision: DecisionRecord) -> DecisionRecord:
        with self._session_factory() as session, session.begin():
            row = Decision(
                brief_id=decision.brief_id,
                user_id=decision.user_id,
                action=decision.action,
                feedback=decision.feedback,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return DecisionRecord(
                decision_id=row.decision_id,
                brief_id=row.brief_id,
                user_id=row.user_id,
                action=row.action,
                feedback=row.feedback,
                decided_at=row.decided_at,
            )


class SQLBriefRepository:
    """Backend-owned ``briefs`` writer (DB_CONTRACT.md §6.4).

    Versioned drafts per prediction: regeneration either bumps the version of
    the active (non-rejected) brief in place or starts a new version row when
    the previous one was rejected by the advisor.
    """

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(row: Brief) -> BriefRecord:
        return BriefRecord(
            brief_id=row.brief_id,
            code_module=row.code_module,
            code_presentation=row.code_presentation,
            student_key=row.student_key,
            version=row.version,
            content=row.content or {},
            citations=list(row.citations or []),
            status=row.status,
            created_by=row.created_by,
            created_at=row.created_at,
        )

    def get(self, brief_id: int) -> BriefRecord | None:
        with self._session_factory() as session:
            row = cast(Brief, session.get(Brief, brief_id))
            return self._to_record(row) if row is not None else None

    def latest(self, code_module: str, code_presentation: str, student_key: str) -> BriefRecord | None:
        with self._session_factory() as session:
            row = session.scalar(select(Brief).where(Brief.code_module == code_module,
                Brief.code_presentation == code_presentation, Brief.student_key == student_key)
                .order_by(Brief.version.desc(), Brief.brief_id.desc()).limit(1))
            return self._to_record(row) if row is not None else None

    def get_active(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> BriefRecord | None:
        """Latest brief for the prediction whose status is not ``rejected``."""
        with self._session_factory() as session:
            row = session.execute(
                select(Brief)
                .where(
                    Brief.code_module == code_module,
                    Brief.code_presentation == code_presentation,
                    Brief.student_key == student_key,
                    Brief.status != "rejected",
                )
                .order_by(Brief.version.desc())
                .limit(1)
            ).scalar_one_or_none()
            return self._to_record(row) if row is not None else None

    def next_version(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> int:
        with self._session_factory() as session:
            current = session.execute(
                select(func.max(Brief.version)).where(
                    Brief.code_module == code_module,
                    Brief.code_presentation == code_presentation,
                    Brief.student_key == student_key,
                )
            ).scalar_one()
            return (current or 0) + 1

    def insert(self, record: BriefRecord) -> BriefRecord:
        with self._session_factory() as session, session.begin():
            row = Brief(
                student_key=record.student_key,
                code_module=record.code_module,
                code_presentation=record.code_presentation,
                version=record.version,
                content=record.content,
                citations=record.citations,
                status=record.status,
                created_by=record.created_by,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return self._to_record(row)

    def bump_version(
        self,
        brief_id: int,
        version: int,
        content: dict,
        citations: list[dict],
        *,
        created_by: int,
    ) -> BriefRecord:
        """Regenerate on the same brief row: version+1, content replaced and
        the brief returns to ``awaiting_review``."""
        with self._session_factory() as session, session.begin():
            row = cast(Brief, session.get(Brief, brief_id))
            row.version = version
            row.content = content
            row.citations = citations
            row.status = "awaiting_review"
            row.created_by = created_by
            row.created_at = func.now()
            session.flush()
            session.refresh(row)
            return self._to_record(row)

    def set_status(self, brief_id: int, status: str) -> None:
        with self._session_factory() as session, session.begin():
            row = cast(Brief, session.get(Brief, brief_id))
            row.status = status

    def update_content(self, brief_id: int, content: dict) -> BriefRecord:
        """Advisor edit: replace ``content`` in place (no version bump, no
        status change, citations untouched — M8 edit contract)."""
        with self._session_factory() as session, session.begin():
            row = cast(Brief, session.get(Brief, brief_id))
            row.content = content
            session.flush()
            session.refresh(row)
            return self._to_record(row)


class SQLLLMCallRepository:
    """Append-only ``llm_calls`` writer (DB_CONTRACT.md §6.6)."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def save(self, record: LLMCallRecord) -> LLMCallRecord:
        with self._session_factory() as session, session.begin():
            row = LLMCall(
                brief_id=record.brief_id,
                model=record.model,
                prompt_tokens=record.prompt_tokens or 0,
                completion_tokens=record.completion_tokens or 0,
                cost_usd=record.cost_usd,
                latency_ms=record.latency_ms or 0,
                status=record.status,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return LLMCallRecord(
                call_id=row.call_id,
                brief_id=row.brief_id,
                model=row.model,
                latency_ms=row.latency_ms,
                status=row.status,
                cost_usd=(
                    float(row.cost_usd) if row.cost_usd is not None else None
                ),
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
            )


class SQLUserRepository:
    """User accounts for authentication and test account provisioning."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_record(row: User) -> UserRecord:
        return UserRecord(
            user_id=row.user_id,
            email=row.email,
            full_name=row.full_name,
            role=row.role,
            password_hash=row.password_hash,
            active=row.active,
        )

    def find_by_email(self, email: str) -> UserRecord | None:
        with self._session_factory() as session:
            rows = session.scalars(self._by_email(email).limit(2)).all()
            return self._to_record(rows[0]) if len(rows) == 1 else None

    @staticmethod
    def _by_email(email: str) -> Select[User]:
        return select(User).where(func.lower(User.email) == email)

    def get(self, user_id: int) -> UserRecord | None:
        with self._session_factory() as session:
            row = session.get(User, user_id)
            return self._to_record(row) if row is not None else None

    def seed(self, accounts: Sequence[UserRecord], *, force: bool) -> dict[str, str]:  # type: ignore[return]
        # A concurrent seed may insert an email between our SELECT and INSERT.
        # Retry the whole transaction so the losing process can see the row.
        for attempt in range(2):
            results = {}
            try:
                with self._session_factory.begin() as session:
                    for account in sorted(accounts, key=lambda account: account.email):
                        existing = session.scalars(self._by_email(account.email)).one_or_none()
                        if existing is None:
                            session.add(User(
                                email=account.email,
                                full_name=account.full_name,
                                role=account.role,
                                password_hash=account.password_hash,
                            ))
                            results[account.email] = "created"
                        elif force:
                            existing.password_hash = account.password_hash
                            existing.full_name = account.full_name
                            existing.role = account.role
                            existing.active = True
                            results[account.email] = "updated"
                        else:
                            results[account.email] = "exists"
                return results
            except IntegrityError:
                if attempt:
                    raise

class SQLChatRepository:
    """Repository for managing advisor chat sessions and message turns."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _to_session_record(row: ChatSession) -> ChatSessionRecord:
        return ChatSessionRecord(
            session_id=row.session_id,
            student_key=row.student_key,
            code_module=row.code_module,
            code_presentation=row.code_presentation,
            user_id=row.user_id,
            title=row.title,
            status=row.status,
            brief_id=row.brief_id,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    @staticmethod
    def _to_message_record(row: ChatMessage) -> ChatMessageRecord:
        return ChatMessageRecord(
            message_id=row.message_id,
            session_id=row.session_id,
            role=row.role,
            content=row.content,
            cited_evidence=list(row.cited_evidence or []),
            tokens_used=row.tokens_used,
            created_at=row.created_at,
        )

    def create_session(self, session_data: ChatSessionRecord) -> ChatSessionRecord:
        with self._session_factory() as session, session.begin():
            row = ChatSession(
                student_key=session_data.student_key,
                code_module=session_data.code_module,
                code_presentation=session_data.code_presentation,
                user_id=session_data.user_id,
                title=session_data.title or f"Tư vấn SV {session_data.student_key}",
                status=session_data.status or "active",
                brief_id=session_data.brief_id,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return self._to_session_record(row)

    def get_or_create_active_session(
        self, session_data: ChatSessionRecord
    ) -> tuple[ChatSessionRecord, bool]:
        """Resume or create an active session for this account and prediction."""
        with self._session_factory() as session, session.begin():
            # Serialize session creation per owner on PostgreSQL.
            session.execute(
                select(User.user_id).where(User.user_id == session_data.user_id).with_for_update()
            )
            existing = session.execute(
                select(ChatSession)
                .where(
                    ChatSession.code_module == session_data.code_module,
                    ChatSession.code_presentation == session_data.code_presentation,
                    ChatSession.student_key == session_data.student_key,
                    ChatSession.user_id == session_data.user_id,
                    ChatSession.status == "active",
                )
                .order_by(ChatSession.updated_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            if existing is not None:
                return self._to_session_record(existing), False

            row = ChatSession(
                student_key=session_data.student_key,
                code_module=session_data.code_module,
                code_presentation=session_data.code_presentation,
                user_id=session_data.user_id,
                title=session_data.title or f"Tư vấn SV {session_data.student_key}",
                status=session_data.status or "active",
                brief_id=session_data.brief_id,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return self._to_session_record(row), True

    def get_session(self, session_id: int) -> ChatSessionRecord | None:
        with self._session_factory() as session:
            row = session.get(ChatSession, session_id)
            return self._to_session_record(row) if row is not None else None

    def get_active_session(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> ChatSessionRecord | None:
        with self._session_factory() as session:
            row = session.execute(
                select(ChatSession)
                .where(
                    ChatSession.code_module == code_module,
                    ChatSession.code_presentation == code_presentation,
                    ChatSession.student_key == student_key,
                    ChatSession.status == "active",
                )
                .order_by(ChatSession.updated_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            return self._to_session_record(row) if row is not None else None

    def list_sessions_for_student(
        self, code_module: str, code_presentation: str, student_key: str
    ) -> list[ChatSessionRecord]:
        with self._session_factory() as session:
            rows = session.execute(
                select(ChatSession)
                .where(
                    ChatSession.code_module == code_module,
                    ChatSession.code_presentation == code_presentation,
                    ChatSession.student_key == student_key,
                )
                .order_by(ChatSession.created_at.desc())
            ).scalars()
            return [self._to_session_record(r) for r in rows]

    def update_session(
        self,
        session_id: int,
        *,
        title: str | None = None,
        status: str | None = None,
        brief_id: int | None = None,
    ) -> ChatSessionRecord | None:
        with self._session_factory() as session, session.begin():
            row = session.get(ChatSession, session_id)
            if row is None:
                return None
            if title is not None:
                row.title = title
            if status is not None:
                row.status = status
            if brief_id is not None:
                row.brief_id = brief_id
            session.flush()
            session.refresh(row)
            return self._to_session_record(row)

    def add_message(self, message: ChatMessageRecord) -> ChatMessageRecord:
        with self._session_factory() as session, session.begin():
            row = ChatMessage(
                session_id=message.session_id,
                role=message.role,
                content=message.content,
                cited_evidence=message.cited_evidence,
                tokens_used=message.tokens_used,
            )
            session.add(row)
            # Touch the session's updated_at
            parent_session = session.get(ChatSession, message.session_id)
            if parent_session is not None:
                from sqlalchemy import func
                parent_session.updated_at = func.now()
            session.flush()
            session.refresh(row)
            return self._to_message_record(row)

    def recent_messages(self, session_id: int, limit: int = 20) -> list[ChatMessageRecord]:
        with self._session_factory() as session:
            rows = session.scalars(select(ChatMessage).where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.desc(), ChatMessage.message_id.desc()).limit(limit)).all()
            return [self._to_message_record(row) for row in reversed(rows)]

    def list_messages(
        self, session_id: int, limit: int = 100, offset: int = 0
    ) -> list[ChatMessageRecord]:
        with self._session_factory() as session:
            rows = session.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == session_id)
                .order_by(ChatMessage.created_at.asc(), ChatMessage.message_id.asc())
                .limit(limit)
                .offset(offset)
            ).scalars()
            return [self._to_message_record(r) for r in rows]
