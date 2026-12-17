"""M7 SQLAlchemy entities per DB_CONTRACT.md v1.0 rev2 (read-only backend).

- ``MLPrediction`` maps the pipeline-owned ``ml_predictions`` table
  (contract: ml-data/docs/M5_PREDICTION_BATCH.md §4). Backend only SELECTs —
  no INSERT/DDL code path exists; confirmed ML refresh is the narrow
  UPDATE exception documented in docs/PREDICTION_REFRESH.md.
- All other tables are backend-owned and managed via Alembic.
- The dataclass records in db/models.py stay as DTO contracts for services.
"""

from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BIGINT,
    BOOLEAN,
    CHAR,
    DATE,
    DOUBLE_PRECISION,
    INTEGER,
    NUMERIC,
    SMALLINT,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# --- Enum domains (DB_CONTRACT.md §8; scoring.py is the source of truth) ------

PREDICTION_STATUSES = (
    "scored",
    "insufficient_data",
    "manual_review",
    "no_prediction",
)
REVIEW_REASONS = ("insufficient_data", "high_uncertainty", "no_prediction")
SIGNAL_DIRECTIONS = ("increases_risk", "decreases_risk")
BRIEF_STATUSES = ("awaiting_review", "accepted", "rejected")
USER_ROLES = ("advisor", "admin", "manager")
DECISION_ACTIONS = ("accept", "reject", "edit")
LLM_CALL_STATUSES = ("ok", "validation_failed", "api_error")
CHAT_SESSION_STATUSES = ("active", "finalized", "archived")
CHAT_ROLES = ("advisor", "assistant")

PREDICTION_BATCH_SCHEMA_VERSION = "prediction-batch.v1"

INTERVENTION_CHANNELS = ("email", "phone", "in_person", "online_meeting", "other")
INTERVENTION_STATUSES = ("planned", "contacted", "no_response", "closed")
ASSESSMENT_VERDICTS = ("agree", "disagree")
DISAGREE_REASON_CODES = (
    "not_at_risk", "valid_circumstance", "data_incomplete", "already_supported", "other",
)
DEFERRAL_REASON_CODES = ("overloaded", "already_supported", "not_needed")
# Advisor observations on a contact. ``health_family`` is sensitive, and none of
# these may become a model input.
NEEDS_SUPPORT_VALUES = ("yes", "no", "unclear")
MAIN_BARRIERS = (
    "work", "course_difficulty", "technical", "motivation", "health_family", "other",
)
SUPPORT_TYPES = ("reminder", "study_guidance", "extension", "referral")
FINAL_RESULTS = ("Distinction", "Pass", "Fail", "Withdrawn")
OUTCOME_SOURCES = ("oulad_replay",)


class Base(DeclarativeBase):
    """Declarative base for all LearnGuard entities."""


# --- §6.3 ml_predictions (pipeline-owned — READ ONLY) ---------------------------


class MLPrediction(Base):
    """Read-only mapping of ``ml_predictions`` (ml-data/docs/M5_PREDICTION_BATCH.md §4).

    PK (code_module, code_presentation, student_key) — always the latest run.
    Only RescoringService.confirm may UPDATE a server-produced ML refresh;
    all normal repositories remain read-only.
    """

    __tablename__ = "ml_predictions"
    __table_args__ = (
        Index("ml_predictions_status_idx", "status"),
        Index("ml_predictions_model_version_idx", "model_version"),
        Index("ix_ml_predictions_student", "student_key"),
        Index("ix_ml_predictions_pres_status", "code_presentation", "status", "risk_score"),
    )

    code_module: Mapped[str] = mapped_column(String(8), primary_key=True)
    code_presentation: Mapped[str] = mapped_column(String(8), primary_key=True)
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    split: Mapped[str] = mapped_column(String(12), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    predicted_label: Mapped[int | None] = mapped_column(SMALLINT)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION, nullable=False)
    uncertainty: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    review_reason: Mapped[str | None] = mapped_column(String(32))
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    snapshot_version: Mapped[str] = mapped_column(String(128), nullable=False)
    cutoff_day: Mapped[int] = mapped_column(INTEGER, nullable=False)
    top_signals_json: Mapped[str | None] = mapped_column(Text)
    features_json: Mapped[str | None] = mapped_column(Text)
    run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False
    )


# --- §6.1 users ------------------------------------------------------------------


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[int] = mapped_column(
        BIGINT, primary_key=True, autoincrement=True
    )
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    full_name: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(
        String(16),
        CheckConstraint("role IN ('advisor', 'admin', 'manager')", name="users_role_check"),
        nullable=False,
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    active: Mapped[bool] = mapped_column(
        BOOLEAN, nullable=False, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class AdvisorCapacity(Base):
    __tablename__ = "advisor_capacity"

    user_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), primary_key=True)
    capacity: Mapped[int] = mapped_column(INTEGER, CheckConstraint("capacity BETWEEN 1 AND 100", name="advisor_capacity_check"), nullable=False)


# --- §6.4 briefs -------------------------------------------------------------------


class Brief(Base):
    __tablename__ = "briefs"
    __table_args__ = (
        Index(
            "uq_briefs_prediction_version",
            "code_module",
            "code_presentation",
            "student_key",
            "version",
            unique=True,
        ),
    )

    brief_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    student_key: Mapped[str] = mapped_column(CHAR(16), nullable=False)
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    version: Mapped[int] = mapped_column(INTEGER, nullable=False)
    content: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    status: Mapped[str] = mapped_column(
        String(24),
        CheckConstraint("status IN ('awaiting_review', 'accepted', 'rejected')"),
        nullable=False,
        server_default=text("'awaiting_review'"),
    )
    created_by: Mapped[int | None] = mapped_column(
        BIGINT, ForeignKey("users.user_id")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


# --- §6.5 decisions -----------------------------------------------------------------


class Decision(Base):
    __tablename__ = "decisions"

    decision_id: Mapped[int] = mapped_column(
        BIGINT, primary_key=True, autoincrement=True
    )
    brief_id: Mapped[int] = mapped_column(
        BIGINT, ForeignKey("briefs.brief_id"), nullable=False
    )
    user_id: Mapped[int] = mapped_column(
        BIGINT, ForeignKey("users.user_id"), nullable=False
    )
    action: Mapped[str] = mapped_column(
        String(8),
        CheckConstraint("action IN ('accept', 'reject', 'edit')"),
        nullable=False,
    )
    feedback: Mapped[str | None] = mapped_column(Text)
    decided_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


# --- §6.6 llm_calls -------------------------------------------------------------------


class LLMCall(Base):
    __tablename__ = "llm_calls"

    call_id: Mapped[int] = mapped_column(
        BIGINT, primary_key=True, autoincrement=True
    )
    brief_id: Mapped[int | None] = mapped_column(BIGINT, ForeignKey("briefs.brief_id"))
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(
        INTEGER, nullable=False, server_default=text("0")
    )
    completion_tokens: Mapped[int] = mapped_column(
        INTEGER, nullable=False, server_default=text("0")
    )
    cost_usd: Mapped[float | None] = mapped_column(NUMERIC(12, 6))
    latency_ms: Mapped[int] = mapped_column(INTEGER, nullable=False)
    status: Mapped[str] = mapped_column(
        String(24),
        CheckConstraint("status IN ('ok', 'validation_failed', 'api_error')"),
        nullable=False,
    )
    called_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


# --- §6.7 audit_logs --------------------------------------------------------------------


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_entity", "entity", "entity_id"),
        Index("idx_audit_user", "user_id", "at"),
        Index("ix_audit_logs_at", "at"),
    )

    log_id: Mapped[int] = mapped_column(
        BIGINT, primary_key=True, autoincrement=True
    )
    user_id: Mapped[int | None] = mapped_column(BIGINT, ForeignKey("users.user_id"))
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    entity: Mapped[str] = mapped_column(String(64), nullable=False)
    entity_id: Mapped[str | None] = mapped_column(String(128))
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


# --- §6.8 chat_sessions & chat_messages ------------------------------------------------


class ChatSession(Base):
    """Interactive advisor Q&A session scoped to a student prediction."""

    __tablename__ = "chat_sessions"
    __table_args__ = (
        Index(
            "idx_chat_sessions_student",
            "code_module",
            "code_presentation",
            "student_key",
        ),
        Index("idx_chat_sessions_user", "user_id", "status"),
    )

    session_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    student_key: Mapped[str] = mapped_column(CHAR(16), nullable=False)
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    user_id: Mapped[int] = mapped_column(
        BIGINT, ForeignKey("users.user_id"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(
        String(24),
        CheckConstraint("status IN ('active', 'finalized', 'archived')"),
        nullable=False,
        server_default=text("'active'"),
    )
    brief_id: Mapped[int | None] = mapped_column(
        BIGINT, ForeignKey("briefs.brief_id")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class ChatMessage(Base):
    """Single message turn in an advisor chat session."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("idx_chat_messages_session", "session_id", "created_at"),
    )

    message_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    session_id: Mapped[int] = mapped_column(
        BIGINT, ForeignKey("chat_sessions.session_id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(
        String(16),
        CheckConstraint("role IN ('advisor', 'assistant')"),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    cited_evidence: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, server_default=text("'[]'::jsonb")
    )
    tokens_used: Mapped[int] = mapped_column(
        INTEGER, nullable=False, server_default=text("0")
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=text("now()")
    )


class SupportCase(Base):
    __tablename__ = 'support_cases'
    __table_args__ = (
        CheckConstraint("status IN ('not_contacted','contacted','following_up','closed')", name='ck_support_case_status'),
    )
    code_module: Mapped[str] = mapped_column(String(8), primary_key=True)
    code_presentation: Mapped[str] = mapped_column(String(8), primary_key=True)
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    actions: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    version: Mapped[int] = mapped_column(INTEGER, nullable=False)
    updated_by: Mapped[int] = mapped_column(BIGINT, ForeignKey('users.user_id'), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class SupportEntry(Base):
    __tablename__ = 'support_entries'
    __table_args__ = (
        ForeignKeyConstraint(['code_module', 'code_presentation', 'student_key'],
                             ['support_cases.code_module', 'support_cases.code_presentation', 'support_cases.student_key']),
        UniqueConstraint('code_module', 'code_presentation', 'student_key', 'version', name='uq_support_entry_version'),
        CheckConstraint("status IN ('not_contacted','contacted','following_up','closed')", name='ck_support_entry_status'),
        Index('ix_support_entries_profile', 'code_module', 'code_presentation', 'student_key', 'created_at'),
    )
    entry_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    version: Mapped[int] = mapped_column(INTEGER, nullable=False)
    previous_status: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    actions: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False)
    actor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey('users.user_id'), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)


BACKEND_OWNED_ENTITIES = (
    User,
    Brief,
    Decision,
    LLMCall,
    AuditLog,
    ChatSession,
    ChatMessage,
    SupportCase,
    SupportEntry,
)

__all__ = [
    "BACKEND_OWNED_ENTITIES",
    "BRIEF_STATUSES",
    "CHAT_ROLES",
    "CHAT_SESSION_STATUSES",
    "DECISION_ACTIONS",
    "LLM_CALL_STATUSES",
    "PREDICTION_BATCH_SCHEMA_VERSION",
    "PREDICTION_STATUSES",
    "REVIEW_REASONS",
    "SIGNAL_DIRECTIONS",
    "SupportCase",
    "SupportEntry",
    "USER_ROLES",
    "AuditLog",
    "Base",
    "Brief",
    "ChatMessage",
    "ChatSession",
    "Decision",
    "LLMCall",
    "MLPrediction",
    "User",
]


class PredictionRescore(Base):
    """Durable preview and append-only history for confirmed ML refreshes."""
    __tablename__ = "prediction_rescores"
    __table_args__ = (Index("ix_rescores_profile", "code_module", "code_presentation", "student_key", "created_at"),)
    request_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    actor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    before_json: Mapped[str] = mapped_column(Text, nullable=False)
    after_json: Mapped[str] = mapped_column(Text, nullable=False)
    artifact_stamp: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))


def _sql_in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class StudentPerson(Base):
    __tablename__ = "student_person"
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    person_key: Mapped[str] = mapped_column(String(16), nullable=False, index=True)


class AssignmentSettings(Base):
    __tablename__ = "assignment_settings"
    id: Mapped[int] = mapped_column(INTEGER, CheckConstraint("id = 1"), primary_key=True)
    max_students_per_advisor: Mapped[int] = mapped_column(
        INTEGER, CheckConstraint("max_students_per_advisor BETWEEN 1 AND 1000"), nullable=False
    )


class AdvisorAssignment(Base):
    """Current advisor responsible for a student profile."""
    __tablename__ = "advisor_assignments"
    __table_args__ = (
        Index("ix_assignments_advisor", "advisor_id"),
        Index("ix_assignments_student", "student_key"),
    )
    code_module: Mapped[str] = mapped_column(String(8), primary_key=True)
    code_presentation: Mapped[str] = mapped_column(String(8), primary_key=True)
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    assigned_by: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    assigned_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class Intervention(Base):
    """One recorded contact with a student."""
    __tablename__ = "interventions"
    __table_args__ = (
        Index("ix_interventions_profile", "code_module", "code_presentation", "student_key", "created_at"),
        Index("ix_interventions_follow_up", "advisor_id", "follow_up_date"),
        Index("ix_interventions_student_key", "student_key"),
        Index("ix_interventions_owner_status_followup", "owner_id", "status", "follow_up_date"),
    )
    intervention_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    owner_id: Mapped[int | None] = mapped_column(BIGINT, ForeignKey("users.user_id"))
    source: Mapped[str] = mapped_column(
        String(6), CheckConstraint("source IN ('list', 'manual')", name="interventions_source_check"),
        nullable=False, server_default=text("'list'"),
    )
    channel: Mapped[str] = mapped_column(
        String(16), CheckConstraint(_sql_in("channel", INTERVENTION_CHANNELS)), nullable=False
    )
    note: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        String(16), CheckConstraint(_sql_in("status", INTERVENTION_STATUSES)), nullable=False
    )
    outcome: Mapped[str | None] = mapped_column(Text)
    outcome_code: Mapped[str | None] = mapped_column(String(16))
    needs_support: Mapped[str | None] = mapped_column(
        String(8), CheckConstraint(_sql_in("needs_support", NEEDS_SUPPORT_VALUES))
    )
    main_barrier: Mapped[str | None] = mapped_column(
        String(24), CheckConstraint(_sql_in("main_barrier", MAIN_BARRIERS))
    )
    support_given: Mapped[str | None] = mapped_column(
        String(16), CheckConstraint(_sql_in("support_given", SUPPORT_TYPES))
    )
    follow_up_date: Mapped[date | None] = mapped_column(DATE)
    # First time the status became "contacted"; never moved afterwards.
    contacted_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    status_changed_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class PredictionAssessment(Base):
    """Append-only advisor opinion on a prediction. Never a training label."""
    __tablename__ = "prediction_assessments"
    __table_args__ = (
        Index("ix_assessments_profile", "code_module", "code_presentation", "student_key", "created_at"),
        CheckConstraint(
            "verdict = 'disagree' OR reason_code IS NULL", name="ck_assessments_reason_code_verdict"
        ),
    )
    assessment_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    verdict: Mapped[str] = mapped_column(
        String(8), CheckConstraint(_sql_in("verdict", ASSESSMENT_VERDICTS)), nullable=False
    )
    # NULL for "agree" and for disagreements recorded before reason codes.
    reason_code: Mapped[str | None] = mapped_column(
        String(24), CheckConstraint(_sql_in("reason_code", DISAGREE_REASON_CODES))
    )
    reason: Mapped[str | None] = mapped_column(Text)
    prediction_run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class MLRiskTrajectory(Base):
    """Per-cutoff scores published by the ML batch job; the API only reads them."""
    __tablename__ = "ml_risk_trajectory"
    __table_args__ = (
        Index("ix_ml_risk_trajectory_student_cutoff", "student_key", "cutoff_day"),
    )
    code_module: Mapped[str] = mapped_column(String(8), primary_key=True)
    code_presentation: Mapped[str] = mapped_column(String(8), primary_key=True)
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    cutoff_day: Mapped[int] = mapped_column(INTEGER, primary_key=True, autoincrement=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    scored_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class StudentDeferral(Base):
    """Append-only "not handled" record: why an advisor is not acting on a student."""
    __tablename__ = "student_deferrals"
    __table_args__ = (
        Index("ix_deferrals_profile", "code_module", "code_presentation", "student_key", "created_at"),
    )
    deferral_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    reason_code: Mapped[str] = mapped_column(
        String(24), CheckConstraint(_sql_in("reason_code", DEFERRAL_REASON_CODES)), nullable=False
    )
    prediction_run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    prediction_status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class ManualFlag(Base):
    """A student the model did not flag but an advisor added: a possible miss."""
    __tablename__ = "manual_flags"
    __table_args__ = (
        Index("uq_manual_flags_run", "code_module", "code_presentation", "student_key",
              "advisor_id", "prediction_run_id", unique=True),
    )
    flag_id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    code_module: Mapped[str] = mapped_column(String(8), nullable=False)
    code_presentation: Mapped[str] = mapped_column(String(8), nullable=False)
    student_key: Mapped[str] = mapped_column(String(16), nullable=False)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    prediction_run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    prediction_status: Mapped[str] = mapped_column(String(24), nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class StudentOutcome(Base):
    """Final course result. The MVP replays OULAD, so rows are marked simulated.

    The prediction columns keep what the model said at the first import.
    """
    __tablename__ = "student_outcomes"
    code_module: Mapped[str] = mapped_column(String(8), primary_key=True)
    code_presentation: Mapped[str] = mapped_column(String(8), primary_key=True)
    student_key: Mapped[str] = mapped_column(String(16), primary_key=True)
    final_result: Mapped[str] = mapped_column(
        String(16), CheckConstraint(_sql_in("final_result", FINAL_RESULTS)), nullable=False
    )
    source: Mapped[str] = mapped_column(
        String(16), CheckConstraint(_sql_in("source", OUTCOME_SOURCES)), nullable=False
    )
    simulated: Mapped[bool] = mapped_column(BOOLEAN, nullable=False)
    prediction_run_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_score: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    threshold: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    prediction_status: Mapped[str] = mapped_column(String(24), nullable=False)
    imported_by: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    imported_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


BOARD_COLUMNS = ("today", "week", "backlog", "snoozed", "done")
BOARD_PRIORITIES = ("P1", "P2")
BOARD_SOURCES = ("system", "advisor")
DONE_KINDS = ("contacted", "closed", "dismissed", "recovered")
DISMISS_REASONS = ("already_contacted", "not_enrolled", "not_a_concern", "other")


class WorkItem(Base):
    """One open or finished task on an advisor's work board (design 06, section 9).

    A person has at most one open item (``done_kind IS NULL``). Dates with the
    ``_day`` suffix are board days: real dates, or the demo clock when it is on.
    """
    __tablename__ = "work_item"
    __table_args__ = (
        Index("uq_work_item_open_person", "person_key", unique=True,
              postgresql_where=text("done_kind IS NULL"), sqlite_where=text("done_kind IS NULL")),
        Index("ix_work_item_advisor", "advisor_id", "board_column"),
        Index("ix_work_item_advisor_done", "advisor_id", "done_kind", "done_day"),
        CheckConstraint(_sql_in("board_column", BOARD_COLUMNS), name="ck_work_item_column"),
        CheckConstraint("priority IS NULL OR priority IN ('P1', 'P2')", name="ck_work_item_priority"),
        CheckConstraint(_sql_in("source", BOARD_SOURCES), name="ck_work_item_source"),
        CheckConstraint("done_kind IS NULL OR " + _sql_in("done_kind", DONE_KINDS),
                        name="ck_work_item_done_kind"),
        CheckConstraint("dismiss_reason IS NULL OR " + _sql_in("dismiss_reason", DISMISS_REASONS),
                        name="ck_work_item_dismiss_reason"),
    )
    id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    person_key: Mapped[str] = mapped_column(String(16), nullable=False)
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), nullable=False)
    board_column: Mapped[str] = mapped_column(String(8), nullable=False)
    priority: Mapped[str | None] = mapped_column(String(2))
    source: Mapped[str] = mapped_column(String(8), nullable=False)
    reasons: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    labels: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    signal_modules: Mapped[int] = mapped_column(INTEGER, nullable=False)
    pinned: Mapped[bool] = mapped_column(BOOLEAN, nullable=False)
    position: Mapped[int] = mapped_column(INTEGER, nullable=False)
    snoozed_until: Mapped[date | None] = mapped_column(DATE)
    dismiss_reason: Mapped[str | None] = mapped_column(String(24))
    dismiss_note: Mapped[str | None] = mapped_column(Text)
    note: Mapped[str | None] = mapped_column(Text)
    # True once an advisor placed, moved, pinned, snoozed or otherwise handled it.
    touched: Mapped[bool] = mapped_column(BOOLEAN, nullable=False)
    done_kind: Mapped[str | None] = mapped_column(String(12))
    created_day: Mapped[date] = mapped_column(DATE, nullable=False)
    column_since_day: Mapped[date] = mapped_column(DATE, nullable=False)
    done_day: Mapped[date | None] = mapped_column(DATE)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class WorkItemEvent(Base):
    """Audit trail of every change to a work item. ``actor_id`` is null for the system."""
    __tablename__ = "work_item_event"
    __table_args__ = (Index("ix_work_item_event_item", "work_item_id", "at"),)
    id: Mapped[int] = mapped_column(
        BIGINT().with_variant(INTEGER, "sqlite"), primary_key=True, autoincrement=True
    )
    work_item_id: Mapped[int] = mapped_column(
        BIGINT, ForeignKey("work_item.id", ondelete="CASCADE"), nullable=False
    )
    actor_id: Mapped[int | None] = mapped_column(BIGINT, ForeignKey("users.user_id"))
    action: Mapped[str] = mapped_column(String(24), nullable=False)
    from_column: Mapped[str | None] = mapped_column(String(8))
    to_column: Mapped[str | None] = mapped_column(String(8))
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)


class WorkBoardState(Base):
    """The day and roster an advisor's board was last recomputed for."""
    __tablename__ = "work_board_state"
    advisor_id: Mapped[int] = mapped_column(BIGINT, ForeignKey("users.user_id"), primary_key=True)
    board_day: Mapped[date] = mapped_column(DATE, nullable=False)
    roster_hash: Mapped[str] = mapped_column(String(64), nullable=False)


class DemoClock(Base):
    """Single row: days the demo clock is ahead of the real date."""
    __tablename__ = "demo_clock"
    id: Mapped[int] = mapped_column(INTEGER, CheckConstraint("id = 1"), primary_key=True)
    offset_days: Mapped[int] = mapped_column(INTEGER, CheckConstraint("offset_days >= 0"), nullable=False)


class StreamDailyStats(Base):
    """One simulated day of the live stream; written by the stream service."""
    __tablename__ = "stream_daily_stats"
    sim_day: Mapped[int] = mapped_column(INTEGER, primary_key=True, autoincrement=False)
    sim_week: Mapped[int] = mapped_column(INTEGER, nullable=False)
    events: Mapped[int] = mapped_column(INTEGER, nullable=False)
    clicks: Mapped[int] = mapped_column(INTEGER, nullable=False)
    active_students: Mapped[int] = mapped_column(INTEGER, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now())


class StreamWeeklyRun(Base):
    """One weekly scoring run of the stream; written by the stream service."""
    __tablename__ = "stream_weekly_runs"
    id: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    cutoff_day: Mapped[int] = mapped_column(INTEGER, nullable=False)
    sim_week: Mapped[int] = mapped_column(INTEGER, nullable=False)
    status: Mapped[str] = mapped_column(
        String(16), CheckConstraint("status IN ('ok', 'quarantined', 'failed')"), nullable=False)
    scored: Mapped[int] = mapped_column(INTEGER, nullable=False, server_default="0")
    risk_up: Mapped[int] = mapped_column(INTEGER, nullable=False, server_default="0")
    risk_down: Mapped[int] = mapped_column(INTEGER, nullable=False, server_default="0")
    drift_decision: Mapped[str | None] = mapped_column(Text)
    max_psi: Mapped[float | None] = mapped_column(DOUBLE_PRECISION)
    finished_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now())


class StreamCommand(Base):
    """An admin request the stream service picks up; at most one is open."""
    __tablename__ = "stream_commands"
    __table_args__ = (
        Index("uq_stream_command_open", text("(status IS NOT NULL)"), unique=True,
              postgresql_where=text("status IN ('pending', 'running')"),
              sqlite_where=text("status IN ('pending', 'running')")),
    )
    id: Mapped[int] = mapped_column(INTEGER, primary_key=True)
    action: Mapped[str] = mapped_column(
        String(16), CheckConstraint("action IN ('next_week', 'rescore', 'restore')"), nullable=False)
    status: Mapped[str] = mapped_column(
        String(8), CheckConstraint("status IN ('pending', 'running', 'done', 'failed')"),
        nullable=False)
    requested_by: Mapped[int] = mapped_column(INTEGER, nullable=False)
    requested_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True))
    message: Mapped[str | None] = mapped_column(Text)


class StreamStatus(Base):
    """Single row: the stream's simulated day and heartbeat."""
    __tablename__ = "stream_status"
    id: Mapped[int] = mapped_column(
        INTEGER, CheckConstraint("id = 1"), primary_key=True, autoincrement=False)
    current_day: Mapped[int] = mapped_column(INTEGER, nullable=False)
    heartbeat_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True), nullable=False, server_default=func.now())
