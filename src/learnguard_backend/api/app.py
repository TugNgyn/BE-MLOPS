"""M6 API application: FastAPI app factory, health route, advisor endpoints.

Reads the pipeline-owned ``ml_predictions`` table (read-only —
DB_CONTRACT.md v1.0 rev2, with confirmed-refresh UPDATE exception). Every prediction access is written to
 ``audit_logs`` with the authenticated actor.
"""

import asyncio
import json
import logging
import re
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from starlette.exceptions import HTTPException as StarletteHTTPException

from learnguard_backend import __version__

logger = logging.getLogger("learnguard_backend.api")
from learnguard_backend.api import eval_runner
from learnguard_backend.api.advisor_workflow import (
    assigned_filter,
    register_advisor_workflow,
)
from learnguard_backend.api.stream import register_stream
from learnguard_backend.api.support_routes import register_support_routes
from learnguard_backend.api.auth import (
    AuthenticationMiddleware,
    AuthenticationService,
    Principal,
    request_principal,
    validate_auth_settings,
)
from learnguard_backend.api.authorization import (
    Authorization,
    advisor_scope,
    advisor_term,
)
from learnguard_backend.api.errors import install_database_error_handlers
from learnguard_backend.api.feedback_loop import register_feedback_loop
from learnguard_backend.api.insights import action_data, register_insights, risk_band
from learnguard_backend.api.monitoring import register_monitoring
from learnguard_backend.api.my_students import register_my_students
from learnguard_backend.api.schemas import (
    CurrentUserResponse,
    LoginRequest,
    TokenResponse,
)
from learnguard_backend.api.work_board import register_work_board
from learnguard_backend.db.entities import PREDICTION_STATUSES
from learnguard_backend.db.models import (
    AuditLogEntry,
    AuditLogRecord,
    BriefRecord,
    ChatMessageRecord,
    ChatSessionRecord,
    DecisionRecord,
    LLMCallRecord,
    MLPredictionRecord,
)
from learnguard_backend.db.repository import (
    PredictionPage,
    PredictionStats,
    SQLAuditLogRepository,
    SQLBriefRepository,
    SQLChatRepository,
    SQLDecisionRepository,
    SQLLLMCallRepository,
    SQLMLPredictionRepository,
)
from learnguard_backend.db.session import get_session_factory
from learnguard_backend.observability import (
    MetricsCollector,
    MetricsMiddleware,
    RequestContextMiddleware,
)
from learnguard_backend.services import monitoring_alerts
from learnguard_backend.services.auto_assignment import (
    assign_unassigned,
    fill_person_mapping,
)
from learnguard_backend.services.briefs import (
    STATUS_FALLBACK_REVIEW,
    STATUS_GENERATED,
    STATUS_UNAVAILABLE,
    AdvisorBriefService,
    build_context,
)
from learnguard_backend.services.class_statistics import (
    ClassNotFound,
    CutoffOutOfRange,
    build_class_statistics,
)
from learnguard_backend.services.admin_statistics import build_admin_statistics
from learnguard_backend.services.chat import AdvisorChatService, chat_provenance
from learnguard_backend.services.chat_context import (
    build_chat_context,
    resolve_feature_semantics,
)
from learnguard_backend.services.guardrails import detect_prompt_injection
from learnguard_backend.services.llm_faults import FaultInjectingLLM, UnconfiguredLLM
from learnguard_backend.services.oulad_signals import warm_oulad_cache
from learnguard_backend.services.rescoring import RescoringService
from learnguard_backend.services.student_activity import (
    build_student_activity,
    resolve_student_id,
)
from learnguard_backend.services.suggest_update import suggest_update
from learnguard_backend.services.demo_control import (DemoChange, DemoControl, DemoLLMResolver, DemoOutageMiddleware, require_local)
from learnguard_backend.settings import BackendSettings

Actor = Annotated[Principal, Depends(request_principal)]

API_TITLE = "LearnGuard Backend"
API_DESCRIPTION = (
    "Advisor API for early-warning briefs: serves predictions produced by the "
    "M1-M5 data pipeline (read-only) and manages the advisor review workflow. "
    "No student-facing endpoints and no ML/data code imports by design."
)

CONFIGURED = "configured"
NOT_CONFIGURED = "not_configured"
REACHABLE = "reachable"
UNREACHABLE = "unreachable"

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 500

# Any of these means the request came through a reverse proxy (the public
# nginx /api path sets them and a client cannot remove them).
PROXY_HEADERS = ("x-forwarded-for", "x-forwarded-host", "x-real-ip", "forwarded")
MAX_FEEDBACK_LENGTH = 4000
INJECTION_REFUSAL = {
    "code": "PROMPT_INJECTION_REFUSED",
    "message": (
        "Nội dung bị từ chối vì có dấu hiệu cố thay đổi chỉ dẫn của trợ lý AI. "
        "Vui lòng diễn đạt lại câu hỏi về hồ sơ học vụ."
    ),
}

# Risk alert threshold for /predictions/stats: a scored prediction counts
# as "above_threshold" at risk_score >= 0.6 — matches the frontend note
# "vượt ngưỡng 60%".
RISK_ALERT_THRESHOLD = 0.6

EVALUATIONS_DEFAULT_LIMIT = 20
EVALUATIONS_MAX_LIMIT = 100
EVAL_REPORT_SCHEMA = "eval-report.v1"

AUDIT_LOGS_DEFAULT_LIMIT = 50
AUDIT_LOGS_MAX_LIMIT = 200
# run_id is a single directory name: no separators, no leading dot — this
# blocks path traversal out of EVALUATIONS_DIR at the validation layer.
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


# --- Response models (None-safe: predicted_label may be NULL) -----------------


class SignalOut(BaseModel):
    feature_name: str
    contribution: float
    direction: str


class LastContactOut(BaseModel):
    at: str
    status: str
    channel: str
    advisor_id: int
    advisor_name: str


class FactOut(BaseModel):
    name: str
    label: str
    unit: str
    value: float
    class_median: float | None = None
    class_size: int | None = None


class PredictionOut(BaseModel):
    code_module: str
    code_presentation: str
    student_key: str
    split: str
    risk_score: float | None = None
    predicted_label: int | None = None
    threshold: float | None = None
    uncertainty: float | None = None
    status: str
    review_reason: str | None = None
    model_version: str
    snapshot_version: str
    cutoff_day: int
    top_signals: list[SignalOut] = Field(default_factory=list)
    # Thống kê hành vi/học thuật GỐC của SV tại cutoff (features_json trong DB).
    features: dict[str, float | None] = Field(default_factory=dict)
    run_id: str
    scored_at: Any = None
    # Action-first data (services/action_data.py).
    reasons: list[str] = Field(default_factory=list)
    last_contact: LastContactOut | None = None
    facts: list[FactOut] = Field(default_factory=list)
    # False: the three fields above could not be read; do not show them as "none".
    action_data_available: bool = True


class PredictionPageOut(BaseModel):
    items: list[PredictionOut]
    total: int
    limit: int
    offset: int


class ActivityDayOut(BaseModel):
    day: int
    clicks: int


class ActivityWeekOut(BaseModel):
    label: str
    from_day: int
    to_day: int
    clicks: int
    days_active: int
    class_p25: float | None = None
    class_median: float | None = None
    class_p75: float | None = None
    class_median_days_active: float | None = None


class ActivitySubmissionOut(BaseModel):
    assessment_type: str
    assessment_day: int
    submitted_day: int | None = None
    score: int | None = None
    weight: int | None = None
    status: str  # submitted | not_submitted
    class_median_score: float | None = None


class ActivityCategoryOut(BaseModel):
    category: str
    clicks: int


class ActivitySummaryOut(BaseModel):
    clicks: int
    class_median_clicks: float | None
    days_active: int
    class_median_days_active: float | None
    avg_score: float | None
    class_median_avg_score: float | None
    submitted: int
    due: int
    class_median_submitted: float | None = None
    class_median_days_since_active: float | None = None


class PredictionActivityOut(BaseModel):
    # Raw OULAD behaviour stats for one student up to the day-27 cutoff (matches
    # ml-data CUTOFF_DAY), or up to the last streamed day — Student Profile cards.
    cutoff_day: int
    class_size: int = 0
    days: list[ActivityDayOut] = Field(default_factory=list)
    summary: ActivitySummaryOut | None = None
    daily: list[ActivityDayOut] = Field(default_factory=list)
    weeks: list[ActivityWeekOut] = Field(default_factory=list)
    submissions: list[ActivitySubmissionOut] = Field(default_factory=list)
    activity_breakdown: list[ActivityCategoryOut] = Field(default_factory=list)


class AdminLLMStatisticsOut(BaseModel):
    total_calls: int
    successful_calls: int
    validation_failed_calls: int
    api_error_calls: int
    success_rate: float | None
    average_success_latency_ms: float | None


class AdminBriefStatisticsOut(BaseModel):
    total: int
    accepted: int
    rejected: int
    awaiting_review: int
    reviewed: int
    with_llm_calls: int
    acceptance_rate: float | None
    llm_call_rate: float | None


class AdminDailyLLMPointOut(BaseModel):
    date: str
    total_calls: int
    successful_calls: int
    validation_failed_calls: int
    api_error_calls: int


class AdminDailyLLMOut(BaseModel):
    days: int
    timezone: str
    start_date: str
    end_date: str
    items: list[AdminDailyLLMPointOut]


class AdminStatisticsOut(BaseModel):
    scope: str
    generated_at: datetime
    llm: AdminLLMStatisticsOut
    briefs: AdminBriefStatisticsOut
    llm_daily: AdminDailyLLMOut


class ClassMetricOut(BaseModel):
    mean: float | None
    sample_size: int
    missing_count: int


class ClassMetricsOut(BaseModel):
    total_clicks: ClassMetricOut
    active_days: ClassMetricOut
    average_score: ClassMetricOut
    submitted_assignments: ClassMetricOut
    clicks_weeks_1_2: ClassMetricOut
    clicks_weeks_3_4: ClassMetricOut
    days_since_last_activity: ClassMetricOut


class ClassDayOut(BaseModel):
    day: int
    mean_clicks: float


class ClassStatisticsOut(BaseModel):
    code_module: str
    code_presentation: str
    cutoff_day: int
    student_count: int
    source: str
    includes_current_student: bool
    metrics: ClassMetricsOut
    daily: list[ClassDayOut]


class PredictionStatsOut(BaseModel):
    # flagged_total = count after ALL filters (incl. status); the four
    # per-status counts ignore the status param so the 4 cards always
    # render; above_threshold = scored rows with risk_score >= 0.6.
    flagged_total: int
    scored: int
    insufficient_data: int
    manual_review: int
    no_prediction: int
    above_threshold: int


class BriefGenerateRequest(BaseModel):
    code_module: str = Field(min_length=1, max_length=8)
    code_presentation: str = Field(min_length=1, max_length=8)
    student_key: str = Field(min_length=1, max_length=16)


class BriefReasonOut(BaseModel):
    text: str
    evidence_features: list[str] = Field(default_factory=list)


class BriefOut(BaseModel):
    brief_id: int
    code_module: str
    code_presentation: str
    student_key: str
    version: int
    status: str  # generated | fallback_review | unavailable
    summary: str
    reasons: list[BriefReasonOut] = Field(default_factory=list)
    support_suggestions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    model_name: str | None = None
    latency_ms: int | None = None
    created_at: str | None = None
    edited_at: str | None = None  # set after an advisor edit (content.edited_at)
    provisional: bool = False  # True for manual_review predictions
    review_status: str = 'awaiting_review'
    prediction_stale: bool = False


class BriefDecisionRequestBody(BaseModel):
    decision: str  # accepted | rejected (validated in-route for a 400)
    feedback: str | None = Field(default=None, max_length=MAX_FEEDBACK_LENGTH)


class BriefDecisionOut(BaseModel):
    brief_id: int
    decision: str
    decided_at: str
    feedback: str | None = None


class ChatSessionCreateRequest(BaseModel):
    code_module: str = Field(min_length=1, max_length=8)
    code_presentation: str = Field(min_length=1, max_length=8)
    student_key: str = Field(min_length=1, max_length=16)
    title: str | None = None


class ChatSessionOut(BaseModel):
    session_id: int
    student_key: str
    code_module: str
    code_presentation: str
    user_id: int
    title: str
    status: str
    brief_id: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    quick_prompts: list[str] = Field(default_factory=list)


class ChatMessageSendRequest(BaseModel):
    content: str = Field(min_length=1, max_length=4000)


class SuggestUpdateRequest(BaseModel):
    advisor_note: str = Field(min_length=1, max_length=2000)


class ChatMessageOut(BaseModel):
    message_id: int
    session_id: int
    role: str
    content: str
    cited_evidence: list[dict[str, Any]] = Field(default_factory=list)
    tokens_used: int = 0
    created_at: str | None = None


class ChatFinalizeBriefRequest(BaseModel):
    advisor_notes: str | None = None


class DependencyHealth(BaseModel):
    database: str
    llm: str
    oulad_cache: str = "ready"


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    dependencies: DependencyHealth


class EvaluationRunSummaryOut(BaseModel):
    run_id: str
    created_at: str | None = None
    subjects: list[str] = Field(default_factory=list)
    combined_summary: dict[str, int] = Field(default_factory=dict)
    overall_status: str  # pass | warn | fail
    reports_available: list[str] = Field(default_factory=list)


class EvaluationListOut(BaseModel):
    runs: list[EvaluationRunSummaryOut]
    total: int
    limit: int


class EvaluationDetailOut(BaseModel):
    run_id: str
    created_at: str | None = None
    reports: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvaluationRunStartedOut(BaseModel):
    run_id: str
    status: str  # "started"


class EvaluationRunStatusOut(BaseModel):
    status: str  # idle | running | done | error
    run_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    summary: dict[str, int] | None = None


class AuditLogOut(BaseModel):
    log_id: int
    at: str | None = None
    user_id: int | None = None
    actor_email: str | None = None
    actor_name: str | None = None
    action: str
    entity: str
    entity_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AuditLogListOut(BaseModel):
    logs: list[AuditLogOut]
    total: int
    limit: int
    offset: int = 0
    actions: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)


def _parse_top_signals(raw: str | None) -> list[SignalOut]:
    """Parse ``top_signals_json`` defensively — never crash serialization."""
    if not raw:
        return []
    try:
        signals = json.loads(raw)
    except json.JSONDecodeError:
        return []
    parsed: list[SignalOut] = []
    for signal in signals if isinstance(signals, list) else []:
        if not isinstance(signal, dict):
            continue
        try:
            parsed.append(
                SignalOut(
                    feature_name=str(signal["feature_name"]),
                    contribution=float(signal["contribution"]),
                    direction=str(signal["direction"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return parsed


def _parse_features(raw: str | None) -> dict[str, float | None]:
    """Parse ``features_json`` defensively — never crash serialization."""
    if not raw:
        return {}
    try:
        features = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(features, dict):
        return {}
    parsed: dict[str, float | None] = {}
    for name, value in features.items():
        if not isinstance(name, str):
            continue
        if value is None:
            parsed[name] = None
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed[name] = float(value)
    return parsed


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    """Read a JSON file defensively — ``None`` for missing/corrupt/non-dict."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _is_valid_run_id(run_id: str) -> bool:
    """Only ``[A-Za-z0-9._-]``, no leading dot — blocks path traversal."""
    return bool(run_id) and not run_id.startswith(".") and bool(
        _RUN_ID_RE.fullmatch(run_id)
    )


def _load_manifest(run_dir: Path) -> dict[str, Any] | None:
    """Return a valid eval-report manifest or ``None`` (run is skipped)."""
    manifest = _read_json_dict(run_dir / "manifest.json")
    if manifest is None or manifest.get("schema_version") != EVAL_REPORT_SCHEMA:
        return None
    if not isinstance(manifest.get("run_id"), str) or not manifest["run_id"]:
        return None
    return manifest


def _load_scorecard(path: Path) -> dict[str, Any] | None:
    """Return a scorecard dict (with a string ``subject``) or ``None``."""
    card = _read_json_dict(path)
    if card is None or not isinstance(card.get("subject"), str):
        return None
    return card


def _combined_summary(scorecards: list[dict[str, Any]]) -> dict[str, int]:
    """Sum the per-scorecard summaries into one combined tally."""
    keys = ("total", "pass", "warn", "fail", "skipped")
    combined = dict.fromkeys(keys, 0)
    for card in scorecards:
        summary = card.get("summary")
        summary = summary if isinstance(summary, dict) else {}
        for key in keys:
            value = summary.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                combined[key] += value
    return combined


def _overall_status(summary: dict[str, int]) -> str:
    """fail if any check failed, warn if any warned, otherwise pass."""
    if summary.get("fail", 0) > 0:
        return "fail"
    if summary.get("warn", 0) > 0:
        return "warn"
    if summary.get("pass", 0) == 0:
        return "skipped"
    return "pass"


def _scan_runs(root: Path) -> list[dict[str, Any]]:
    """Scan ``root`` for valid evaluation runs (corrupt subdirs are skipped).

    Never raises for a missing/unreadable root: the caller decides whether
    that is a 404/empty-list situation, not a crash.
    """
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    runs: list[dict[str, Any]] = []
    for entry in entries:
        if not entry.is_dir():
            continue
        manifest = _load_manifest(entry)
        if manifest is None:
            continue
        scorecards: list[dict[str, Any]] = []
        available: list[str] = []
        try:
            report_paths = sorted(entry.glob("eval_*.json"))
        except OSError:
            report_paths = []
        for path in report_paths:
            card = _load_scorecard(path)
            if card is not None:
                scorecards.append(card)
                available.append(path.name)
        subjects = manifest.get("subjects")
        if not isinstance(subjects, list):
            subjects = [
                card["subject"] for card in scorecards
            ]
        subjects = [s for s in subjects if isinstance(s, str)]
        summary = _combined_summary(scorecards)
        created_at = manifest.get("created_at")
        runs.append(
            {
                "run_id": manifest["run_id"],
                "created_at": (
                    created_at if isinstance(created_at, str) else None
                ),
                "subjects": subjects,
                "combined_summary": summary,
                "overall_status": _overall_status(summary),
                "reports_available": available,
            }
        )
    return runs


def _to_out(record: MLPredictionRecord) -> PredictionOut:
    return PredictionOut(
        code_module=record.code_module,
        code_presentation=record.code_presentation,
        student_key=record.student_key,
        split=record.split,
        risk_score=record.risk_score,
        predicted_label=record.predicted_label,
        threshold=record.threshold,
        uncertainty=record.uncertainty,
        status=record.status,
        review_reason=record.review_reason,
        model_version=record.model_version,
        snapshot_version=record.snapshot_version,
        cutoff_day=record.cutoff_day,
        top_signals=_parse_top_signals(record.top_signals_json),
        features=_parse_features(record.features_json),
        run_id=record.run_id,
        scored_at=record.scored_at.isoformat() if record.scored_at else None,
    )


def create_app(
    settings: BackendSettings | None = None, llm_service: Any = None
) -> FastAPI:
    """Build the FastAPI application.

    Settings are loaded once at startup; an invalid configuration fails fast
    here instead of at request time. Pass an explicit ``settings`` in tests.
    ``llm_service`` injects a (fake) LLM for tests; when omitted the shared
    ``get_llm_service()`` is resolved lazily on first brief generation.
    """
    if settings is None:
        settings = BackendSettings.from_environment()
    validate_auth_settings(settings)
    if settings.demo_control_enabled and settings.app_env not in {"development", "local", "test"}:
        raise ValueError("DEMO_CONTROL_ENABLED is allowed only in development/local/test.")
    demo_control = DemoControl() if settings.demo_control_enabled else None

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    _session_factory: sessionmaker[Session] | None = None
    if settings.database_url:
        _session_factory = get_session_factory(settings)

    def reconcile_assignments() -> None:
        if _session_factory is not None:
            with _session_factory.begin() as session:
                assign_unassigned(session, settings.current_presentation)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        async def warm_cache() -> None:
            try:
                await asyncio.to_thread(warm_oulad_cache, settings.oulad_data_dir)
            except Exception:  # Missing data must not prevent startup.
                logger.exception("OULAD cache warm-up failed")
                _app.state.oulad_cache = "unavailable"
            else:
                _app.state.oulad_cache = "ready"

        async def reconcile_periodically() -> None:
            while True:
                await asyncio.sleep(30)
                try:
                    await asyncio.to_thread(reconcile_assignments)
                except SQLAlchemyError:
                    logger.exception("Automatic advisor assignment failed")

        async def evaluate_alerts_periodically() -> None:
            while True:
                await asyncio.sleep(settings.monitoring_alert_interval_seconds)
                try:
                    await asyncio.to_thread(monitoring_alerts.run, settings, _session_factory)
                except Exception:  # monitoring must never stop the API
                    logger.exception("Periodic monitoring alert evaluation failed")

        task = None
        if _session_factory is not None and settings.oulad_data_dir:
            try:
                def fill_mapping() -> None:
                    assert _session_factory is not None
                    with _session_factory.begin() as session:
                        fill_person_mapping(session, settings.oulad_data_dir)
                await asyncio.to_thread(fill_mapping)
            except (SQLAlchemyError, OSError, ValueError, KeyError):
                logger.exception("Student mapping initialization failed")
                raise
        if settings.auto_assignment_enabled and _session_factory is not None:
            try:
                await asyncio.to_thread(reconcile_assignments)
            except SQLAlchemyError:
                logger.exception("Initial automatic advisor assignment failed")
            task = asyncio.create_task(reconcile_periodically())
        _app.state.oulad_cache = "warming" if settings.oulad_data_dir else "ready"
        warm_task = asyncio.create_task(warm_cache()) if settings.oulad_data_dir else None
        alerts_task = (
            asyncio.create_task(evaluate_alerts_periodically())
            if _session_factory is not None and settings.monitoring_alert_interval_seconds > 0
            else None
        )
        try:
            yield
        finally:
            if alerts_task is not None:
                alerts_task.cancel()
                with suppress(asyncio.CancelledError):
                    await alerts_task
            if warm_task is not None:
                warm_task.cancel()
                with suppress(asyncio.CancelledError):
                    await warm_task
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    authorization = Authorization(_session_factory, settings.current_presentation)
    app = FastAPI(
        lifespan=lifespan,
        dependencies=[Depends(authorization.authorize)],
        title=API_TITLE,
        description=API_DESCRIPTION,
        version=__version__,
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.settings = settings
    app.state.oulad_cache = "ready"
    metrics = MetricsCollector()
    for status in ("ok", "validation_failed", "api_error"):
        for operation in ("brief", "chat", "finalize"):
            metrics.increment("learnguard_llm_calls_total", operation, status, amount=0)
    for status in (STATUS_GENERATED, STATUS_FALLBACK_REVIEW, STATUS_UNAVAILABLE):
        metrics.increment("learnguard_briefs_total", status, amount=0)
    for action in ("accept", "reject"):
        metrics.increment("learnguard_decisions_total", action, amount=0)
    for field_name in (
        "chat_message", "chat_title", "advisor_notes", "brief_edit", "decision_feedback"
    ):
        metrics.increment("learnguard_prompt_injection_refusals_total", field_name, amount=0)

    if settings.active_llm_fault_mode and demo_control is None:
        llm_service = FaultInjectingLLM(settings.active_llm_fault_mode)
        logger.warning(
            "LLM FAULT INJECTION IS ON (mode=%s): no real LLM is called.",
            settings.active_llm_fault_mode,
        )

    auth = AuthenticationService(settings, _session_factory)
    app.add_middleware(AuthenticationMiddleware, auth=auth)
    if demo_control is not None:
        app.add_middleware(DemoOutageMiddleware, control=demo_control)

        def demo_actor(request: Request, actor: Actor) -> None:
            require_local(request)
            if actor.role != "admin":
                raise HTTPException(403, "admin_required")

        @app.get("/demo-control", dependencies=[Depends(demo_actor)], include_in_schema=False)
        def demo_status() -> dict[str, Any]:
            return demo_control.snapshot()

        @app.post("/demo-control", dependencies=[Depends(demo_actor)], include_in_schema=False)
        def demo_change(body: DemoChange) -> dict[str, Any]:
            result = demo_control.change(body)
            logger.warning("Local demo state changed: llm=%s api_outage=%s", result["llm_mode"], result["api_outage"])
            return result

        @app.post("/demo-control/reset", dependencies=[Depends(demo_actor)], include_in_schema=False)
        def demo_reset() -> dict[str, Any]:
            logger.warning("Local demo faults reset")
            return demo_control.reset()

    # The advisor SPA (frontend repo, default Vite origin) calls this API
    # cross-origin. Origins are configurable; "*" is deliberately not used.
    allowed_origins = [
        origin.strip()
        for origin in settings.cors_origins.split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "PUT", "PATCH", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["Content-Disposition", "X-Request-ID"],
        max_age=600,
    )
    # Added last so it is outermost and also counts auth rejections.
    app.add_middleware(MetricsMiddleware, metrics=metrics)
    app.add_middleware(RequestContextMiddleware)
    install_database_error_handlers(app)
    app.add_exception_handler(StarletteHTTPException, authorization.handle_http_error)
    register_advisor_workflow(app, _session_factory, settings.current_presentation, settings.demo_clock)
    register_my_students(app, settings, _session_factory)
    register_work_board(app, settings, _session_factory)
    register_insights(app, settings, _session_factory)
    register_feedback_loop(app, settings, _session_factory)
    register_monitoring(app, settings, _session_factory)
    register_support_routes(app, _session_factory)
    register_stream(app, _session_factory)

    @app.post("/auth/login", response_model=TokenResponse, tags=["auth"])
    def login(body: LoginRequest, request: Request) -> TokenResponse:
        return auth.login(
            body.email, body.password.get_secret_value(),
            request.client.host if request.client else "",
        )

    @app.get("/auth/me", response_model=CurrentUserResponse, tags=["auth"])
    def current_user(actor: Actor) -> CurrentUserResponse:
        return CurrentUserResponse(
            user_id=actor.user_id,
            email=actor.email,
            role=actor.role,
            display_name=actor.display_name,
        )

    def _repositories() -> tuple[
        SQLMLPredictionRepository, SQLAuditLogRepository
    ]:
        if _session_factory is None:
            raise HTTPException(
                status_code=503,
                detail="database_not_configured (set DATABASE_URL)",
            )
        return (
            SQLMLPredictionRepository(_session_factory),
            SQLAuditLogRepository(_session_factory),
        )

    def _brief_repositories() -> tuple[
        SQLBriefRepository,
        SQLDecisionRepository,
        SQLLLMCallRepository,
    ]:
        if _session_factory is None:
            raise HTTPException(
                status_code=503,
                detail="database_not_configured (set DATABASE_URL)",
            )
        return (
            SQLBriefRepository(_session_factory),
            SQLDecisionRepository(_session_factory),
            SQLLLMCallRepository(_session_factory),
        )

    def _chat_repositories() -> tuple[
        SQLChatRepository,
        SQLMLPredictionRepository,
        SQLBriefRepository,
        SQLAuditLogRepository,
    ]:
        if _session_factory is None:
            raise HTTPException(
                status_code=503,
                detail="database_not_configured (set DATABASE_URL)",
            )
        return (
            SQLChatRepository(_session_factory),
            SQLMLPredictionRepository(_session_factory),
            SQLBriefRepository(_session_factory),
            SQLAuditLogRepository(_session_factory),
        )

    # M8: the brief service uses the shared LLM unless a test fake or the
    # fault switch is injected. Without a configured LLM, briefs and chat
    # degrade to explicit fallbacks instead of erroring.
    llm_configured = (
        llm_service is not None
        or bool(settings.llm_api_key or settings.llm_fallback_model)
    )
    demo_resolver = DemoLLMResolver(demo_control, llm_service, llm_configured) if demo_control else None
    brief_service = AdvisorBriefService(llm=llm_service, llm_resolver=demo_resolver)
    chat_service = AdvisorChatService(
        llm=llm_service if llm_configured else UnconfiguredLLM(),
        llm_resolver=demo_resolver,
        max_history_pairs=settings.chat_history_window_pairs,
        max_input_tokens=settings.llm_max_input_tokens,
    )

    def _save_llm_call(record: LLMCallRecord, operation: str) -> None:
        if record.model == "unconfigured" and settings.llm_model:
            record.model = settings.llm_model
        _brief_repositories()[2].save(record)
        metrics.increment("learnguard_llm_calls_total", operation, record.status)

    def _save_brief_llm_call(
        result: Any, brief_id: int | None, operation: str
    ) -> None:
        metrics.increment("learnguard_briefs_total", result.status)
        if not result.llm_attempted:
            return
        _save_llm_call(
            LLMCallRecord(
                call_id=None,
                brief_id=brief_id,
                model=result.model_name or "unconfigured",
                latency_ms=result.latency_ms or 0,
                status=_llm_call_status(result),
                cost_usd=result.cost_usd,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            ),
            operation,
        )

    def _refuse_prompt_injection(
        actor: Principal,
        field_name: str,
        texts: list[str | None],
        entity: str,
        entity_id: str | None,
    ) -> None:
        """Refuse (400) and audit free text that looks like prompt injection.
        The audit payload never contains the text itself."""
        for value in texts:
            rule = detect_prompt_injection(value)
            if rule is None:
                continue
            _repositories()[1].append(
                _audit_event(
                    actor,
                    action="prompt_injection_refused",
                    entity_id=entity_id,
                    entity=entity,
                    payload={"field": field_name, "rule": rule, "length": len(value or "")},
                )
            )
            metrics.increment("learnguard_prompt_injection_refusals_total", field_name)
            raise HTTPException(status_code=400, detail=INJECTION_REFUSAL)

    @app.get('/admin/statistics', response_model=AdminStatisticsOut, tags=['admin'],
             summary='All-time LLM and brief review statistics for administrators')
    def admin_statistics(actor: Actor, days: Annotated[int, Query(ge=1, le=30)] = 7):
        if actor.role != 'admin':
            raise HTTPException(status_code=403, detail='admin_required')
        if _session_factory is None:
            raise HTTPException(status_code=503, detail='database_not_configured')
        return AdminStatisticsOut(**build_admin_statistics(_session_factory, days))

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics(request: Request) -> PlainTextResponse:
        """Internal scraper endpoint (api:8000/metrics), hidden from proxies."""
        if any(name in request.headers for name in PROXY_HEADERS):
            raise HTTPException(status_code=404, detail="Not Found")
        predictions: dict[str, int] | None = None
        if _session_factory is not None:
            try:
                predictions = dict.fromkeys(PREDICTION_STATUSES, 0)
                predictions.update(
                    SQLMLPredictionRepository(_session_factory).count_by_status()
                )
            except Exception:  # a scrape must not fail on DB errors
                logger.exception("[METRICS] Could not count predictions.")
                predictions = None
        return PlainTextResponse(
            metrics.render(predictions),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    def _audit_evaluation(
        actor: Principal, action: str, entity_id: str | None, payload: dict[str, Any]
    ) -> None:
        """Best-effort audit for the read-only evaluation endpoints.

        EVALUATIONS_DIR is filesystem-only, so /evaluations works without a
        database; when no DB is configured the audit entry is skipped
        instead of failing the request.
        """
        if _session_factory is None:
            return
        SQLAuditLogRepository(_session_factory).append(
            _audit_event(
                actor,
                action=action,
                entity_id=entity_id,
                entity="evaluation",
                payload=payload,
            )
        )

    def _evaluations_root() -> Path:
        if not settings.evaluations_dir:
            raise HTTPException(
                status_code=503,
                detail="evaluations_dir_not_configured (set EVALUATIONS_DIR)",
            )
        return Path(settings.evaluations_dir)

    def _oulad_data_dir() -> Path:
        """Raw OULAD CSV dir for /predictions/.../activity (503 when unset
        or the directory does not exist)."""
        if not settings.oulad_data_dir:
            raise HTTPException(
                status_code=503,
                detail="oulad_data_not_configured (set OULAD_DATA_DIR)",
            )
        data_dir = Path(settings.oulad_data_dir)
        if not data_dir.is_dir():
            raise HTTPException(
                status_code=503,
                detail="oulad_data_not_configured (directory not found)",
            )
        return data_dir

    @app.get(
        "/health",
        response_model=HealthResponse,
        tags=["ops"],
        summary="Liveness and dependency configuration status",
    )
    def health() -> HealthResponse:
        database = REACHABLE if _session_factory is not None else NOT_CONFIGURED
        if _session_factory is not None:
            try:
                with _session_factory() as session:
                    session.execute(text("SELECT 1"))
            except Exception:  # noqa: BLE001 — health must never raise
                database = UNREACHABLE
        return HealthResponse(
            status="ok",
            app=API_TITLE,
            version=__version__,
            dependencies=DependencyHealth(
                database=database,
                oulad_cache=app.state.oulad_cache,
                llm=(
                    CONFIGURED
                    if settings.llm_api_key or settings.llm_fallback_model
                    else NOT_CONFIGURED
                ),
            ),
        )

    @app.get(
        "/evaluations",
        response_model=EvaluationListOut,
        tags=["evaluations"],
        summary="List published evaluation runs (read-only scorecards)",
    )
    def list_evaluations(
        actor: Actor,
        limit: Annotated[
            int, Query(ge=1, le=EVALUATIONS_MAX_LIMIT)
        ] = EVALUATIONS_DEFAULT_LIMIT,
    ) -> EvaluationListOut:
        root = _evaluations_root()
        runs = _scan_runs(root)
        runs.sort(
            key=lambda run: run["created_at"] or "", reverse=True
        )
        _audit_evaluation(
            actor,
            action="evaluation_list",
            entity_id=None,
            payload={
                "limit": limit,
                "total": len(runs),
                "returned": min(len(runs), limit),
            },
        )
        return EvaluationListOut(
            runs=[EvaluationRunSummaryOut(**run) for run in runs[:limit]],
            total=len(runs),
            limit=limit,
        )

    @app.post(
        "/evaluations/run",
        response_model=EvaluationRunStartedOut,
        status_code=202,
        tags=["evaluations"],
        summary="Trigger one ml-data evaluation run in the background",
    )
    def run_evaluation(actor: Actor) -> EvaluationRunStartedOut:
        _evaluations_root()  # 503 evaluations_dir_not_configured when empty
        try:
            run_id = eval_runner.start_run(
                {
                    "ml_repo_dir": settings.ml_repo_dir,
                    "learnguard_bin": settings.ml_eval_learnguard_bin,
                    "model_dir": settings.ml_eval_model_dir,
                    "preprocessing_dir": settings.ml_eval_preprocessing_dir,
                    "pg_dsn": settings.ml_eval_pg_dsn or settings.database_url,
                    "judge_sample": settings.eval_judge_sample,
                    "evaluations_dir": settings.evaluations_dir,
                }
            )
        except eval_runner.EvaluationAlreadyRunning as exc:
            raise HTTPException(
                status_code=409, detail="evaluation_already_running"
            ) from exc
        except eval_runner.RunnerNotConfigured as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        _audit_evaluation(
            actor,
            action="evaluation_run",
            entity_id=run_id,
            payload={"trigger": "ui", "judge_sample": settings.eval_judge_sample},
        )
        return EvaluationRunStartedOut(run_id=run_id, status="started")

    # Declared BEFORE /evaluations/{run_id} so "run-status" is never
    # captured by the {run_id} path parameter.
    @app.get(
        "/evaluations/run-status",
        response_model=EvaluationRunStatusOut,
        tags=["evaluations"],
        summary="Status of the latest UI-triggered evaluation run",
    )
    def run_evaluation_status() -> EvaluationRunStatusOut:
        return EvaluationRunStatusOut(**eval_runner.get_state())

    @app.get(
        "/evaluations/{run_id}",
        response_model=EvaluationDetailOut,
        tags=["evaluations"],
        summary="Full scorecards for one evaluation run, keyed by subject",
    )
    def get_evaluation(run_id: str, actor: Actor) -> EvaluationDetailOut:
        if not _is_valid_run_id(run_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    "invalid_run_id (only [A-Za-z0-9._-], no leading dot)"
                ),
            )
        run_dir = _evaluations_root() / run_id
        manifest = _load_manifest(run_dir)
        if manifest is None:
            raise HTTPException(status_code=404, detail="evaluation_not_found")
        reports: dict[str, dict[str, Any]] = {}
        for path in sorted(run_dir.glob("eval_*.json")):
            card = _load_scorecard(path)
            if card is not None:
                subject = card["subject"]
                reports[subject] = card
        _audit_evaluation(
            actor,
            action="evaluation_read",
            entity_id=run_id,
            payload={"subjects": sorted(reports)},
        )
        created_at = manifest.get("created_at")
        return EvaluationDetailOut(
            run_id=str(manifest["run_id"]),
            created_at=created_at if isinstance(created_at, str) else None,
            reports=reports,
        )

    @app.get(
        "/predictions",
        response_model=PredictionPageOut,
        tags=["advisor"],
        summary="Paginated prediction list for the advisor review queue",
    )
    def list_predictions(
        actor: Actor,
        status: Annotated[str | None, Query(description="4-value status filter")] = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        order_by: Annotated[
            str, Query(description="risk_score | uncertainty | scored_at")
        ] = "risk_score",
        order: Annotated[
            str | None, Query(description="Alias of order_by (accepted for convenience)")
        ] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        offset: Annotated[int, Query(ge=0)] = 0,
        assigned: Annotated[
            str | None, Query(description="'me': only students assigned to me")
        ] = None,
    ) -> PredictionPageOut:
        assigned_to = assigned_filter(assigned, actor)
        prediction_repo, audit_repo = _repositories()
        try:
            page: PredictionPage = prediction_repo.list(
                status=status,
                code_module=code_module,
                code_presentation=code_presentation,
                order_by=order or order_by,
                limit=limit,
                offset=offset,
                assigned_to=assigned_to,
                term=advisor_term(actor, settings.current_presentation),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        audit_repo.append(
            _audit_event(
                actor,
                action="prediction_list",
                entity_id=None,
                payload={
                    "status": status,
                    "code_module": code_module,
                    "code_presentation": code_presentation,
                    "order_by": order_by,
                    "limit": limit,
                    "offset": offset,
                    "assigned": assigned,
                    "returned": len(page.items),
                },
            )
        )
        result = PredictionPageOut(
            items=_with_action_data(page.items, actor),
            total=page.total,
            limit=page.limit,
            offset=page.offset,
        )
        return _advisor_prediction_response(result, actor)

    def _advisor_prediction_response(result, actor):
        if actor.role != "advisor":
            return result
        data = result.model_dump(mode="json")
        items = data.get("items", [data])
        for item in items:
            band = risk_band(item.get("risk_score"), item.get("threshold")) if item["status"] == "scored" else "unknown"
            item["risk_level"] = {"at_or_above_threshold": "Cao", "near_threshold": "Trung bình",
                                  "below_threshold": "Thấp", "unknown": "Cần xem xét thủ công"}[band]
            for field in ("risk_score", "threshold", "uncertainty", "model_version", "snapshot_version",
                          "top_signals", "run_id", "predicted_label", "split"):
                item.pop(field, None)
        return JSONResponse(data)

    def _with_action_data(records, actor) -> list[PredictionOut]:
        assert _session_factory is not None  # records were read through it
        try:
            with _session_factory() as session:
                data = action_data(
                    session, list(records), user_id=actor.user_id,
                    window_days=settings.priority_contacted_suppress_days,
                )
        except SQLAlchemyError as exc:
            # The queue and profile must keep working without these extras.
            logging.getLogger("learnguard_backend.api").warning(
                "[ACTION_DATA] unavailable (%s)", type(exc).__name__
            )
            return [
                _to_out(record).model_copy(update={"action_data_available": False})
                for record in records
            ]
        return [
            _to_out(record).model_copy(update={
                "reasons": extra["reasons"],
                "last_contact": (LastContactOut(**extra["last_contact"])
                                 if extra["last_contact"] else None),
                "facts": [FactOut(**fact) for fact in extra["facts"]],
            })
            for record in records
            for extra in (data[(record.code_module, record.code_presentation,
                                record.student_key)],)
        ]

    def _current_brief_out(row):
        result = _to_brief_out(row)
        repo, _ = _repositories()
        prediction = repo.get(row.code_module, row.code_presentation, row.student_key)
        source_run = (row.content or {}).get('prediction_run_id')
        if prediction and source_run and source_run != prediction.run_id:
            result.prediction_stale = True
        return result

    @app.get('/predictions/{code_module}/{code_presentation}/class-statistics',
             response_model=ClassStatisticsOut, tags=['advisor'],
             summary='Point-in-time learning averages for the entire active class')
    def class_statistics(code_module: str, code_presentation: str, actor: Actor,
                         cutoff_day: Annotated[int, Query(ge=0, le=55)] = 27):
        try:
            result = build_class_statistics(_oulad_data_dir(), code_module, code_presentation, cutoff_day)
        except ClassNotFound as exc:
            raise HTTPException(status_code=404, detail='class_not_found') from exc
        except CutoffOutOfRange as exc:
            raise HTTPException(status_code=422, detail='cutoff_day_out_of_range') from exc
        except OSError as exc:
            raise HTTPException(status_code=503, detail='class_statistics_data_unavailable') from exc
        _repositories()[1].append(_audit_event(
            actor, action='class_statistics', entity_id=f'{code_module}/{code_presentation}',
            payload={'cutoff_day': cutoff_day, 'student_count': result['student_count']},
        ))
        return ClassStatisticsOut(**result)

    # Declared BEFORE /predictions/{code_module}/... so the literal
    # "stats" segment is never captured by a path parameter.
    @app.get('/predictions/{code_module}/{code_presentation}/{student_key}/brief', response_model=BriefOut | None, tags=['advisor'])
    def latest_brief(code_module: str, code_presentation: str, student_key: str, actor: Actor):
        brief_repo, _, _ = _brief_repositories()
        row = brief_repo.latest(code_module, code_presentation, student_key)
        _, audit_repo = _repositories()
        audit_repo.append(_audit_event(actor, action='brief_read', entity_id=str(row.brief_id) if row else None, payload={}, entity='brief'))
        return _current_brief_out(row) if row else None

    @app.get(
        "/predictions/stats",
        response_model=PredictionStatsOut,
        tags=["advisor"],
        summary="Aggregate prediction counts for the dashboard stat cards",
    )
    def prediction_stats(
        actor: Actor,
        status: Annotated[
            str | None, Query(description="Optional status filter: "
                                        "only narrows flagged_total")
        ] = None,
        code_module: Annotated[str | None, Query(max_length=8)] = None,
        code_presentation: Annotated[str | None, Query(max_length=8)] = None,
        assigned: str | None = None,
    ) -> PredictionStatsOut:
        assigned_to = assigned_filter(assigned, actor)
        prediction_repo, audit_repo = _repositories()
        try:
            stats: PredictionStats = prediction_repo.stats(
                status=status,
                code_module=code_module,
                code_presentation=code_presentation,
                threshold=None,
                assigned_to=assigned_to,
                term=advisor_term(actor, settings.current_presentation),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        audit_repo.append(
            _audit_event(
                actor,
                action="prediction_stats",
                entity_id=None,
                payload={
                    "status": status,
                    "code_module": code_module,
                    "code_presentation": code_presentation,
                    "flagged_total": stats.flagged_total,
                },
            )
        )
        return PredictionStatsOut(
            flagged_total=stats.flagged_total,
            scored=stats.scored,
            insufficient_data=stats.insufficient_data,
            manual_review=stats.manual_review,
            no_prediction=stats.no_prediction,
            above_threshold=stats.above_threshold,
        )

    @app.get(
        "/predictions/{code_module}/{code_presentation}/{student_key}",
        response_model=PredictionOut,
        tags=["advisor"],
        summary="Detail for one prediction (composite PK of ml_predictions)",
    )
    def get_prediction(
        code_module: str,
        code_presentation: str,
        student_key: str,
        actor: Actor,
    ) -> PredictionOut:
        prediction_repo, audit_repo = _repositories()
        record = prediction_repo.get(code_module, code_presentation, student_key)
        if record is None:
            raise HTTPException(status_code=404, detail="prediction_not_found")
        audit_repo.append(
            _audit_event(
                actor,
                action="prediction_detail",
                entity_id=record.student_key,
                payload={
                    "code_module": record.code_module,
                    "code_presentation": record.code_presentation,
                    "status": record.status,
                    "run_id": record.run_id,
                },
            )
        )
        return _advisor_prediction_response(_with_action_data([record], actor)[0], actor)

    def _rescoring():
        _repositories()  # shared database readiness check
        return RescoringService(_session_factory, settings)

    @app.post("/predictions/{code_module}/{code_presentation}/{student_key}/rescore", tags=["advisor"])
    def preview_rescore(code_module: str, code_presentation: str, student_key: str, actor: Actor):
        return _rescoring().preview((code_module, code_presentation, student_key), actor)

    @app.post("/predictions/{code_module}/{code_presentation}/{student_key}/rescore/{request_id}/confirm", tags=["advisor"])
    def confirm_rescore(code_module: str, code_presentation: str, student_key: str, request_id: str, actor: Actor):
        return _rescoring().confirm((code_module, code_presentation, student_key), request_id, actor)

    @app.get("/predictions/{code_module}/{code_presentation}/{student_key}/rescores", tags=["advisor"])
    def rescore_history(code_module: str, code_presentation: str, student_key: str, actor: Actor):
        return _rescoring().history((code_module, code_presentation, student_key))

    # Declared AFTER /predictions/{code_module}/{code_presentation}/
    # {student_key}: this route is one segment longer, so it never clashes
    # with the detail route's match.
    @app.get(
        "/predictions/{code_module}/{code_presentation}/{student_key}/activity",
        response_model=PredictionActivityOut,
        tags=["advisor"],
        summary=(
            "Raw OULAD behaviour stats for one student over the 4 weeks up "
            "to the day-27 cutoff (Student Profile cards)"
        ),
    )
    def get_prediction_activity(
        code_module: str,
        code_presentation: str,
        student_key: str,
        actor: Actor,
    ) -> PredictionActivityOut:
        data_dir = _oulad_data_dir()
        _, audit_repo = _repositories()
        # student_key is one-way sha256: reverse-map by hashing every
        # id_student enrolled in this presentation (student_keys.py).
        try:
            id_student = resolve_student_id(
                data_dir, code_module, code_presentation, student_key
            )
            if id_student is None:
                raise HTTPException(status_code=404, detail="student_not_found")
            activity = build_student_activity(
                data_dir, code_module, code_presentation, id_student
            )
        except OSError as exc:
            raise HTTPException(status_code=503, detail={
                "code": "ACTIVITY_DATA_UNAVAILABLE",
                "message": "Dữ liệu hoạt động hiện không khả dụng.",
            }) from exc
        audit_repo.append(
            _audit_event(
                actor,
                action="prediction_activity",
                entity_id=f"{code_module}/{code_presentation}/{student_key}",
                payload={
                    "code_module": code_module,
                    "code_presentation": code_presentation,
                    "cutoff_day": activity["cutoff_day"],
                    "total_clicks": sum(
                        week["clicks"] for week in activity["weeks"]  # type: ignore[attr-defined]
                    ),
                },
            )
        )
        return PredictionActivityOut(**activity)  # type: ignore[arg-type]

    @app.get(
        "/predictions/by-student/{student_key}",
        response_model=PredictionPageOut,
        tags=["advisor"],
        summary="All predictions for one pseudonymous student (may span modules)",
    )
    def list_predictions_for_student(
        student_key: str,
        actor: Actor,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = DEFAULT_PAGE_SIZE,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> PredictionPageOut:
        prediction_repo, audit_repo = _repositories()
        try:
            page = prediction_repo.list(
                student_key=student_key, order_by="scored_at",
                assigned_to=advisor_scope(actor),
                term=advisor_term(actor, settings.current_presentation),
                limit=limit, offset=offset,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        audit_repo.append(
            _audit_event(
                actor,
                action="prediction_student_lookup",
                entity_id=student_key,
                payload={"returned": len(page.items)},
            )
        )
        result = PredictionPageOut(
            items=_with_action_data(page.items, actor),
            total=page.total,
            limit=limit,
            offset=offset,
        )
        return _advisor_prediction_response(result, actor)

    @app.post(
        "/briefs/generate",
        response_model=BriefOut,
        tags=["advisor"],
        summary="Generate (or regenerate) an advisor brief for one prediction",
    )
    def generate_brief(body: BriefGenerateRequest, actor: Actor) -> BriefOut:
        authorization.require_student(actor, body.code_module, body.code_presentation, body.student_key)
        logger.info(
            "[API BRIEF] POST /briefs/generate: %s/%s/%s (llm_configured=%s)",
            body.code_module,
            body.code_presentation,
            body.student_key,
            llm_configured,
        )
        prediction_repo, audit_repo = _repositories()
        brief_repo, _, _ = _brief_repositories()
        record = prediction_repo.get(
            body.code_module, body.code_presentation, body.student_key
        )
        if record is None:
            raise HTTPException(status_code=404, detail="prediction_not_found")

        prediction_ref = (
            f"{record.code_module}/{record.code_presentation}/{record.student_key}"
        )
        # Minimal PII-free context only (hashed student_key, aggregates).
        if llm_configured or (demo_control is not None and demo_control.snapshot()["llm_mode"] != "off"):
            result = brief_service.generate(prediction_ref, build_context(record))
        else:
            result = brief_service.make_not_configured(
                prediction_ref, build_context(record)
            )

        content = _brief_content(result, actor)
        content["prediction_run_id"] = record.run_id
        citations = _cited_evidence(result)
        active = brief_repo.get_active(
            record.code_module, record.code_presentation, record.student_key
        )
        if active is not None:
            # Regenerate: version+1 on the same brief row (mock behaviour).
            row = brief_repo.bump_version(
                active.brief_id, active.version + 1, content, citations,  # type: ignore[arg-type]
                created_by=actor.user_id,
            )
        else:
            version = brief_repo.next_version(
                record.code_module,
                record.code_presentation,
                record.student_key,
            )
            row = brief_repo.insert(
                BriefRecord(
                    brief_id=None,
                    code_module=record.code_module,
                    code_presentation=record.code_presentation,
                    student_key=record.student_key,
                    version=version,
                    content=content,
                    citations=citations,
                    status="awaiting_review",
                    created_by=actor.user_id,
                )
            )

        _save_brief_llm_call(result, row.brief_id, "brief")
        audit_repo.append(
            _audit_event(
                actor,
                action="brief_generate",
                entity_id=str(row.brief_id),
                entity="brief",
                payload={
                    "code_module": record.code_module,
                    "code_presentation": record.code_presentation,
                    "student_key": record.student_key,
                    "version": row.version,
                    "generation_status": result.status,
                    "error_reason": result.error_reason,
                },
            )
        )
        return _current_brief_out(row)

    @app.get(
        "/briefs/{brief_id}",
        response_model=BriefOut,
        tags=["advisor"],
        summary="One advisor brief by id",
    )
    def get_brief(brief_id: int) -> BriefOut:
        brief_repo, _, _ = _brief_repositories()
        row = brief_repo.get(brief_id)
        if row is None:
            raise HTTPException(status_code=404, detail="brief_not_found")
        return _current_brief_out(row)

    @app.put(
        "/briefs/{brief_id}",
        response_model=BriefOut,
        tags=["advisor"],
        summary=(
            "Advisor edit of a brief's editable content (no version bump, "
            "evidence citations untouched)"
        ),
    )
    def edit_brief(brief_id: int, body: dict[str, Any], actor: Actor) -> BriefOut:
        """Save advisor edits in place.

        Version is NOT bumped (only regeneration creates a new version),
        ``status`` and the persisted ``citations`` column are untouched.
        The edit is recorded in ``content`` (edited_at/edited_by/source_history)
        and in ``audit_logs`` (action ``brief_edit``).
        """
        brief_repo, _, _ = _brief_repositories()
        _, audit_repo = _repositories()
        row = brief_repo.get(brief_id)
        if row is None:
            raise HTTPException(status_code=404, detail="brief_not_found")

        updates = _validated_brief_edits(body)
        if not updates:
            raise HTTPException(
                status_code=400,
                detail=(
                    "empty_edit_payload (supply at least one of: summary, "
                    "reasons, support_suggestions, limitations)"
                ),
            )

        _refuse_prompt_injection(
            actor,
            "brief_edit",
            [
                updates.get("summary"),
                *(reason["text"] for reason in updates.get("reasons", [])),
                *updates.get("support_suggestions", []),
                *updates.get("limitations", []),
            ],
            "brief",
            str(brief_id),
        )

        content = dict(row.content or {})
        content.update(updates)
        edited_at = datetime.now(timezone.utc).isoformat()
        content["edited_at"] = edited_at
        content["edited_by"] = actor.email
        content["edited_by_user_id"] = actor.user_id
        history = content.get("source_history")
        history = (
            [item for item in history if isinstance(item, str)]
            if isinstance(history, list)
            else []
        )
        if "advisor_edit" not in history:
            history.append("advisor_edit")
        content["source_history"] = history

        updated = brief_repo.update_content(brief_id, content)
        audit_repo.append(
            _audit_event(
                actor,
                action="brief_edit",
                entity_id=str(brief_id),
                entity="brief",
                payload={
                    "fields": sorted(updates),
                    "edited_at": edited_at,
                },
            )
        )
        return _current_brief_out(updated)

    @app.post(
        "/briefs/{brief_id}/decision",
        response_model=BriefDecisionOut,
        tags=["advisor"],
        summary="Record the advisor's accept/reject decision for a brief",
    )
    def decide_brief(
        brief_id: int, body: BriefDecisionRequestBody, actor: Actor
    ) -> BriefDecisionOut:
        if body.decision not in ("accepted", "rejected"):
            raise HTTPException(
                status_code=400,
                detail="invalid_decision (must be 'accepted' or 'rejected')",
            )
        brief_repo, decision_repo, _ = _brief_repositories()
        _, audit_repo = _repositories()
        row = brief_repo.get(brief_id)
        if row is None:
            raise HTTPException(status_code=404, detail="brief_not_found")

        if _current_brief_out(row).prediction_stale:
            raise HTTPException(409, 'brief_prediction_stale_regenerate_required')
        feedback = (body.feedback or "").strip() or None
        _refuse_prompt_injection(
            actor, "decision_feedback", [feedback], "brief", str(brief_id)
        )
        action = "accept" if body.decision == "accepted" else "reject"
        decision = decision_repo.save(
            DecisionRecord(
                decision_id=None,
                brief_id=brief_id,
                user_id=actor.user_id,
                action=action,
                feedback=feedback,
            )
        )
        metrics.increment("learnguard_decisions_total", action)
        brief_repo.set_status(brief_id, "accepted" if action == "accept" else "rejected")
        audit_repo.append(
            _audit_event(
                actor,
                action="brief_decision",
                entity_id=str(brief_id),
                entity="brief",
                payload={
                    "decision": body.decision,
                    "action": action,
                    "has_feedback": feedback is not None,
                },
            )
        )
        decided_at = decision.decided_at or datetime.now(timezone.utc)
        return BriefDecisionOut(
            brief_id=brief_id,
            decision=body.decision,
            decided_at=decided_at.isoformat(),
            feedback=decision.feedback,
        )

    # --- Interactive Advisor Chatbot Endpoints (/briefs/chat/...) ---------------

    def _build_chat_context_for(record: MLPredictionRecord) -> dict[str, Any]:
        data_dir: Path | None = None
        if settings.oulad_data_dir:
            p = Path(settings.oulad_data_dir)
            if p.is_dir():
                data_dir = p
        return build_chat_context(
            record,
            data_dir=data_dir,
            max_input_tokens=settings.llm_max_input_tokens,
        )

    @app.get(
        "/briefs/chat/quick-prompts",
        response_model=list[str],
        tags=["advisor", "chat"],
        summary="List recommended starter questions for advisor chat",
    )
    def list_quick_prompts() -> list[str]:
        return AdvisorChatService.get_quick_prompts()

    @app.post(
        "/briefs/chat/sessions",
        response_model=ChatSessionOut,
        tags=["advisor", "chat"],
        summary="Create or resume an active chat session for a student prediction",
    )
    def create_or_resume_chat_session(
        body: ChatSessionCreateRequest,
        actor: Actor,
    ) -> ChatSessionOut:
        authorization.require_student(actor, body.code_module, body.code_presentation, body.student_key)
        logger.info(
            "[API CHAT] POST /briefs/chat/sessions: student=%s (%s-%s)",
            body.student_key,
            body.code_module,
            body.code_presentation,
        )
        chat_repo, pred_repo, _, audit_repo = _chat_repositories()
        prediction = pred_repo.get(
            body.code_module, body.code_presentation, body.student_key
        )
        if prediction is None:
            raise HTTPException(status_code=404, detail="prediction_not_found")

        _refuse_prompt_injection(
            actor, "chat_title", [body.title], "chat_session", None
        )
        context = _build_chat_context_for(prediction)
        session_title = body.title or f"Tư vấn SV {body.student_key} ({body.code_module}-{body.code_presentation})"
        session_record = ChatSessionRecord(
            session_id=None,
            student_key=body.student_key,
            code_module=body.code_module,
            code_presentation=body.code_presentation,
            user_id=actor.user_id,
            title=session_title,
            status="active",
        )

        session_obj, created = chat_repo.get_or_create_active_session(session_record)

        if created:
            audit_repo.append(
                _audit_event(
                    actor,
                    action="chat_session_create",
                    entity_id=str(session_obj.session_id),
                    entity="chat_session",
                    payload={
                        "code_module": body.code_module,
                        "code_presentation": body.code_presentation,
                        "student_key": body.student_key,
                    },
                )
            )
        return _to_chat_session_out(session_obj, context)

    @app.get(
        "/briefs/chat/sessions/{session_id}",
        response_model=ChatSessionOut,
        tags=["advisor", "chat"],
        summary="Get details of a chat session",
    )
    def get_chat_session(session_id: int, actor: Actor) -> ChatSessionOut:
        chat_repo, pred_repo, _, _ = _chat_repositories()
        session = _owned_chat_session(chat_repo, session_id, actor)
        prediction = pred_repo.get(
            session.code_module, session.code_presentation, session.student_key
        )
        context = _build_chat_context_for(prediction) if prediction is not None else None
        return _to_chat_session_out(session, context)

    @app.get(
        "/briefs/chat/sessions/{session_id}/messages",
        response_model=list[ChatMessageOut],
        tags=["advisor", "chat"],
        summary="List messages in a chat session",
    )
    def list_chat_messages(
        session_id: int,
        actor: Actor,
        limit: Annotated[int, Query(description="Limit messages", ge=1, le=200)] = 50,
        offset: Annotated[int, Query(description="Offset", ge=0)] = 0,
    ) -> list[ChatMessageOut]:
        chat_repo, _, _, _ = _chat_repositories()
        _owned_chat_session(chat_repo, session_id, actor)
        messages = chat_repo.list_messages(session_id, limit=limit, offset=offset)
        return [_to_chat_message_out(m) for m in messages]

    @app.post(
        "/briefs/chat/sessions/{session_id}/messages",
        response_model=ChatMessageOut,
        tags=["advisor", "chat"],
        summary="Send a message to the advisor assistant and get a reply",
    )
    def send_chat_message(
        session_id: int,
        body: ChatMessageSendRequest,
        actor: Actor,
    ) -> ChatMessageOut:
        logger.info(
            "[API CHAT] POST /briefs/chat/sessions/%s/messages",
            session_id,
        )
        chat_repo, pred_repo, _, audit_repo = _chat_repositories()
        session = _owned_chat_session(chat_repo, session_id, actor)
        if session.status != "active":
            raise HTTPException(
                status_code=400,
                detail=f"chat_session_not_active (status is '{session.status}')",
            )

        prediction = pred_repo.get(
            session.code_module, session.code_presentation, session.student_key
        )
        if prediction is None:
            raise HTTPException(status_code=404, detail="prediction_not_found")

        # Refused text is never stored, so it cannot reach later LLM turns.
        _refuse_prompt_injection(
            actor, "chat_message", [body.content], "chat_session", str(session_id)
        )
        context = _build_chat_context_for(prediction)

        # 1. Store the advisor's message
        chat_repo.add_message(
            ChatMessageRecord(
                message_id=None,
                session_id=session_id,
                role="advisor",
                content=body.content,
                cited_evidence=[],
                tokens_used=0,
            )
        )

        # 2. Retrieve conversation history
        history = chat_repo.recent_messages(session_id, limit=2 * settings.chat_history_window_pairs + 1)

        # 3. Call chat service for assistant reply
        reply_content, cited_evidence, tokens_used, model_name = chat_service.reply(
            session_id=session_id,
            user_message=body.content,
            history=history,
            context=context,
            on_call=lambda record: _save_llm_call(record, "chat"),
        )

        # 4. Store the assistant's response
        assistant_msg = chat_repo.add_message(
            ChatMessageRecord(
                message_id=None,
                session_id=session_id,
                role="assistant",
                content=reply_content,
                cited_evidence=cited_evidence,
                tokens_used=tokens_used,
            )
        )

        # 5. Log audit trail
        audit_repo.append(
            _audit_event(
                actor,
                action="chat_message_turn",
                entity_id=str(session_id),
                entity="chat_session",
                payload={
                    "advisor_msg_length": len(body.content),
                    "reply_length": len(reply_content),
                    "provenance": chat_provenance(),
                    "model": model_name,
                    "tokens_used": tokens_used,
                },
            )
        )

        return _to_chat_message_out(assistant_msg)

    @app.post("/briefs/chat/sessions/{session_id}/suggest-update", tags=["advisor", "chat"])
    def suggest_chat_update(
        session_id: int, body: SuggestUpdateRequest, actor: Actor
    ) -> dict[str, Any]:
        if actor.role != "advisor":
            raise HTTPException(status_code=403, detail="forbidden")
        chat_repo, _, _, _ = _chat_repositories()
        _owned_chat_session(chat_repo, session_id, actor)
        if detect_prompt_injection(body.advisor_note):
            raise HTTPException(status_code=400, detail=INJECTION_REFUSAL)
        try:
            llm = chat_service._llm_service()
        except Exception:  # noqa: BLE001 - provider initialization may fail
            llm = None
        return suggest_update(body.advisor_note, llm)

    @app.post(
        "/briefs/chat/sessions/{session_id}/finalize-brief",
        response_model=BriefOut,
        tags=["advisor", "chat"],
        summary="Synthesize the chat session into an official Brief record",
    )
    def finalize_chat_to_brief(
        session_id: int,
        actor: Actor,
        body: ChatFinalizeBriefRequest | None = None,
    ) -> BriefOut:
        logger.info("[API CHAT] POST /briefs/chat/sessions/%s/finalize-brief", session_id)
        chat_repo, pred_repo, brief_repo, audit_repo = _chat_repositories()
        session = _owned_chat_session(chat_repo, session_id, actor)
        if session.status != "active":
            raise HTTPException(
                status_code=400,
                detail=f"chat_session_not_active (status is '{session.status}')",
            )

        prediction = pred_repo.get(
            session.code_module, session.code_presentation, session.student_key
        )
        if prediction is None:
            raise HTTPException(status_code=404, detail="prediction_not_found")

        _refuse_prompt_injection(
            actor,
            "advisor_notes",
            [body.advisor_notes if body else None],
            "chat_session",
            str(session_id),
        )
        context = _build_chat_context_for(prediction)
        history = chat_repo.recent_messages(session_id, limit=50)

        # Synthesize into a brief result with the same failure controls
        generation_result = chat_service.finalize(
            session_id=session_id,
            history=history,
            context=context,
        )
        if body and body.advisor_notes and generation_result.draft:
            generation_result.draft.limitations.append(
                f"Ghi chú cố vấn: {body.advisor_notes}"
            )

        # Save to briefs table
        content = _brief_content(generation_result, actor)
        content["prediction_run_id"] = prediction.run_id
        citations = _cited_evidence(generation_result)
        active = brief_repo.get_active(
            session.code_module, session.code_presentation, session.student_key
        )
        if active is not None:
            saved_brief = brief_repo.bump_version(
                active.brief_id, active.version + 1, content, citations,  # type: ignore[arg-type]
                created_by=actor.user_id,
            )
        else:
            version = brief_repo.next_version(
                session.code_module,
                session.code_presentation,
                session.student_key,
            )
            saved_brief = brief_repo.insert(
                BriefRecord(
                    brief_id=None,
                    code_module=session.code_module,
                    code_presentation=session.code_presentation,
                    student_key=session.student_key,
                    version=version,
                    content=content,
                    citations=citations,
                    status="awaiting_review",
                    created_by=actor.user_id,
                )
            )

        _save_brief_llm_call(generation_result, saved_brief.brief_id, "finalize")

        # Update chat session status to finalized and link brief_id
        chat_repo.update_session(
            session_id,
            status="finalized",
            brief_id=saved_brief.brief_id,
        )

        audit_repo.append(
            _audit_event(
                actor,
                action="chat_finalize_brief",
                entity_id=str(saved_brief.brief_id),
                entity="brief",
                payload={
                    "session_id": session_id,
                    "generation_status": generation_result.status,
                    "error_reason": generation_result.error_reason,
                },
            )
        )

        return _current_brief_out(saved_brief)

    @app.get(
        "/audit-logs",
        response_model=AuditLogListOut,
        tags=["admin"],
        summary="Read audit logs for the admin system journal (read-only)",
    )
    def list_audit_logs(
        limit: Annotated[
            int, Query(description="Page size, 1-200")
        ] = AUDIT_LOGS_DEFAULT_LIMIT,
        action: Annotated[
            str | None, Query(max_length=64, description="Exact action filter")
        ] = None,
        entity: Annotated[
            str | None, Query(max_length=64, description="Exact entity filter")
        ] = None,
        user_id: Annotated[int | None, Query(gt=0)] = None,
        student_key: Annotated[str | None, Query(max_length=16)] = None,
        from_time: Annotated[datetime | None, Query(alias="from")] = None,
        to_time: Annotated[datetime | None, Query(alias="to")] = None,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> AuditLogListOut:
        if _session_factory is None:
            raise HTTPException(
                status_code=503,
                detail="database_not_configured (set DATABASE_URL)",
            )
        # Validated in-route (not via Query(ge/le)) so an out-of-range
        # limit answers the contract's 400 instead of FastAPI's 422.
        if limit < 1 or limit > AUDIT_LOGS_MAX_LIMIT:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"invalid_limit (must be 1-{AUDIT_LOGS_MAX_LIMIT})"
                ),
            )
        audit_repo = SQLAuditLogRepository(_session_factory)
        page = audit_repo.list_logs(limit=limit, action=action, entity=entity, user_id=user_id,
                                    student_key=student_key, from_time=from_time, to_time=to_time,
                                    offset=offset)
        # Deliberately NOT audited: reading the audit trail must not add
        # noise to the trail itself.
        return AuditLogListOut(
            logs=[_to_audit_out(entry) for entry in page.items],
            total=page.total,
            limit=limit,
            offset=offset,
            actions=audit_repo.distinct_actions(),
            entities=audit_repo.distinct_entities(),
        )

    return app


def _audit_event(
    actor: Principal,
    action: str,
    entity_id: str | None,
    payload: dict[str, Any],
    entity: str = "ml_prediction",
) -> AuditLogRecord:
    return AuditLogRecord(
        log_id=None,
        user_id=actor.user_id,
        action=action,
        entity=entity,
        entity_id=entity_id,
        payload={**payload, "actor_email": actor.email},
    )


def _owned_chat_session(
    repository: SQLChatRepository, session_id: int, actor: Principal
) -> ChatSessionRecord:
    session = repository.get_session(session_id)
    if session is None or session.user_id != actor.user_id:
        raise HTTPException(status_code=404, detail="chat_session_not_found")
    return session


def _brief_content(result: Any, actor: Principal) -> dict[str, Any]:
    """Serialize a BriefGenerationResult into the briefs.content JSONB."""
    draft = result.draft
    return {
        "summary": draft.summary if draft else "",
        "reasons": [
            {
                "text": reason.text,
                "evidence_features": list(reason.evidence_features),
            }
            for reason in (draft.reasons if draft else [])
        ],
        "support_suggestions": (
            list(draft.support_template_ids) if draft else []
        ),
        "limitations": list(draft.limitations) if draft else [],
        "generation_status": result.status,
        "provisional": result.provisional,
        "model_name": result.model_name,
        "latency_ms": result.latency_ms,
        "error_reason": result.error_reason,
        "created_by_email": actor.email,
        "provenance": getattr(result, "provenance", None),
        # Fresh LLM content replaces any previous advisor edit: the new
        # version has not been edited yet and starts with a clean history.
        "edited_at": None,
        "source_history": [],
    }


def _cited_evidence(result: Any) -> list[dict[str, Any]]:
    """Only evidence actually cited by a (grounded) reason is persisted."""
    if result.draft is None:
        return []
    cited = {
        name
        for reason in result.draft.reasons
        for name in reason.evidence_features
    }
    evidence_out = []
    for evidence in result.draft.evidence:
        if evidence.feature_name in cited:
            sem = resolve_feature_semantics(evidence.feature_name)
            friendly_name = sem.get("ten", evidence.feature_name)
            evidence_out.append(
                {
                    "feature_name": evidence.feature_name,
                    "display_name": friendly_name,
                    "raw_feature_name": evidence.feature_name,
                    "observed_value": evidence.observed_value,
                    "contribution": evidence.contribution,
                    "unit": sem.get("don_vi", ""),
                }
            )
    return evidence_out


def _llm_call_status(result: Any) -> str:
    """Map a generation result to the llm_calls.status enum."""
    if result.status == "generated":
        return "ok"
    if result.error_reason and result.error_reason.startswith(
        ("llm_error", "llm_not_configured")
    ):
        return "api_error"
    return "validation_failed"


def _to_chat_session_out(
    record: ChatSessionRecord, context: dict[str, Any] | None = None
) -> ChatSessionOut:
    created_at_str = record.created_at.isoformat() if record.created_at else None
    updated_at_str = record.updated_at.isoformat() if record.updated_at else None
    prompts = AdvisorChatService.get_quick_prompts(context)
    return ChatSessionOut(
        session_id=record.session_id or 0,
        student_key=record.student_key,
        code_module=record.code_module,
        code_presentation=record.code_presentation,
        user_id=record.user_id,
        title=record.title,
        status=record.status,
        brief_id=record.brief_id,
        created_at=created_at_str,
        updated_at=updated_at_str,
        quick_prompts=prompts,
    )


def _to_chat_message_out(record: ChatMessageRecord) -> ChatMessageOut:
    created_at_str = record.created_at.isoformat() if record.created_at else None
    return ChatMessageOut(
        message_id=record.message_id or 0,
        session_id=record.session_id,
        role=record.role,
        content=record.content,
        cited_evidence=record.cited_evidence,
        tokens_used=record.tokens_used,
        created_at=created_at_str,
    )


def _to_brief_out(record: BriefRecord) -> BriefOut:
    content = record.content or {}
    reasons: list[BriefReasonOut] = []
    for item in content.get("reasons") or []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        features = item.get("evidence_features")
        reasons.append(
            BriefReasonOut(
                text=item["text"],
                evidence_features=[
                    name
                    for name in (features if isinstance(features, list) else [])
                    if isinstance(name, str)
                ],
            )
        )
    created_at = record.created_at
    raw_edited_at = content.get("edited_at")
    return BriefOut(
        brief_id=record.brief_id,  # type: ignore[arg-type]
        code_module=record.code_module,
        code_presentation=record.code_presentation,
        student_key=record.student_key,
        version=record.version,
        status=str(content.get("generation_status") or STATUS_UNAVAILABLE),
        review_status=record.status,
        summary=str(content.get("summary") or ""),
        reasons=reasons,
        support_suggestions=[
            item
            for item in (content.get("support_suggestions") or [])
            if isinstance(item, str)
        ],
        limitations=[
            item
            for item in (content.get("limitations") or [])
            if isinstance(item, str)
        ],
        model_name=(
            content.get("model_name")
            if isinstance(content.get("model_name"), str)
            else None
        ),
        latency_ms=(
            content.get("latency_ms")
            if isinstance(content.get("latency_ms"), int)
            else None
        ),
        created_at=created_at.isoformat() if created_at else None,
        edited_at=raw_edited_at if isinstance(raw_edited_at, str) else None,
        provisional=content.get("provisional") is True,
        prediction_stale=content.get("prediction_stale") is True,
    )


def _to_audit_out(entry: AuditLogEntry) -> AuditLogOut:
    return AuditLogOut(
        log_id=entry.log_id,
        at=entry.at.isoformat() if entry.at else None,
        user_id=entry.user_id,
        actor_email=entry.actor_email,
        actor_name=entry.actor_name,
        action=entry.action,
        entity=entry.entity,
        entity_id=entry.entity_id,
        payload=entry.payload or {},
    )


def _validated_brief_edits(body: dict[str, Any]) -> dict[str, Any]:
    """Keep only the four editable brief fields and validate their shapes.

    Unknown keys (``brief_id``/``student_key``/``code_module``/...) are
    deliberately ignored — identity fields can never be edited. Raises 400
    when a present editable field has the wrong shape; returns ``{}`` when
    no editable field was supplied at all.
    """
    errors: list[str] = []
    updates: dict[str, Any] = {}

    if "summary" in body:
        summary = body["summary"]
        if not isinstance(summary, str) or not summary.strip():
            errors.append("summary must be a non-empty string")
        else:
            updates["summary"] = summary

    if "reasons" in body:
        raw_reasons = body["reasons"]
        if not isinstance(raw_reasons, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("text"), str)
            for item in raw_reasons
        ):
            errors.append("reasons must be a list of {text, evidence_features}")
        else:
            updates["reasons"] = [
                {
                    "text": item["text"],
                    "evidence_features": [
                        name
                        for name in (
                            item.get("evidence_features")
                            if isinstance(item.get("evidence_features"), list)
                            else []
                        )
                        if isinstance(name, str)
                    ],
                }
                for item in raw_reasons
            ]

    for key in ("support_suggestions", "limitations"):
        if key in body:
            raw_items = body[key]
            if not isinstance(raw_items, list):
                errors.append(f"{key} must be a list of strings")
            else:
                updates[key] = [
                    item for item in raw_items if isinstance(item, str)
                ]

    if errors:
        raise HTTPException(
            status_code=400,
            detail="invalid_edit_payload: " + "; ".join(errors),
        )
    return updates


class LearnGuardApi:
    """Owns API route wiring and application lifecycle."""

    def create_app(self) -> FastAPI:
        """Build the FastAPI app via the module-level factory."""
        return create_app()
