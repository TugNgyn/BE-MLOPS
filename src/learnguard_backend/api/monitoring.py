"""GET /monitoring/status, /monitoring/alerts, /monitoring/llm-health and /model-card (admin); GET /system/info (any role)."""
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from learnguard_backend.db.entities import MLPrediction
from learnguard_backend.services import llm_health as llm_health_service
from learnguard_backend.services import monitoring
from learnguard_backend.services import monitoring_alerts as alerts_service
from learnguard_backend.settings import BackendSettings


def _last_scored_at(session_factory: sessionmaker[Session] | None) -> str | None:
    """Newest ``ml_predictions.scored_at``: one timestamp, no student data."""
    if session_factory is None:
        return None
    try:
        with session_factory() as session:
            newest = session.scalar(select(func.max(MLPrediction.scored_at)))
    except SQLAlchemyError:
        return None
    return newest.isoformat() if newest is not None else None


def _available_presentations(session_factory: sessionmaker[Session] | None) -> list[str]:
    """Presentations that have predictions, sorted: codes only, no counts."""
    if session_factory is None:
        return []
    try:
        with session_factory() as session:
            return list(session.scalars(
                select(MLPrediction.code_presentation).distinct()
                .order_by(MLPrediction.code_presentation)
            ))
    except SQLAlchemyError:
        return []


def register_monitoring(
    app: FastAPI, settings: BackendSettings, session_factory: sessionmaker[Session] | None = None
) -> None:
    @app.get("/system/info", tags=["system"])
    def system_info() -> dict[str, Any]:
        return {**monitoring.system_info(
            settings.monitoring_active_release,
            settings.monitoring_evaluation_report,
            _last_scored_at(session_factory),
        ), "current_presentation": settings.current_presentation,
            "available_presentations": _available_presentations(session_factory)}

    @app.get("/monitoring/llm-health", tags=["admin"])
    def llm_health() -> dict[str, Any]:
        return llm_health_service.build(session_factory)

    @app.get("/feedback/report", tags=["admin"])
    def feedback_report() -> dict[str, Any]:
        data, reason = monitoring.read_json_file(settings.monitoring_feedback_report)
        if data is None:
            return monitoring.unavailable(reason)
        if (data.get("schema_version") != "feedback-report.v1"
                or not isinstance(data.get("models"), list)
                or not isinstance(data.get("notes"), list)
                or not isinstance(data.get("min_group_size"), int)):
            return monitoring.unavailable("invalid_file")
        return {"available": True, **{key: data[key] for key in
                ("schema_version", "min_group_size", "notes", "models")}}

    @app.get("/monitoring/alerts", tags=["admin"])
    def monitoring_alerts() -> dict[str, Any]:
        alerts = alerts_service.run(settings, session_factory)
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "alerts": alerts,
            "counts": alerts_service.counts(alerts),
        }

    @app.get("/monitoring/status", tags=["admin"])
    def monitoring_status() -> dict[str, Any]:
        return {
            "alerts": alerts_service.summary(alerts_service.run(settings, session_factory)),
            "drift": monitoring.drift_section(settings.monitoring_drift_report),
            "behavioral_gate": monitoring.behavioral_section(settings.monitoring_behavioral_report),
            "active_release": monitoring.release_section(settings.monitoring_active_release),
        }

    @app.get("/model-card", tags=["admin"])
    def model_card() -> dict[str, Any]:
        release = monitoring.release_section(settings.monitoring_active_release)
        evaluation = monitoring.evaluation_section(settings.monitoring_evaluation_report)
        # None when either side is unknown: never claim the report fits the release.
        versions = (release.get("model_version"), evaluation.get("model_version"))
        return {
            "active_release": release,
            "evaluation": evaluation,
            "evaluation_matches_release": (
                versions[0] == versions[1] if all(versions) else None
            ),
        }
