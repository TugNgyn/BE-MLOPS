"""GET /monitoring/alerts: rules, thresholds, audit de-duplication, authorization, missing inputs."""
import json
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_ai_failure_controls import _sqlite_factory

from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import AuditLog, User
from learnguard_backend.services import monitoring_alerts as ma

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
OK_DRIFT = {"available": True, "decision": "no_drift", "max_psi": 0.02,
            "psi_by_feature": {"a": 0.02}, "volume_ratio": 1.0, "created_at": "2026-12-01T04:00:00Z"}
OK_LLM = {"enabled": True, "window_days": 7, "api_error_rate": 0.01,
          "validation_failed_rate": 0.01, "fallback_rate": 0.05}


def run(**kwargs):
    base = {"drift": OK_DRIFT, "behavioral": {"available": True, "status": "pass"},
            "evaluation": {"available": True, "gate": "pass"}, "llm": OK_LLM,
            "scorecard": {"available": True, "status": "pass"}}
    return ma.evaluate(ma.AlertInputs(**{**base, **kwargs}), now=NOW)


def codes(alerts):
    return {a["code"]: a["severity"] for a in alerts}


class RuleTests(unittest.TestCase):
    def test_healthy_inputs_raise_nothing(self) -> None:
        self.assertEqual(run(), [])

    def test_alert_shape(self) -> None:
        alert = run(drift={**OK_DRIFT, "max_psi": 0.3, "max_psi_feature": "f"})[0]
        self.assertEqual(set(alert), {"code", "severity", "title", "detail", "metric",
                                      "value", "threshold", "since"})
        self.assertEqual(alert["since"], "2026-12-01T04:00:00Z")

    def test_psi_thresholds_are_strict_boundaries(self) -> None:
        for psi, expected in ((0.10, {}), (0.11, {"drift_psi": "warn"}),
                              (0.20, {"drift_psi": "warn"}), (0.21, {"drift_psi": "critical"})):
            with self.subTest(psi=psi):
                got = run(drift={**OK_DRIFT, "psi_by_feature": {"a": psi}, "max_psi": psi})
                self.assertEqual(codes(got), expected)

    def test_feature_psi_counts_even_without_max_psi(self) -> None:
        got = run(drift={**OK_DRIFT, "max_psi": None, "psi_by_feature": {"a": 0.3, "b": 0.01}})
        self.assertEqual(codes(got), {"drift_psi": "critical"})

    def test_drift_decision_triage(self) -> None:
        for decision, expected in (("WARN_MONITOR", {"drift_decision": "warn"}),
                                   ("DATA_QUALITY_OR_SEMANTIC_FAILURE", {"drift_decision": "critical"}),
                                   ("DRIFT_RETRAIN_RECOMMENDED", {"drift_decision": "critical"}),
                                   ("NO_DRIFT", {}),
                                   ("no_drift", {})):
            with self.subTest(decision=decision):
                self.assertEqual(codes(run(drift={**OK_DRIFT, "decision": decision})), expected)

    def test_volume_ratio(self) -> None:
        self.assertEqual(codes(run(drift={**OK_DRIFT, "volume_ratio": 0.4})), {"drift_volume_ratio": "warn"})
        self.assertEqual(codes(run(drift={**OK_DRIFT, "volume_ratio": 2.5})), {"drift_volume_ratio": "warn"})
        self.assertEqual(run(drift={**OK_DRIFT, "volume_ratio": 0.5}), [])

    def test_fnr_gap_limit(self) -> None:
        def gap(value):
            return run(evaluation={"available": True, "fairness": {"max_fnr_gap": value}})

        self.assertEqual(codes(gap(0.11)), {"fairness_fnr_gap": "critical"})
        self.assertEqual(gap(0.10), [])
        # The report publishes null when fewer than two groups pass its small-sample guard.
        self.assertEqual(gap(None), [])

    def test_model_gate_verdict(self) -> None:
        self.assertEqual(codes(run(evaluation={"available": True, "gate": {"status": "fail"}})),
                         {"model_gate": "critical"})
        self.assertEqual(codes(run(evaluation={"available": True, "gate": "warn"})),
                         {"model_gate": "warn"})

    def test_behavioral_gate_and_scorecard(self) -> None:
        got = run(behavioral={"available": True, "status": "fail"},
                  scorecard={"available": True, "status": "warn"})
        self.assertEqual(codes(got), {"behavioral_gate": "critical", "evaluation_scorecard": "warn"})

    def test_llm_rates_use_their_own_thresholds(self) -> None:
        llm = {**OK_LLM, "api_error_rate": 0.06, "validation_failed_rate": 0.06, "fallback_rate": 0.21}
        self.assertEqual(codes(run(llm=llm)), {"llm_api_error_rate": "warn",
                                               "llm_validation_failed_rate": "warn",
                                               "llm_fallback_rate": "warn"})
        edge = {**OK_LLM, "api_error_rate": 0.05, "validation_failed_rate": 0.05, "fallback_rate": 0.20}
        self.assertEqual(run(llm=edge), [])

    def test_llm_under_min_count_never_alerts(self) -> None:
        masked = {"enabled": True, "api_error_rate": None, "validation_failed_rate": None,
                  "fallback_rate": None, "calls": None}
        self.assertEqual(run(llm=masked), [])

    def test_stale_reports(self) -> None:
        got = run(report_age_hours={"drift": 36.5, "behavioral": 36.0})
        self.assertEqual(codes(got), {"report_stale_drift": "warn"})

    def test_missing_inputs_are_info_not_failures(self) -> None:
        got = ma.evaluate(ma.AlertInputs(), now=NOW)
        self.assertEqual({a["severity"] for a in got}, {"info"})
        self.assertEqual(len(got), 5)
        self.assertTrue(all(a["title"].startswith("Chưa có báo cáo") for a in got))

    def test_thresholds_are_configurable(self) -> None:
        limits = ma.Thresholds(psi_warn=0.5, psi_critical=0.9)
        got = ma.evaluate(ma.AlertInputs(
            drift={**OK_DRIFT, "psi_by_feature": {"a": 0.3}, "max_psi": 0.3}), limits, NOW)
        self.assertNotIn("drift_psi", codes(got))

    def test_sorted_critical_first_and_summary(self) -> None:
        got = run(drift={**OK_DRIFT, "max_psi": 0.3, "volume_ratio": 3.0}, scorecard={"available": False})
        self.assertEqual([a["severity"] for a in got], ["critical", "warn", "info"])
        summary = ma.summary(got, top=2)
        self.assertEqual(summary["counts"], {"total": 3, "critical": 1, "warn": 1, "info": 1})
        self.assertEqual(len(summary["top"]), 2)
        self.assertEqual(set(summary["top"][0]), {"code", "severity", "title"})


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.factory = _sqlite_factory()
        with self.factory.begin() as session:
            session.add(User(user_id=1, email="dev@example.test", full_name="Dev",
                             role="admin", password_hash="!", active=True))
        patcher = patch("learnguard_backend.api.app.get_session_factory", return_value=self.factory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def drift(self, psi: float) -> str:
        path = self.root / "drift.json"
        path.write_text(json.dumps({
            "schema_version": "drift-report.v1", "decision": "no_drift", "max_psi": psi,
            "psi_by_feature": {"a": psi}, "created_at": "2026-12-01T04:00:00Z"}))
        return str(path)

    def client(self, role: str = "admin", database_url: str = "sqlite://", **env) -> TestClient:
        settings = dev_settings(database_url=database_url, **env)
        object.__setattr__(settings, "dev_user_role", role)
        return TestClient(create_app(settings))

    def audits(self):
        with self.factory() as session:
            return [(row.entity_id, row.payload) for row in session.scalars(
                select(AuditLog).where(AuditLog.action == "monitoring.alert").order_by(AuditLog.log_id))]

    def test_admin_gets_alerts_and_counts(self) -> None:
        body = self.client(monitoring_drift_report=self.drift(0.3)).get("/monitoring/alerts").json()
        self.assertEqual(set(body), {"generated_at", "alerts", "counts"})
        self.assertEqual(body["counts"]["critical"], 1)
        self.assertEqual(body["alerts"][0]["code"], "drift_psi")

    def test_non_admin_roles_are_forbidden_and_see_no_numbers(self) -> None:
        env = {"monitoring_drift_report": self.drift(0.3)}
        for role in ("advisor", "manager"):
            for url in ("/monitoring/alerts", "/monitoring/status"):
                with self.subTest(role=role, url=url):
                    response = self.client(role, database_url="", **env).get(url)
                    self.assertEqual(response.status_code, 403)
                    self.assertNotIn("0.3", response.text)
            info = self.client(role, database_url="", **env).get("/system/info")
            self.assertNotIn("psi", info.text)
            self.assertNotIn("alerts", info.text)

    def test_unauthenticated_is_401(self) -> None:
        settings = dev_settings(database_url="sqlite://")
        object.__setattr__(settings, "auth_required", True)
        object.__setattr__(settings, "jwt_secret", "x" * 40)
        client = TestClient(create_app(settings))
        self.assertEqual(client.get("/monitoring/alerts").status_code, 401)

    def test_missing_inputs_do_not_fail(self) -> None:
        response = self.client().get("/monitoring/alerts")
        self.assertEqual(response.status_code, 200)
        self.assertEqual({a["severity"] for a in response.json()["alerts"]}, {"info"})

    def test_audit_written_once_per_change_without_spam(self) -> None:
        env = {"monitoring_drift_report": self.drift(0.3)}
        client = self.client(**env)
        for _ in range(3):
            client.get("/monitoring/alerts")
        psi = [p for code, p in self.audits() if code == "drift_psi"]
        self.assertEqual(len(psi), 1)
        self.assertEqual(psi[0]["severity"], "critical")
        before = len(self.audits())
        client.get("/monitoring/status")
        self.assertEqual(len(self.audits()), before)

    def test_since_stays_at_first_appearance_until_severity_changes(self) -> None:
        client = self.client()

        def since():
            alerts = client.get("/monitoring/alerts").json()["alerts"]
            return {a["code"]: a["since"] for a in alerts}

        self.assertEqual(since(), since())

    def test_background_task_evaluates_without_a_request(self) -> None:
        env = {"monitoring_drift_report": self.drift(0.3), "monitoring_alert_interval_seconds": 1,
               "auto_assignment_enabled": False}
        with self.client(**env):
            deadline = time.monotonic() + 10
            while not self.audits() and time.monotonic() < deadline:
                time.sleep(0.1)
        self.assertIn("drift_psi", [code for code, _ in self.audits()])

    def test_severity_change_and_resolution_are_audited(self) -> None:
        self.client(monitoring_drift_report=self.drift(0.3)).get("/monitoring/alerts")
        self.client(monitoring_drift_report=self.drift(0.15)).get("/monitoring/alerts")
        self.client(monitoring_drift_report=self.drift(0.01)).get("/monitoring/alerts")
        psi = [p["severity"] for code, p in self.audits() if code == "drift_psi"]
        self.assertEqual(psi, ["critical", "warn", "ok"])

    def test_audit_payload_has_no_person_data(self) -> None:
        self.client(monitoring_drift_report=self.drift(0.3)).get("/monitoring/alerts")
        for _, payload in self.audits():
            self.assertNotIn("actor_email", payload)
            self.assertNotIn("dev@example.test", json.dumps(payload))

    def test_status_keeps_fields_and_adds_short_alert_summary(self) -> None:
        body = self.client(monitoring_drift_report=self.drift(0.3)).get("/monitoring/status").json()
        self.assertTrue({"drift", "behavioral_gate", "active_release"} <= set(body))
        self.assertEqual(body["alerts"]["counts"]["critical"], 1)
        self.assertLessEqual(len(body["alerts"]["top"]), 3)
        self.assertEqual(body["alerts"]["top"][0]["code"], "drift_psi")

    def test_status_without_database_still_works(self) -> None:
        settings = dev_settings()
        response = TestClient(create_app(settings)).get("/monitoring/alerts")
        self.assertEqual(response.status_code, 200)


if __name__ == "__main__":
    unittest.main()
