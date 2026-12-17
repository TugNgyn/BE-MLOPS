"""GET /system/info, GET /monitoring/llm-health and the richer /monitoring/status drift block."""
import json
import tempfile
import unittest
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from learnguard_backend.api.app import create_app
from learnguard_backend.api.monitoring import register_monitoring
from learnguard_backend.services import llm_health

RELEASE = {
    "schema_version": "active-model-release.v1", "updated_at": "2026-11-20T04:00:00Z",
    "current_release": {
        "release_id": "rel-2", "model_version": "m2", "snapshot_version": "2026-10-31",
        "trained_at": "2026-11-19T01:00:00Z", "production_threshold": 0.31,
    },
}
EVALUATION = {
    "schema_version": "model-evaluation-report.v1", "model_version": "m2",
    "model_type": "logistic_regression", "metrics": {"roc_auc": 0.77},
}
DRIFT = {
    "schema_version": "drift-report.v1", "run_id": "d1", "decision": "WARN_MONITOR",
    "recommended_action": "SCORE_WITH_CHAMPION_AND_MONITOR", "max_psi": 0.15,
    "psi_by_feature": {"n_clicks": 0.15, "avg_score": 0.04, "bad": "x", "flag": True},
    "ks_by_feature": {"n_clicks": {"ks_stat": 0.2, "ks_pvalue": 0.001}},
    "slice_psi_by_module": {"AAA": 0.05, "FFF": 0.31},
    "slice_shift_pattern": "localized_slice_shift", "volume_ratio": 1.1,
    "semantic_anomalies": [], "schema_errors": [],
}


def _fake_factory(**_):
    @contextmanager
    def factory():
        yield object()
    return factory


class CoursePanelTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _write(self, name: str, content) -> str:
        path = self.root / name
        path.write_text(json.dumps(content), encoding="utf-8")
        return str(path)

    def _get(self, url: str, role: str, **env):
        settings = dev_settings(**env)
        object.__setattr__(settings, "dev_user_role", role)
        return TestClient(create_app(settings)).get(url)

    def test_system_info_for_every_role_without_metrics(self) -> None:
        env = {
            "monitoring_active_release": self._write("r.json", RELEASE),
            "monitoring_evaluation_report": self._write("e.json", EVALUATION),
        }
        for role in ("advisor", "manager", "admin"):
            with self.subTest(role=role):
                response = self._get("/system/info", role, **env)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), {
                    "model_version": "m2", "model_name": "logistic_regression",
                    "data_snapshot_date": "2026-10-31", "trained_at": "2026-11-19T01:00:00Z",
                    "last_scored_at": None, "current_presentation": "2014B",
                    "available_presentations": [],
                })
                self.assertNotIn("0.31", response.text)
                self.assertNotIn("roc_auc", response.text)

    def test_system_info_unknowns_are_null_never_invented(self) -> None:
        release = {**RELEASE, "current_release": {"release_id": "r", "model_version": "m",
                                                  "snapshot_version": "9f8e7d6c5b4a"}}
        body = self._get("/system/info", "advisor",
                         monitoring_active_release=self._write("r.json", release)).json()
        self.assertEqual(body["model_version"], "m")
        self.assertIsNone(body["data_snapshot_date"])
        self.assertIsNone(body["trained_at"])
        self.assertIsNone(body["model_name"])
        empty = self._get("/system/info", "manager").json()
        self.assertEqual(empty.pop("available_presentations"), [])
        self.assertEqual(set(empty.values()), {None, "2014B"})
        self.assertEqual(empty["current_presentation"], "2014B")

    def test_llm_health_is_admin_only(self) -> None:
        for role in ("advisor", "manager"):
            with self.subTest(role=role):
                self.assertEqual(self._get("/monitoring/llm-health", role).status_code, 403)
        body = self._get("/monitoring/llm-health", "admin").json()
        self.assertFalse(body["enabled"])
        self.assertEqual(body["reason"], "database_not_configured")

    def test_status_stays_admin_only(self) -> None:
        for role in ("advisor", "manager"):
            self.assertEqual(self._get("/monitoring/status", role).status_code, 403)

    def test_status_exposes_psi_slice_drift_and_triage_state(self) -> None:
        drift = self._get(
            "/monitoring/status", "admin", monitoring_drift_report=self._write("d.json", DRIFT)
        ).json()["drift"]
        self.assertEqual(drift["triage_state"], "WARN_MONITOR")
        self.assertEqual(drift["drifted_features"], [
            {"feature": "n_clicks", "psi": 0.15, "ks_stat": 0.2, "ks_pvalue": 0.001},
        ])
        self.assertEqual(drift["slice_drift"], {
            "pattern": "localized_slice_shift",
            "by_module": [{"code_module": "FFF", "psi": 0.31}, {"code_module": "AAA", "psi": 0.05}],
        })
        self.assertEqual(drift["volume_ratio"], 1.1)
        self.assertEqual(drift["not_measured"], [])

    def test_unmeasured_drift_parts_are_null_and_listed(self) -> None:
        minimal = {"schema_version": "drift-report.v1", "decision": "DATA_QUALITY_OR_SEMANTIC_FAILURE"}
        drift = self._get(
            "/monitoring/status", "admin", monitoring_drift_report=self._write("d.json", minimal)
        ).json()["drift"]
        self.assertEqual(drift["triage_state"], "DATA_QUALITY_OR_SEMANTIC_FAILURE")
        self.assertIsNone(drift["drifted_features"])
        self.assertIsNone(drift["slice_drift"])
        self.assertIsNone(drift["volume_ratio"])
        self.assertEqual(drift["not_measured_label"], "chưa đo")
        self.assertEqual(
            drift["not_measured"],
            ["drifted_features", "slice_drift", "volume_ratio", "semantic_anomalies"],
        )


class LlmHealthTests(unittest.TestCase):
    def test_summary_suppresses_counts_under_ten(self) -> None:
        body = llm_health.summarize([("ok", 100)] * 9, ["generated"] * 9)
        self.assertEqual(
            (body["calls"], body["ok_rate"], body["latency_ms_p50"], body["latency_ms_p95"],
             body["briefs"], body["fallback_rate"]),
            (None,) * 6,
        )

    def test_summary_rates_and_percentiles(self) -> None:
        calls = [("ok", ms) for ms in range(100, 1100, 100)] + [
            ("api_error", 5000), ("validation_failed", 3000)]
        briefs = ["generated"] * 8 + ["fallback_review"] * 2
        body = llm_health.summarize(calls, briefs)
        self.assertEqual(body["calls"], 12)
        self.assertEqual(body["api_error_rate"], round(1 / 12, 4))
        self.assertEqual(body["validation_failed_rate"], round(1 / 12, 4))
        self.assertEqual(body["ok_rate"], round(10 / 12, 4))
        self.assertEqual(body["latency_ms_p50"], 600)
        self.assertEqual(body["latency_ms_p95"], 5000)
        self.assertEqual(body["briefs"], 10)
        self.assertEqual(body["fallback_rate"], 0.2)

    def _client(self) -> TestClient:
        app = FastAPI()
        register_monitoring(app, dev_settings(), _fake_factory())
        return TestClient(app)

    def test_endpoint_reads_window_through_fetch(self) -> None:
        window = ([("ok", 10)] * 10, ["fallback_review"] * 10)
        with patch.object(llm_health, "fetch_window", return_value=window) as fetch:
            body = self._client().get("/monitoring/llm-health").json()
        self.assertTrue(body["enabled"])
        self.assertEqual((body["calls"], body["fallback_rate"]), (10, 1.0))
        since = fetch.call_args.args[1]
        self.assertAlmostEqual(
            (datetime.now(UTC) - since).total_seconds(), 7 * 86400, delta=60)

    def test_missing_table_is_disabled_with_reason(self) -> None:
        error = OperationalError("select", {}, Exception("no such table"))
        with patch.object(llm_health, "fetch_window", side_effect=error):
            body = self._client().get("/monitoring/llm-health").json()
        self.assertEqual((body["enabled"], body["reason"]), (False, "table_unavailable"))


if __name__ == "__main__":
    unittest.main()
