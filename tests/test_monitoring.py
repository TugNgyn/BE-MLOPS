"""BE-12 GET /monitoring/status and E2 GET /model-card."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi.testclient import TestClient

from learnguard_backend.api.app import create_app
from learnguard_backend.settings import BackendSettings

DRIFT = {
    "schema_version": "drift-report.v1", "run_id": "drift-1", "created_at": "2026-11-20T04:00:00Z",
    "decision": "no_drift", "max_psi": float("nan"), "max_psi_feature": "studied_credits",
    "psi_by_feature": {"studied_credits": 0.01}, "current_snapshot_path": "/srv/secret/current",
}
BEHAVIORAL = {
    "schema_version": "eval-report.v1", "subject": "behavioral", "run_id": "gate-1",
    "created_at": "2026-11-20T04:00:00Z", "inputs": {"model_dir": "/srv/secret/model"},
    "checks": [
        {"id": "a", "name": "A", "status": "pass"},
        {"id": "b", "name": "B", "status": "warn"},
    ],
    "summary": {"total": 99},
}
RELEASE = {
    "schema_version": "active-model-release.v1", "updated_at": "2026-11-20T04:00:00Z",
    "current_release": {"release_id": "rel-2", "model_version": "m2", "release_dir": "/srv/secret/rel"},
    "previous_release": {"release_id": "rel-1"},
}
EVALUATION = {
    "schema_version": "model-evaluation-report.v1", "run_id": "eval-1", "model_version": "m2",
    "metrics": {"roc_auc": 0.5},
}


class MonitoringTests(unittest.TestCase):
    def test_system_info_exposes_current_presentation(self) -> None:
        self.assertEqual(self._get("/system/info").json()["current_presentation"], "2014B")
        self.assertEqual(
            self._get("/system/info", current_presentation="2014B").json()["current_presentation"],
            "2014B",
        )

    def test_current_presentation_is_loaded_from_environment(self) -> None:
        with patch.dict(os.environ, {"CURRENT_PRESENTATION": "2014B"}):
            self.assertEqual(BackendSettings.from_environment().current_presentation, "2014B")

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def _write(self, name: str, content) -> str:
        path = self.root / name
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return str(path)

    def _get(self, url: str, role: str = "admin", **env):
        settings = dev_settings(**env)
        object.__setattr__(settings, "dev_user_role", role)
        return TestClient(create_app(settings)).get(url)

    def test_status_reports_all_three_sections_without_server_paths(self) -> None:
        response = self._get(
            "/monitoring/status",
            monitoring_drift_report=self._write("drift.json", DRIFT),
            monitoring_behavioral_report=self._write("gate.json", BEHAVIORAL),
            monitoring_active_release=self._write("release.json", RELEASE),
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["drift"]["decision"], "no_drift")
        self.assertIsNone(body["drift"]["max_psi"])
        self.assertIsNone(body["drift"]["current_row_count"])
        self.assertEqual(body["behavioral_gate"]["status"], "warn")
        self.assertEqual(body["behavioral_gate"]["summary"]["total"], 2)
        self.assertEqual(body["active_release"]["release_id"], "rel-2")
        self.assertEqual(body["active_release"]["previous_release_id"], "rel-1")
        self.assertIsNone(body["active_release"]["production_threshold"])
        self.assertNotIn("/srv/secret", response.text)

    def test_unset_missing_and_invalid_files_are_unavailable_not_errors(self) -> None:
        response = self._get(
            "/monitoring/status",
            monitoring_behavioral_report=str(self.root / "absent.json"),
            monitoring_active_release=self._write("release.json", "{not json"),
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(
            {name: (part["available"], part["reason"]) for name, part in body.items() if name != "alerts"},
            {
                "drift": (False, "not_configured"),
                "behavioral_gate": (False, "file_missing"),
                "active_release": (False, "invalid_file"),
            },
        )

    def test_wrong_schema_and_non_object_are_invalid(self) -> None:
        body = self._get(
            "/monitoring/status",
            monitoring_drift_report=self._write("drift.json", [1]),
            monitoring_behavioral_report=self._write("gate.json", {**BEHAVIORAL, "checks": []}),
            monitoring_active_release=self._write("release.json", DRIFT),
        ).json()
        self.assertEqual({part["reason"] for name, part in body.items() if name != "alerts"}, {"invalid_file"})

    def test_model_card_matches_evaluation_with_release(self) -> None:
        response = self._get(
            "/model-card",
            monitoring_active_release=self._write("release.json", RELEASE),
            monitoring_evaluation_report=self._write("eval.json", EVALUATION),
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["evaluation"]["available"])
        self.assertIsNone(body["evaluation"]["fairness"])
        self.assertTrue(body["evaluation_matches_release"])

    def test_model_card_without_files(self) -> None:
        body = self._get("/model-card").json()
        self.assertFalse(body["active_release"]["available"])
        self.assertFalse(body["evaluation"]["available"])
        self.assertIsNone(body["evaluation_matches_release"])


if __name__ == "__main__":
    unittest.main()
