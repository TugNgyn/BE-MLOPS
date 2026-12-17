"""BE-11 structured logs and BE-13 clean 503 when the database is down."""
import json
import logging
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from dev_settings import dev_settings
from fastapi.testclient import TestClient

from learnguard_backend.api.app import create_app
from learnguard_backend.observability import (
    EventRecord,
    RunSummary,
    StructuredLogger,
    request_id_var,
    write_run_summary,
)
from learnguard_backend.settings import BackendSettings

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)
EVENT_LOGGER = "learnguard_backend.events"


class StructuredLoggerTests(unittest.TestCase):
    def emit(self, attributes):
        with self.assertLogs(EVENT_LOGGER, level=logging.INFO) as logs:
            StructuredLogger().log_event(EventRecord("demo", NOW, attributes))
        line = logs.records[0].getMessage()
        self.assertNotIn("\n", line)
        return line, json.loads(line)

    def test_emits_one_json_line_with_request_id(self):
        token = request_id_var.set("req-123")
        self.addCleanup(request_id_var.reset, token)
        _, data = self.emit({"status": 200, "route": "/predictions"})
        self.assertEqual(data["event"], "demo")
        self.assertEqual(data["request_id"], "req-123")
        self.assertEqual(data["occurred_at"], "2026-12-08T00:00:00+00:00")
        self.assertEqual(data["attributes"], {"status": 200, "route": "/predictions"})

    def test_scrubs_pii_in_keys_and_values(self):
        line, data = self.emit({
            "actor_email": "an@example.edu",
            "nested": [{"password": "hunter2", "id_student": 11391}],
            "message": "liên hệ an@example.edu hoặc 0912345678",
            "header": "Bearer abc.def.ghi",
            "dsn": "postgresql://user:pw@db:5432/lg",
            "input_tokens": 12,
            "run_id": "release-weekly-20261120T040000Z",
            "ratio": float("nan"),
        })
        for secret in ("an@example.edu", "hunter2", "11391", "0912345678", "abc.def", "user:pw"):
            self.assertNotIn(secret, line)
        self.assertEqual(data["attributes"]["input_tokens"], 12)
        self.assertEqual(data["attributes"]["run_id"], "release-weekly-20261120T040000Z")
        self.assertIsNone(data["attributes"]["ratio"])

    def test_run_summary_appends_scrubbed_json_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs" / "summary.jsonl"
            write_run_summary(RunSummary("run-1", "ok", 1.5, model_metrics={"f1": 0.5}), str(path))
            write_run_summary(RunSummary("run-2", "failed", failure_reason="mail a@b.co"), str(path))
            rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
        self.assertEqual([row["run_id"] for row in rows], ["run-1", "run-2"])
        self.assertEqual(rows[0]["model_metrics"], {"f1": 0.5})
        self.assertIsNone(rows[1]["duration_seconds"])
        self.assertNotIn("a@b.co", rows[1]["failure_reason"])
        self.assertIn("request_id", rows[0])


class RequestIdTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(dev_settings()))

    def test_response_carries_request_id_and_event_uses_route_template(self):
        with self.assertLogs(EVENT_LOGGER, level=logging.INFO) as logs:
            response = self.client.get("/auth/me", headers={"X-Request-ID": "abc-1"})
        self.assertEqual(response.headers["X-Request-ID"], "abc-1")
        event = json.loads(logs.records[-1].getMessage())
        self.assertEqual(event["request_id"], "abc-1")
        self.assertEqual(event["attributes"]["route"], "/auth/me")
        self.assertEqual(event["attributes"]["status"], 200)

    def test_unsafe_incoming_request_id_is_replaced(self):
        response = self.client.get("/auth/me", headers={"X-Request-ID": "a b@c.com"})
        self.assertRegex(response.headers["X-Request-ID"], r"^[0-9a-f]{32}$")


class DatabaseDownTests(unittest.TestCase):
    # Port 1 refuses connections immediately.
    URL = "postgresql://lg_user:s3cretpw@127.0.0.1:1/learnguard"

    def assert_clean(self, response):
        self.assertEqual(response.status_code, 503, response.text)
        self.assertEqual(response.json()["detail"]["code"], "DATABASE_UNAVAILABLE")
        for internal in ("s3cretpw", "127.0.0.1", "psycopg", "SELECT", "Traceback"):
            self.assertNotIn(internal, response.text)

    def test_route_returns_503(self):
        # Dev principal lookup (middleware) hits the database first.
        client = TestClient(create_app(dev_settings(database_url=self.URL)))
        self.assert_clean(client.get("/predictions"))

    def test_login_and_token_lookup_return_503(self):
        settings = BackendSettings(database_url=self.URL, jwt_secret="x" * 40)
        app = create_app(settings)
        client = TestClient(app)
        self.assert_clean(client.post("/auth/login", json={"email": "a@example.test", "password": "pw-123456"}))
        from learnguard_backend.api.auth import AuthenticationService, Principal

        token = AuthenticationService(settings, None).create_access_token(
            Principal(1, "a@example.test", "advisor", "A"))
        self.assert_clean(client.get("/predictions", headers={"Authorization": f"Bearer {token}"}))


if __name__ == "__main__":
    unittest.main()
