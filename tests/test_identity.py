"""Verify actor attribution and chat ownership with persisted records."""

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient
from test_auth import ADMIN_EMAIL, ADVISOR_EMAIL, JWT_SECRET, AuthenticatedTestCase
from test_briefs import FakeLLM

from learnguard_backend.api.app import create_app
from learnguard_backend.settings import BackendSettings

PREDICTION = {
    "code_module": "AAA", "code_presentation": "2013J", "student_key": "abcdef0123456789",
}


class IdentityEndpointTests(AuthenticatedTestCase):
    def setUp(self):
        super().setUp()
        with sqlite3.connect(self.db_path) as db:
            db.executescript("""
                CREATE TABLE ml_predictions (
                    code_module TEXT, code_presentation TEXT, student_key TEXT, split TEXT,
                    risk_score REAL, predicted_label INTEGER, threshold REAL, uncertainty REAL,
                    status TEXT, review_reason TEXT, model_version TEXT, snapshot_version TEXT,
                    cutoff_day INTEGER, top_signals_json TEXT, features_json TEXT, run_id TEXT,
                    scored_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (code_module, code_presentation, student_key)
                );
                CREATE TABLE advisor_assignments (
                    code_module TEXT, code_presentation TEXT, student_key TEXT,
                    advisor_id INTEGER, assigned_by INTEGER, assigned_at TIMESTAMP,
                    PRIMARY KEY (code_module, code_presentation, student_key)
                );
                CREATE TABLE briefs (
                    brief_id INTEGER PRIMARY KEY, student_key TEXT, code_module TEXT,
                    code_presentation TEXT, version INTEGER, content JSON, citations JSON,
                    status TEXT, created_by INTEGER REFERENCES users(user_id),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE decisions (
                    decision_id INTEGER PRIMARY KEY, brief_id INTEGER REFERENCES briefs(brief_id),
                    user_id INTEGER REFERENCES users(user_id), action TEXT, feedback TEXT,
                    decided_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE chat_sessions (
                    session_id INTEGER PRIMARY KEY, student_key TEXT, code_module TEXT,
                    code_presentation TEXT, user_id INTEGER REFERENCES users(user_id),
                    title TEXT, status TEXT, brief_id INTEGER REFERENCES briefs(brief_id),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE chat_messages (
                    message_id INTEGER PRIMARY KEY, session_id INTEGER REFERENCES chat_sessions,
                    role TEXT, content TEXT, cited_evidence JSON, tokens_used INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE llm_calls (
                    call_id INTEGER PRIMARY KEY, brief_id INTEGER REFERENCES briefs(brief_id),
                    model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL,
                    latency_ms INTEGER, status TEXT, called_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            db.execute("""
                INSERT INTO ml_predictions (
                    code_module, code_presentation, student_key, split, risk_score,
                    predicted_label, threshold, uncertainty, status, model_version,
                    snapshot_version, cutoff_day, top_signals_json, features_json, run_id
                ) VALUES (?, ?, ?, 'holdout', 0.9, 1, 0.5, 0.1, 'scored', 'model',
                          'snapshot', 27, '[]', '{}', 'run')
            """, tuple(PREDICTION.values()))
            db.execute(
                "INSERT INTO advisor_assignments VALUES (?, ?, ?, 1, 2, CURRENT_TIMESTAMP)",
                tuple(PREDICTION.values()),
            )
        self.client = TestClient(create_app(BackendSettings(
            database_url=self.database_url,
            jwt_secret=JWT_SECRET,
            evaluations_dir=str(Path(self.db_path).parent),
            current_presentation=PREDICTION["code_presentation"],
        ), llm_service=FakeLLM()))
        self.advisor = self.bearer()
        self.admin = self.bearer(ADMIN_EMAIL)

    def row(self, statement):
        with sqlite3.connect(self.db_path) as db:
            return db.execute(statement).fetchone()

    def assert_actor(self, action, user_id, email):
        actor, payload = self.row(
            f"SELECT user_id, payload FROM audit_logs WHERE action = '{action}' "
            "ORDER BY log_id DESC LIMIT 1"
        )
        self.assertEqual((actor, json.loads(payload)["actor_email"]), (user_id, email))

    def test_prediction_and_evaluation_audit(self):
        self.assertEqual(self.client.get("/predictions", headers=self.advisor).status_code, 200)
        self.assert_actor("prediction_list", 1, ADVISOR_EMAIL)
        self.assertEqual(self.client.get("/evaluations", headers=self.admin).status_code, 200)
        self.assert_actor("evaluation_list", 2, ADMIN_EMAIL)

    def test_generate_regenerate_edit_and_decide_store_the_actor(self):
        generated = self.client.post("/briefs/generate", headers=self.advisor, json=PREDICTION)
        self.assertEqual(generated.status_code, 200, generated.text)
        brief_id = generated.json()["brief_id"]
        self.assert_actor("brief_generate", 1, ADVISOR_EMAIL)
        creator, content = self.row("SELECT created_by, content FROM briefs")
        self.assertEqual((creator, json.loads(content)["created_by_email"]), (1, ADVISOR_EMAIL))

        regenerated = self.client.post("/briefs/generate", headers=self.admin, json=PREDICTION)
        self.assertEqual(regenerated.status_code, 200, regenerated.text)
        self.assertEqual(regenerated.json()["brief_id"], brief_id)
        self.assert_actor("brief_generate", 2, ADMIN_EMAIL)
        creator, content = self.row("SELECT created_by, content FROM briefs")
        self.assertEqual((creator, json.loads(content)["created_by_email"]), (2, ADMIN_EMAIL))

        edited = self.client.put(
            f"/briefs/{brief_id}", headers=self.advisor, json={"summary": "Edited summary"}
        )
        self.assertEqual(edited.status_code, 200, edited.text)
        creator, content = self.row("SELECT created_by, content FROM briefs")
        self.assertEqual(creator, 2)
        self.assertEqual(json.loads(content)["edited_by"], ADVISOR_EMAIL)
        self.assertEqual(json.loads(content)["edited_by_user_id"], 1)
        self.assert_actor("brief_edit", 1, ADVISOR_EMAIL)

        decided = self.client.post(
            f"/briefs/{brief_id}/decision", headers=self.admin, json={"decision": "accepted"}
        )
        self.assertEqual(decided.status_code, 200, decided.text)
        self.assertEqual(self.row("SELECT user_id, action FROM decisions"), (2, "accept"))
        self.assert_actor("brief_decision", 2, ADMIN_EMAIL)

    def test_chat_writes_and_resume_are_scoped_to_the_account(self):
        route = "/briefs/chat/sessions"
        created = self.client.post(route, headers=self.advisor, json=PREDICTION).json()
        self.assertEqual(created["user_id"], 1)
        self.assert_actor("chat_session_create", 1, ADVISOR_EMAIL)
        resumed = self.client.post(route, headers=self.advisor, json=PREDICTION).json()
        self.assertEqual(resumed["session_id"], created["session_id"])
        separate = self.client.post(route, headers=self.admin, json=PREDICTION).json()
        self.assertEqual(separate["user_id"], 2)
        self.assertNotEqual(separate["session_id"], created["session_id"])
        self.assert_actor("chat_session_create", 2, ADMIN_EMAIL)

        session_route = f"{route}/{created['session_id']}"
        for method, path, body in (
            ("GET", session_route, None),
            ("GET", f"{session_route}/messages", None),
            ("POST", f"{session_route}/messages", {"content": "Hello"}),
            ("POST", f"{session_route}/finalize-brief", {}),
        ):
            with self.subTest(path=path, method=method):
                response = self.client.request(method, path, headers=self.admin, json=body)
                self.assertEqual(response.status_code, 404)

        reply = self.client.post(
            f"{session_route}/messages", headers=self.advisor, json={"content": "Hello"}
        )
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assert_actor("chat_message_turn", 1, ADVISOR_EMAIL)
        finalized = self.client.post(f"{session_route}/finalize-brief", headers=self.advisor)
        self.assertEqual(finalized.status_code, 200, finalized.text)
        self.assert_actor("chat_finalize_brief", 1, ADVISOR_EMAIL)
        creator, content = self.row("SELECT created_by, content FROM briefs")
        self.assertEqual((creator, json.loads(content)["created_by_email"]), (1, ADVISOR_EMAIL))

    def test_dev_principal_is_explicit_and_preserves_role_and_audit(self):
        with self.assertRaisesRegex(ValueError, "DEV_USER"):
            create_app(BackendSettings(auth_required=False))
        client = TestClient(create_app(BackendSettings(
            database_url=self.database_url, auth_required=False,
            dev_user_id=1, dev_user_email=ADVISOR_EMAIL, dev_user_role="advisor",
        )))
        self.assertEqual(client.get("/auth/me").json(), {
            "user_id": 1, "email": ADVISOR_EMAIL, "role": "advisor",
            "display_name": "Example Advisor",
        })
        self.assertEqual(client.get("/predictions").status_code, 200)
        self.assert_actor("prediction_list", 1, ADVISOR_EMAIL)
        self.assertEqual(client.get("/audit-logs").status_code, 403)

        with sqlite3.connect(self.db_path) as db:
            db.execute("UPDATE users SET active = 0 WHERE user_id = 1")
        self.assertEqual(client.get("/predictions").status_code, 503)
