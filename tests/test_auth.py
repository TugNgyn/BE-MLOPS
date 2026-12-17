"""JWT, account state, role checks, and login audit through the HTTP API."""

import json
import os
import secrets
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest.mock import patch

from fastapi.testclient import TestClient
from jose import jwt
from passlib.hash import bcrypt

from learnguard_backend.api.app import create_app
from learnguard_backend.settings import BackendSettings

JWT_SECRET = "jwt-secret-for-tests-only-32-chars"
ADVISOR_EMAIL = "advisor@example.test"
ADMIN_EMAIL = "admin@example.test"
PASSWORD = secrets.token_urlsafe(18)


class AuthDatabaseTestCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db_path = Path(directory.name) / "auth.sqlite"
        self.database_url = f"sqlite:///{self.db_path}"
        with sqlite3.connect(self.db_path) as db:
            db.executescript("""
                CREATE TABLE users (
                    user_id INTEGER PRIMARY KEY, email VARCHAR(255) UNIQUE NOT NULL,
                    full_name VARCHAR(255) NOT NULL, role VARCHAR(16) NOT NULL,
                    password_hash VARCHAR(255) NOT NULL, active BOOLEAN NOT NULL DEFAULT 1,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE audit_logs (
                    log_id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(user_id),
                    action TEXT NOT NULL, entity TEXT NOT NULL, entity_id TEXT,
                    payload JSON NOT NULL, at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)


class AuthenticatedTestCase(AuthDatabaseTestCase):
    @classmethod
    def setUpClass(cls):
        cls.password_hash = bcrypt.using(rounds=4).hash(PASSWORD)

    def setUp(self):
        super().setUp()
        with sqlite3.connect(self.db_path) as db:
            db.executemany(
                "INSERT INTO users (user_id, email, full_name, role, password_hash, active) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (1, ADVISOR_EMAIL, "Example Advisor", "advisor", self.password_hash, 1),
                    (2, ADMIN_EMAIL, "Example Admin", "admin", self.password_hash, 1),
                    (3, "inactive@example.test", "Inactive", "advisor", self.password_hash, 0),
                ],
            )
        self.app = create_app(BackendSettings(
            database_url=self.database_url, jwt_secret=JWT_SECRET,
            login_max_attempts=2, login_window_seconds=30,
        ))
        self.client = TestClient(self.app)

    def login(self, email=ADVISOR_EMAIL, password=PASSWORD, client=None):
        return (client or self.client).post(
            "/auth/login", json={"email": email, "password": password}
        )

    def bearer(self, email=ADVISOR_EMAIL):
        return {"Authorization": f"Bearer {self.login(email).json()['access_token']}"}

class AuthEndpointTests(AuthenticatedTestCase):
    def test_login_and_me_contract(self):
        response = self.login(" ADVISOR@EXAMPLE.TEST ")
        self.assertEqual(response.status_code, 200, response.text)
        token = response.json().pop("access_token")
        self.assertEqual(
            {key: value for key, value in response.json().items() if key != "access_token"},
            {"token_type": "bearer", "expires_in": 28800,
             "role": "advisor", "display_name": "Example Advisor"},
        )
        claims = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
        self.assertEqual(claims["sub"], "1")
        self.assertEqual(claims["email"], ADVISOR_EMAIL)
        self.assertEqual(claims["role"], "advisor")
        self.assertEqual(claims["exp"] - claims["iat"], 28800)
        self.assertTrue(claims["jti"])
        self.assertNotEqual(self.login().json()["access_token"], token)
        response = self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "user_id": 1, "email": ADVISOR_EMAIL, "role": "advisor",
            "display_name": "Example Advisor",
        })

    def test_login_failure_envelope_and_audit(self):
        responses = [
            self.login(ADVISOR_EMAIL, "wrong password"),
            self.login("missing@example.test"),
            self.login("inactive@example.test"),
        ]
        for response in responses:
            self.assertEqual(response.status_code, 401)
            self.assertEqual(response.json(), responses[0].json())
            self.assertEqual(response.json()["detail"]["code"], "INVALID_CREDENTIALS")
        self.assertEqual(self.login(ADMIN_EMAIL).status_code, 200)
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                "SELECT user_id, action, payload FROM audit_logs ORDER BY log_id"
            ).fetchall()
        self.assertEqual([(user_id, action) for user_id, action, _ in rows], [
            (1, "login_failed"), (None, "login_failed"), (3, "login_failed"),
            (2, "login_success"),
        ])
        for row, email in zip(
            rows, (ADVISOR_EMAIL, "missing@example.test", "inactive@example.test", ADMIN_EMAIL)
        ):
            self.assertEqual(json.loads(row[2]), {
                "actor_email": email, "ip": "testclient",
                "reason": "OK" if row[1] == "login_success" else "INVALID_CREDENTIALS",
            })

    def test_rate_limit_scoped_to_email_and_ip_and_expires(self):
        with patch("learnguard_backend.api.auth.monotonic", return_value=100) as clock:
            for _ in range(2):
                self.assertEqual(self.login(password="incorrect").status_code, 401)
            response = self.login("ADVISOR@EXAMPLE.TEST")
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()["detail"]["code"], "TOO_MANY_ATTEMPTS")
            self.assertEqual(self.login(ADMIN_EMAIL).status_code, 200)
            other_ip = TestClient(self.app, client=("192.0.2.1", 50000))
            self.assertEqual(self.login(client=other_ip).status_code, 200)
            clock.return_value = 131
            self.assertEqual(self.login().status_code, 200)

    def test_rate_limited_requests_skip_bcrypt_and_audit_once_per_window(self):
        with patch("learnguard_backend.api.auth.monotonic", return_value=100) as clock:
            for _ in range(2):
                self.login(password="incorrect")
            with patch("learnguard_backend.api.auth.bcrypt.verify") as verify:
                for _ in range(3):
                    response = self.login()
                    self.assertEqual(response.status_code, 429)
                    self.assertEqual(response.headers["Retry-After"], "30")
                verify.assert_not_called()
            clock.return_value = 131
            for _ in range(2):
                self.login(password="incorrect")
            self.assertEqual(self.login().status_code, 429)
        with sqlite3.connect(self.db_path) as db:
            reasons = [json.loads(payload)["reason"] for (payload,) in db.execute(
                "SELECT payload FROM audit_logs WHERE action = 'login_failed' ORDER BY log_id"
            )]
        self.assertEqual(reasons, ["INVALID_CREDENTIALS"] * 2 + ["TOO_MANY_ATTEMPTS"]
                         + ["INVALID_CREDENTIALS"] * 2 + ["TOO_MANY_ATTEMPTS"])

    def test_per_email_limit_across_ips_with_growing_retry_after(self):
        app = create_app(BackendSettings(
            database_url=self.database_url, jwt_secret=JWT_SECRET,
            login_max_attempts=2, login_window_seconds=30, login_max_failures_per_email=3,
        ))
        clients = [TestClient(app, client=(f"192.0.2.{n}", 50000)) for n in range(10)]
        with patch("learnguard_backend.api.auth.monotonic", return_value=100) as clock:
            for client in clients[:3]:
                self.assertEqual(self.login(password="x", client=client).status_code, 401)
            response = self.login(client=clients[3])
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.json()["detail"]["code"], "TOO_MANY_ATTEMPTS")
            self.assertEqual(response.headers["Retry-After"], "30")
            self.assertEqual(self.login(ADMIN_EMAIL, client=clients[3]).status_code, 200)
            clock.return_value = 130
            for client in clients[4:7]:
                self.assertEqual(self.login(password="x", client=client).status_code, 401)
            response = self.login(client=clients[7])
            self.assertEqual(response.status_code, 429)
            self.assertEqual(response.headers["Retry-After"], "60")
            clock.return_value = 190
            self.assertEqual(self.login(client=clients[8]).status_code, 200)

    def test_required_expired_and_tampered_tokens(self):
        claims = jwt.get_unverified_claims(self.login().json()["access_token"])
        claims["exp"] = int(time()) - 60
        expired = jwt.encode(claims, JWT_SECRET, algorithm="HS256")
        current_token = self.login().json()["access_token"]
        head, payload, signature = current_token.split(".")
        signature = ("A" if signature[0] != "A" else "B") + signature[1:]
        tampered = f"{head}.{payload}.{signature}"
        for header, code in (
            (None, "AUTH_REQUIRED"), ("Basic invalid", "TOKEN_INVALID"),
            (f"Bearer {expired}", "TOKEN_EXPIRED"), (f"Bearer {tampered}", "TOKEN_INVALID"),
        ):
            for path in ("/auth/me", "/predictions"):
                with self.subTest(path=path, code=code):
                    response = self.client.get(
                        path, headers={"Authorization": header} if header else {}
                    )
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.json()["detail"]["code"], code)

    def test_disabled_or_changed_accounts_invalidate_existing_tokens(self):
        headers = self.bearer()
        with sqlite3.connect(self.db_path) as db:
            db.execute("UPDATE users SET role = 'admin' WHERE user_id = 1")
        self.assertEqual(self.client.get("/auth/me", headers=headers).status_code, 401)
        headers = self.bearer()
        with sqlite3.connect(self.db_path) as db:
            db.execute("UPDATE users SET active = 0 WHERE user_id = 1")
        self.assertEqual(self.client.get("/auth/me", headers=headers).status_code, 401)

    def test_advisor_is_denied_unlisted_routes(self):
        advisor, admin = self.bearer(), self.bearer(ADMIN_EMAIL)
        with patch("learnguard_backend.api.authorization.ADVISOR_ROUTES", {("GET", "/auth/me")}):
            response = self.client.get("/predictions?limit=0", headers=advisor)
            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.json()["detail"]["code"], "FORBIDDEN")
            self.assertEqual(
                self.client.get("/predictions?limit=0", headers=admin).status_code, 422
            )
        @self.app.get("/predictions/future-feature")
        def future_feature():
            return {"available": True}

        self.assertEqual(self.client.get("/predictions/future-feature", headers=advisor).status_code, 403)
        self.assertEqual(self.client.get("/predictions/future-feature", headers=admin).status_code, 200)

    def test_advisor_cannot_access_model_card_or_monitoring(self):
        advisor, admin = self.bearer(), self.bearer(ADMIN_EMAIL)
        for path in ("/model-card", "/monitoring/status"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path, headers=advisor).status_code, 403)
                self.assertNotEqual(self.client.get(path, headers=admin).status_code, 403)

    def test_rbac_for_all_route_groups(self):
        advisor, admin = self.bearer(), self.bearer(ADMIN_EMAIL)
        for method, path, allowed_status, admin_only in (
            ("GET", "/predictions?limit=0", 422, False),
            ("POST", "/briefs/generate", 422, False),
            ("GET", "/briefs/chat/quick-prompts", 200, False),
            ("GET", "/evaluations", 503, True),
            ("GET", "/evaluations/run-status", 200, True),
            ("GET", "/evaluations/example", 503, True),
            ("POST", "/evaluations/run", 503, True),
            ("GET", "/audit-logs", 200, True),
        ):
            with self.subTest(path=path):
                self.assertEqual(self.client.request(method, path).status_code, 401)
                response = self.client.request(method, path, headers=advisor)
                self.assertEqual(response.status_code, 403 if admin_only else allowed_status)
                if admin_only:
                    self.assertEqual(response.json()["detail"]["code"], "FORBIDDEN")
                self.assertEqual(
                    self.client.request(method, path, headers=admin).status_code,
                    allowed_status,
                )

    def test_manager_login_preserves_role_in_jwt_and_identity(self):
        email = "manager@example.test"
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO users (email, full_name, role, password_hash) VALUES (?, ?, ?, ?)",
                (email, "Example Manager", "manager", self.password_hash),
            )
        login = self.login(email)
        self.assertEqual(login.status_code, 200, login.text)
        self.assertEqual(login.json()["role"], "manager")
        identity = self.client.get("/auth/me", headers=self.bearer(email))
        self.assertEqual(identity.status_code, 200, identity.text)
        self.assertEqual(identity.json()["role"], "manager")

    def test_public_routes_and_other_paths(self):
        for path in ("/health", "/docs", "/redoc", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get("/unknown").status_code, 401)

    def test_docs_can_be_disabled(self):
        client = TestClient(create_app(BackendSettings(
            database_url=self.database_url, jwt_secret=JWT_SECRET, docs_enabled=False,
        )))
        self.assertEqual(client.get("/health").status_code, 200)
        for path in ("/docs", "/redoc", "/openapi.json"):
            with self.subTest(path=path):
                self.assertEqual(client.get(path).status_code, 404)

    def test_proxy_root_path_keeps_public_routes_and_rbac(self):
        client = TestClient(self.app, root_path="/api")
        self.assertEqual(client.get("/api/health").status_code, 200)
        response = client.get("/api/evaluations/run-status", headers=self.bearer())
        self.assertEqual(response.status_code, 403)


class AuthSettingsTests(unittest.TestCase):
    def test_required_by_default_and_validates_secret_length(self):
        for secret in ("", "short", " " * 32):
            with self.subTest(secret=secret), self.assertRaisesRegex(ValueError, "JWT_SECRET"):
                create_app(BackendSettings(jwt_secret=secret))

    def test_reads_auth_environment(self):
        with patch.dict(os.environ, {
            "AUTH_REQUIRED": "false", "JWT_EXPIRE_MINUTES": "12",
            "LOGIN_MAX_ATTEMPTS": "3", "LOGIN_WINDOW_SECONDS": "120",
            "LOGIN_MAX_FAILURES_PER_EMAIL": "7", "APP_ENV": "staging",
            "DOCS_ENABLED": "false",
        }):
            settings = BackendSettings.from_environment()
        self.assertFalse(settings.auth_required)
        self.assertEqual(settings.jwt_expire_minutes, 12)
        self.assertEqual(settings.login_max_attempts, 3)
        self.assertEqual(settings.login_window_seconds, 120)
        self.assertEqual(settings.login_max_failures_per_email, 7)
        self.assertEqual(settings.app_env, "staging")
        self.assertFalse(settings.docs_enabled)

    def test_environment_defaults(self):
        with patch.dict(os.environ, {}), patch("learnguard_backend.settings.load_dotenv"):
            for name in ("LOGIN_MAX_FAILURES_PER_EMAIL", "APP_ENV", "DOCS_ENABLED"):
                os.environ.pop(name, None)
            settings = BackendSettings.from_environment()
        self.assertEqual(settings.login_max_failures_per_email, 20)
        self.assertEqual(settings.app_env, "development")
        self.assertTrue(settings.docs_enabled)

    def test_production_refuses_disabled_auth(self):
        dev = {"auth_required": False, "dev_user_id": 1, "dev_user_email": "dev@example.test",
                   "dev_user_role": "admin"}
        for env in ("production", " Production "):
            with self.subTest(env=env), self.assertRaisesRegex(
                ValueError, "AUTH_REQUIRED=false is not allowed when APP_ENV=production"
            ):
                create_app(BackendSettings(app_env=env, **dev))
        create_app(BackendSettings(app_env="development", **dev))
        create_app(BackendSettings(app_env="production", jwt_secret=JWT_SECRET))

    def test_per_email_limit_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "LOGIN_MAX_FAILURES_PER_EMAIL"):
            create_app(BackendSettings(jwt_secret=JWT_SECRET, login_max_failures_per_email=0))


if __name__ == "__main__":
    unittest.main()
