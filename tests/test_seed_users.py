"""Exercise account seeding through its module entry point."""

import os
import secrets
import sqlite3
import subprocess
import sys

from passlib.hash import bcrypt
from test_auth import ADMIN_EMAIL, ADVISOR_EMAIL, AuthDatabaseTestCase


class SeedUsersTests(AuthDatabaseTestCase):
    def test_additional_demo_accounts_are_idempotent(self):
        extras = {}
        for prefix, email in (("ADVISOR_B", "b@example.invalid"), ("ADVISOR_C", "c@example.invalid"), ("MANAGER", "manager@example.invalid")):
            extras[f"SEED_{prefix}_EMAIL"] = email
            extras[f"SEED_{prefix}_PASSWORD"] = secrets.token_urlsafe(18)
        for _ in range(2):
            result = self.run_seed(**extras)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.users()), 5)
        self.assertEqual(sum(row[2] == "advisor" for row in self.users()), 3)
        self.assertEqual(sum(row[2] == "manager" for row in self.users()), 1)

    def setUp(self):
        super().setUp()
        self.seed_env = {
            **os.environ,
            "DATABASE_URL": self.database_url,
            "SEED_ADVISOR_EMAIL": f" {ADVISOR_EMAIL.upper()} ",
            "SEED_ADVISOR_NAME": "Seeded Advisor",
            "SEED_ADVISOR_PASSWORD": secrets.token_urlsafe(18),
            "SEED_ADMIN_EMAIL": ADMIN_EMAIL,
            "SEED_ADMIN_NAME": "",
            "SEED_ADMIN_PASSWORD": secrets.token_urlsafe(18),
            "SEED_FORCE": "false",
        }

    def run_seed(self, **overrides):
        return subprocess.run(
            [sys.executable, "-m", "learnguard_backend.seed_users"],
            env={**self.seed_env, **overrides}, capture_output=True, text=True,
            timeout=20, check=False,
        )

    def users(self):
        with sqlite3.connect(self.db_path) as db:
            return db.execute(
                "SELECT email, full_name, role, password_hash, active FROM users ORDER BY role"
            ).fetchall()

    def test_force_restores_role_name_and_active_flag(self):
        self.assertEqual(self.run_seed().returncode, 0)
        with sqlite3.connect(self.db_path) as db:
            db.execute(
                "UPDATE users SET role = 'admin', full_name = 'Changed', active = 0 "
                "WHERE email = ?", (ADVISOR_EMAIL,),
            )
        changed = self.users()
        result = self.run_seed()
        self.assertEqual(result.stdout.splitlines(), [
            f"exists {ADVISOR_EMAIL}", f"exists {ADMIN_EMAIL}",
        ])
        self.assertEqual(self.users(), changed)
        result = self.run_seed(SEED_FORCE="true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            f"updated {ADVISOR_EMAIL}", f"updated {ADMIN_EMAIL}",
        ])
        advisor = next(row for row in self.users() if row[0] == ADVISOR_EMAIL)
        self.assertEqual((advisor[1], advisor[2], advisor[4]), ("Seeded Advisor", "advisor", 1))

    def test_seeding_is_idempotent_and_force_rotates_password(self):
        result = self.run_seed()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            f"created {ADVISOR_EMAIL}", f"created {ADMIN_EMAIL}",
        ])
        admin, advisor = self.users()
        self.assertEqual(admin[:3], (ADMIN_EMAIL, "LearnGuard Admin", "admin"))
        self.assertEqual(advisor[:3], (ADVISOR_EMAIL, "Seeded Advisor", "advisor"))
        self.assertEqual(advisor[4], 1)
        self.assertTrue(bcrypt.verify(self.seed_env["SEED_ADVISOR_PASSWORD"], advisor[3]))

        replacement = secrets.token_urlsafe(18)
        result = self.run_seed(SEED_ADVISOR_PASSWORD=replacement)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            f"exists {ADVISOR_EMAIL}", f"exists {ADMIN_EMAIL}",
        ])
        self.assertEqual(self.users(), [admin, advisor])

        result = self.run_seed(SEED_ADVISOR_PASSWORD=replacement, SEED_FORCE="true")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            f"updated {ADVISOR_EMAIL}", f"updated {ADMIN_EMAIL}",
        ])
        updated = self.users()[1]
        self.assertEqual(updated[:3], advisor[:3])
        self.assertTrue(bcrypt.verify(replacement, updated[3]))

    def test_short_password_fails_before_writing_either_user(self):
        short = secrets.token_hex(5)
        result = self.run_seed(SEED_ADMIN_PASSWORD=short)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("SEED_ADMIN_PASSWORD", result.stderr)
        self.assertNotIn(short, result.stderr)
        self.assertEqual(self.users(), [])

    def test_same_email_for_both_roles_fails_before_writing_users(self):
        result = self.run_seed(SEED_ADMIN_EMAIL=ADVISOR_EMAIL)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.users(), [])
