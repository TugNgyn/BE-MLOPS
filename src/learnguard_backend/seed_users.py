"""Provision advisor and admin accounts from environment variables."""

import os
import sys

from passlib.hash import bcrypt  # type: ignore[import-untyped]
from sqlalchemy.exc import SQLAlchemyError

from learnguard_backend.api.auth import normalize_email
from learnguard_backend.db.models import UserRecord
from learnguard_backend.db.repository import SQLUserRepository
from learnguard_backend.db.session import create_session_factory
from learnguard_backend.settings import BackendSettings, _read_bool


def _read_account(role: str, suffix: str = "") -> UserRecord:
    prefix = f"SEED_{role.upper()}{suffix}"
    email = normalize_email(os.getenv(f"{prefix}_EMAIL", ""))
    name = os.getenv(f"{prefix}_NAME", "").strip() or f"LearnGuard {role.title()}"
    password = os.getenv(f"{prefix}_PASSWORD", "")
    if not email or len(email) > 255 or any(char.isspace() for char in email):
        raise ValueError(f"{prefix}_EMAIL must contain a single email address.")
    if len(name) > 255:
        raise ValueError(f"{prefix}_NAME must be at most 255 characters.")
    if len(password) < 12 or len(password.encode("utf-8")) > 72:
        raise ValueError(f"{prefix}_PASSWORD must be at least 12 characters and at most 72 UTF-8 bytes.")
    return UserRecord(None, email, name, role, bcrypt.using(truncate_error=True).hash(password))


def main() -> int:
    try:
        settings = BackendSettings.from_environment()
        force = _read_bool("SEED_FORCE")
        accounts = [_read_account("advisor"), _read_account("admin")]
        for role, suffix in (("advisor", "_B"), ("advisor", "_C"), ("manager", "")):
            prefix = f"SEED_{role.upper()}{suffix}"
            if any(os.getenv(f"{prefix}_{field}") for field in ("EMAIL", "NAME", "PASSWORD")):
                accounts.append(_read_account(role, suffix))
        if len({account.email for account in accounts}) != len(accounts):
            raise ValueError("Seed account email addresses must be distinct.")
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    if not settings.database_url:
        print("Set DATABASE_URL before seeding users.", file=sys.stderr)
        return 1
    try:
        repository = SQLUserRepository(create_session_factory(settings.database_url))
        results = repository.seed(accounts, force=force)
    except (SQLAlchemyError, ValueError):
        print("Could not seed users. Check DATABASE_URL and the users table.", file=sys.stderr)
        return 1

    for account in accounts:
        print(f"{results[account.email]} {account.email}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
