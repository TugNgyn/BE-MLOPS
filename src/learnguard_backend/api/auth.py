"""Password authentication, JWT verification, and request authorization."""

from dataclasses import dataclass
from math import ceil
from threading import Lock
from time import monotonic, time
from typing import TypeGuard, cast
from uuid import uuid4

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from jose import ExpiredSignatureError, JWTError, jwt  # type: ignore[import-untyped]
from passlib.hash import bcrypt  # type: ignore[import-untyped]
from sqlalchemy.orm import Session, sessionmaker
from starlette.types import ASGIApp, Receive, Scope, Send

from learnguard_backend.api.errors import DATABASE_ERRORS, database_unavailable
from learnguard_backend.api.schemas import Role, TokenResponse
from learnguard_backend.db.entities import USER_ROLES
from learnguard_backend.db.models import AuditLogRecord, UserRecord
from learnguard_backend.db.repository import SQLAuditLogRepository, SQLUserRepository
from learnguard_backend.settings import BackendSettings

JWT_ALGORITHM = "HS256"
# A full-cost bcrypt hash for lookups that have no usable account hash.
DUMMY_HASH = "$2b$12$VaIGH2CrxzKGEpgn55C.NewgOpOmC8wpXWRm3kD9fEE8UE4TtoRZq"
PUBLIC_ROUTES = {
    ("GET", "/health"), ("GET", "/docs"), ("GET", "/redoc"), ("GET", "/openapi.json"),
    ("POST", "/auth/login"),
    # Scraper endpoint; the route itself 404s anything sent through a proxy.
    ("GET", "/metrics"),
}
# FastAPI installs these as Starlette routes, outside application dependencies.
ADMIN_DOC_ROUTES = {
    ("HEAD", "/openapi.json"), ("HEAD", "/docs"), ("HEAD", "/redoc"),
    ("GET", "/docs/oauth2-redirect"), ("HEAD", "/docs/oauth2-redirect"),
}
MAX_EMAIL_LOCKOUT_SECONDS = 86400


@dataclass
class _EmailAttempts:
    deadline: float
    failures: int = 0
    locked_until: float = 0.0
    lockouts: int = 0
    audited_until: float = 0.0

    def expires(self, window: int) -> float:
        lockout_memory = self.locked_until + window if self.lockouts else 0.0
        return max(self.deadline, lockout_memory, self.audited_until)


@dataclass(frozen=True)
class Principal:
    user_id: int
    email: str
    role: Role
    display_name: str


def validate_auth_settings(settings: BackendSettings) -> None:
    if settings.auth_required and len(settings.jwt_secret.strip()) < 32:
        raise ValueError("JWT_SECRET must be at least 32 characters when AUTH_REQUIRED=true.")
    if settings.app_env.strip().lower() == "production" and not settings.auth_required:
        raise ValueError("AUTH_REQUIRED=false is not allowed when APP_ENV=production.")
    for name in (
        "jwt_expire_minutes", "login_max_attempts", "login_window_seconds",
        "login_max_failures_per_email",
    ):
        if getattr(settings, name) <= 0:
            raise ValueError(f"{name.upper()} must be greater than zero.")
    if not settings.auth_required and (
        not 0 < settings.dev_user_id < 2**63
        or not settings.dev_user_email.strip()
        or settings.dev_user_role not in USER_ROLES
    ):
        raise ValueError("Set DEV_USER_ID, DEV_USER_EMAIL, and DEV_USER_ROLE when AUTH_REQUIRED=false.")


def normalize_email(email: str) -> str:
    return email.strip().lower()


def auth_error(status: int, code: str, message: str) -> HTTPException:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
    return HTTPException(status, detail={"code": code, "message": message}, headers=headers)


def _missing_token() -> HTTPException:
    return auth_error(401, "AUTH_REQUIRED", "A bearer token is required.")


def _invalid_token() -> HTTPException:
    return auth_error(401, "TOKEN_INVALID", "The bearer token is invalid.")


def _expired_token() -> HTTPException:
    return auth_error(401, "TOKEN_EXPIRED", "The bearer token has expired.")


def _verify_password(password: str, user: UserRecord | None) -> bool:
    usable = "\x00" not in password and len(password.encode("utf-8")) <= 72
    if not usable:
        bcrypt.verify("invalid bcrypt input", DUMMY_HASH)
        return False
    if user is not None and bcrypt.identify(user.password_hash):
        try:
            return bcrypt.verify(password, user.password_hash)
        except ValueError:
            # Malformed hashes from old accounts take the dummy verification path.
            pass
    bcrypt.verify(password, DUMMY_HASH)
    return False


class AuthenticationService:
    def __init__(
        self, settings: BackendSettings, session_factory: sessionmaker[Session] | None
    ) -> None:
        self.settings = settings
        self.users = SQLUserRepository(session_factory) if session_factory else None
        self.audit = SQLAuditLogRepository(session_factory) if session_factory else None
        self.expires_in = settings.jwt_expire_minutes * 60
        # Serialize attempts for a key, while unrelated email/IP pairs can
        # verify concurrently. Lock count stays fixed even under random input.
        self._attempt_locks = tuple(Lock() for _ in range(64))
        self._failure_lock = Lock()
        self._failures: dict[tuple[str, str], tuple[float, int]] = {}
        self._email_attempts: dict[str, _EmailAttempts] = {}
        self._next_cleanup = 0.0

    def _reserve_attempt(
        self, key: tuple[str, str], now: float
    ) -> tuple[float, int, _EmailAttempts, int]:
        """Return the pair window and, when rate limited, a Retry-After in seconds.

        An allowed attempt is counted against the email before password
        verification so concurrent requests from many IPs cannot overshoot
        the per-email threshold; a successful login gives it back.
        """
        window = self.settings.login_window_seconds
        with self._failure_lock:
            if now >= self._next_cleanup:
                self._failures = {
                    key: attempt for key, attempt in self._failures.items()
                    if attempt[0] > now
                }
                self._email_attempts = {
                    email: state for email, state in self._email_attempts.items()
                    if state.expires(window) > now
                }
                self._next_cleanup = now + window
            deadline, count = self._failures.get(key, (0.0, 0))
            if deadline <= now:
                deadline, count = now + window, 0

            state = self._email_attempts.get(key[0])
            if state is None or state.expires(window) <= now:
                state = self._email_attempts[key[0]] = _EmailAttempts(now + window)
            elif state.deadline <= now:
                state.deadline, state.failures = now + window, 0

            if state.locked_until > now:
                return deadline, count, state, ceil(state.locked_until - now)
            if state.failures >= self.settings.login_max_failures_per_email:
                lockout = min(
                    window * 2 ** min(state.lockouts, 32),
                    max(window, MAX_EMAIL_LOCKOUT_SECONDS),
                )
                state.lockouts += 1
                state.locked_until = now + lockout
                state.deadline, state.failures = state.locked_until, 0
                return deadline, count, state, ceil(lockout)
            if count >= self.settings.login_max_attempts:
                return deadline, count, state, ceil(deadline - now)
            state.failures += 1
            return deadline, count, state, 0

    def _too_many_attempts(
        self, state: _EmailAttempts, email: str, ip: str, retry_after: int, now: float
    ) -> HTTPException:
        with self._failure_lock:
            audit = state.audited_until <= now
            if audit:
                state.audited_until = now + self.settings.login_window_seconds
        if audit:
            self._audit_login(None, email, ip, "TOO_MANY_ATTEMPTS")
        return HTTPException(
            429,
            detail={"code": "TOO_MANY_ATTEMPTS",
                    "message": "Too many login attempts. Try again later."},
            headers={"Retry-After": str(max(retry_after, 1))},
        )

    def login(self, email: str, password: str, ip: str) -> TokenResponse:
        if self.users is None or self.audit is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        if len(self.settings.jwt_secret.strip()) < 32:
            raise HTTPException(503, detail="auth_not_configured (set JWT_SECRET)")

        email = normalize_email(email)
        valid_email = 0 < len(email) <= 255 and "\x00" not in email
        audit_email = email[:255].replace("\x00", "\ufffd")
        key = (audit_email, ip)

        with self._attempt_locks[hash(key) % len(self._attempt_locks)]:
            now = monotonic()
            deadline, count, state, retry_after = self._reserve_attempt(key, now)
            if retry_after:
                raise self._too_many_attempts(state, audit_email, ip, retry_after, now)

            user = self.users.find_by_email(email) if valid_email else None
            password_matches = _verify_password(password, user)
            if not password_matches or not _active_user(user):
                with self._failure_lock:
                    self._failures[key] = (deadline, count + 1)
                self._audit_login(user, audit_email, ip, "INVALID_CREDENTIALS")
                raise auth_error(401, "INVALID_CREDENTIALS", "Email or password is incorrect.")

            with self._failure_lock:
                state.failures = max(state.failures - 1, 0)
            principal = _principal(user)
            self._audit_login(user, audit_email, ip, "OK")
            return TokenResponse(
                access_token=self.create_access_token(principal),
                expires_in=self.expires_in,
                role=principal.role,
                display_name=principal.display_name,
            )

    def _audit_login(
        self, user: UserRecord | None, email: str, ip: str, reason: str
    ) -> None:
        assert self.audit is not None
        self.audit.append(AuditLogRecord(
            log_id=None,
            user_id=user.user_id if user else None,
            action="login_success" if reason == "OK" else "login_failed",
            entity="auth",
            payload={"actor_email": user.email if user else email, "ip": ip, "reason": reason},
        ))

    def create_access_token(self, user: Principal) -> str:
        issued_at = int(time())
        return jwt.encode(
            {
                "sub": str(user.user_id),
                "email": user.email,
                "role": user.role,
                "iat": issued_at,
                "exp": issued_at + self.expires_in,
                "jti": str(uuid4()),
            },
            self.settings.jwt_secret,
            algorithm=JWT_ALGORITHM,
        )

    def current_user(self, authorization: str | None) -> Principal:
        if authorization is None:
            raise _missing_token()
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token or len(self.settings.jwt_secret.strip()) < 32:
            raise _invalid_token()
        try:
            claims = jwt.decode(
                token,
                self.settings.jwt_secret,
                algorithms=[JWT_ALGORITHM],
                options={f"require_{claim}": True for claim in ("sub", "iat", "exp", "jti")},
            )
            user_id = int(claims["sub"])
        except ExpiredSignatureError as exc:
            raise _expired_token() from exc
        except (JWTError, ValueError, TypeError, OverflowError) as exc:
            raise _invalid_token() from exc

        if (
            not 0 < user_id < 2**63
            or claims["sub"] != str(user_id)
            or type(claims["iat"]) is not int
            or type(claims["exp"]) is not int
            or not claims["jti"]
        ):
            raise _invalid_token()
        if claims["exp"] <= int(time()):
            raise _expired_token()
        if self.users is None:
            raise HTTPException(503, detail="database_not_configured (set DATABASE_URL)")
        user = self.users.get(user_id)
        if (
            not _active_user(user)
            or user.email != claims.get("email")
            or user.role != claims.get("role")
        ):
            raise _invalid_token()
        return _principal(user)

    def dev_user(self) -> Principal:
        user_id = self.settings.dev_user_id
        email = self.settings.dev_user_email.strip()
        role = self.settings.dev_user_role
        if self.users is None:
            # Filesystem-only routes can run in dev without a configured DB.
            return Principal(user_id, email, cast(Role, role), email)
        user = self.users.get(user_id)
        if (
            not _active_user(user)
            or normalize_email(user.email) != normalize_email(email)
            or user.role != role
        ):
            raise HTTPException(503, detail="dev_principal_not_configured (check DEV_USER settings)")
        return _principal(user)


class AuthenticationMiddleware:
    def __init__(self, app: ASGIApp, auth: AuthenticationService) -> None:
        self.app = app
        self.auth = auth

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root_path = scope.get("root_path", "")
        if root_path and (path == root_path or path.startswith(root_path + "/")):
            path = path[len(root_path):]
        route = (scope["method"], path)
        if route in PUBLIC_ROUTES:
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        authorization = request.headers.get("Authorization")
        try:
            if self.auth.settings.auth_required or authorization is not None:
                principal = await run_in_threadpool(self.auth.current_user, authorization)
            else:
                principal = await run_in_threadpool(self.auth.dev_user)
            if route in ADMIN_DOC_ROUTES and principal.role != "admin":
                raise auth_error(403, "FORBIDDEN", "Administrator access is required.")
            request.state.principal = principal
        except HTTPException as exc:
            response = JSONResponse(
                {"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers
            )
            await response(scope, receive, send)
            return
        except DATABASE_ERRORS as exc:
            # The principal lookup runs outside FastAPI's exception handlers.
            await database_unavailable(exc)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def request_principal(request: Request) -> Principal:
    return request.state.principal


def _active_user(user: UserRecord | None) -> TypeGuard[UserRecord]:
    return user is not None and user.user_id is not None and user.active and user.role in USER_ROLES


def _principal(user: UserRecord) -> Principal:
    assert user.user_id is not None
    return Principal(user.user_id, user.email, cast(Role, user.role), user.full_name)
