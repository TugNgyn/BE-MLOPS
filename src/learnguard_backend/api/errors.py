"""Sanitised responses for infrastructure failures."""
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

logger = logging.getLogger("learnguard_backend.api")

DATABASE_ERRORS = (OperationalError, InterfaceError, PoolTimeoutError)


def database_unavailable(exc: Exception) -> JSONResponse:
    """503 without internals; only the error class is logged (no SQL, no DSN)."""
    logger.error("[DATABASE] unavailable (%s)", type(exc).__name__)
    return JSONResponse(
        {"detail": {
            "code": "DATABASE_UNAVAILABLE",
            "message": "Hệ thống dữ liệu tạm thời không khả dụng. Vui lòng thử lại sau.",
        }},
        status_code=503,
    )


def install_database_error_handlers(app: FastAPI) -> None:
    async def handler(request: Request, exc: Exception) -> JSONResponse:
        return database_unavailable(exc)

    for error in DATABASE_ERRORS:
        app.add_exception_handler(error, handler)
