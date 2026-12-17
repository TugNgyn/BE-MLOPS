"""Local, opt-in rehearsal controls. One process; no DB or provider mutation."""
from datetime import datetime, timezone
from ipaddress import ip_address
from threading import RLock
from time import monotonic, time
from typing import Any, Literal

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field
from starlette.responses import JSONResponse

from learnguard_backend.services.llm_faults import FaultInjectingLLM


class DemoChange(BaseModel):
    llm_mode: Literal['off', 'timeout', 'invalid', 'uncited'] | None = None
    api_outage: bool | None = None
    duration_seconds: int = Field(default=300, ge=1, le=600)


class DemoControl:
    def __init__(self) -> None:
        self.lock = RLock()
        self.mode = 'off'
        self.outage = False
        self.deadline = 0.0
        self.revision = 0

    def _expire(self) -> None:
        if self.deadline and monotonic() >= self.deadline:
            self.mode, self.outage, self.deadline = 'off', False, 0.0
            self.revision += 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            self._expire()
            remaining = max(0.0, self.deadline - monotonic())
            return {
                'enabled': True, 'llm_mode': self.mode, 'api_outage': self.outage,
                'expires_at': datetime.fromtimestamp(time() + remaining, timezone.utc).isoformat() if remaining else None,
                'remaining_seconds': round(remaining), 'revision': self.revision,
                'scope': 'local-process',
            }

    def change(self, change: DemoChange) -> dict[str, Any]:
        with self.lock:
            self._expire()
            if change.llm_mode is not None:
                self.mode = change.llm_mode
            if change.api_outage is not None:
                self.outage = change.api_outage
            self.deadline = monotonic() + change.duration_seconds if self.mode != 'off' or self.outage else 0.0
            self.revision += 1
            return self.snapshot()

    def reset(self) -> dict[str, Any]:
        return self.change(DemoChange(llm_mode='off', api_outage=False))


def require_local(request: Request) -> None:
    # Do not trust forwarded client addresses. Keep controls off reverse proxies.
    proxy = ('forwarded', 'x-forwarded-for', 'x-forwarded-host', 'x-real-ip')
    try:
        local = bool(request.client and ip_address(request.client.host).is_loopback)
    except ValueError:
        local = False
    if not local or any(header in request.headers for header in proxy):
        raise HTTPException(404, 'not_found')


class DemoOutageMiddleware:
    def __init__(self, app: Any, control: DemoControl) -> None:
        self.app, self.control = app, control

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope['type'] == 'http':
            path = scope.get('path', '')
            group = path.lstrip('/').split('/', 1)[0]
            if group in {'predictions', 'briefs', 'evaluations', 'audit-logs', 'health'} and self.control.snapshot()['api_outage']:
                response = JSONResponse(
                    {'detail': {'code': 'DEMO_API_UNAVAILABLE', 'message': 'Diễn tập local: API tạm thời không khả dụng. Hãy thử lại sau khi khôi phục.'}},
                    status_code=503, headers={'Retry-After': '2', 'Cache-Control': 'no-store'},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class DemoLLMResolver:
    def __init__(self, control: DemoControl, base: Any, configured: bool) -> None:
        self.control, self.base, self.configured = control, base, configured

    def __call__(self) -> Any:
        mode = self.control.snapshot()['llm_mode']
        if mode != 'off':
            return FaultInjectingLLM(mode)
        if self.base is not None:
            return self.base
        if not self.configured:
            from learnguard_backend.services.llm_faults import UnconfiguredLLM
            return UnconfiguredLLM()
        from learnguard_backend.services.llm import get_llm_service
        return get_llm_service()
