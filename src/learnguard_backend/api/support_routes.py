"""Profile-scoped support ledger and timeline, available to authenticated advisors."""
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from learnguard_backend.api.auth import Principal, request_principal
from learnguard_backend.services.support_tracking import SupportTrackingService

Actor = Annotated[Principal, Depends(request_principal)]

SupportStatus = Literal['not_contacted', 'contacted', 'following_up', 'closed']
SupportAction = Literal['contact_student', 'one_to_one', 'study_plan', 'learning_resources', 'refer_support', 'monitor_progress', 'other']


class SupportWrite(BaseModel):
    model_config = {'extra': 'forbid'}
    status: SupportStatus
    actions: list[SupportAction] = Field(default_factory=list, max_length=7)
    note: str = Field(default='', max_length=4000)
    expected_version: int = Field(ge=0)
    request_id: UUID

    @field_validator('note')
    @classmethod
    def valid_note(cls, value):
        if '\x00' in value:
            raise ValueError('note contains a null character')
        try:
            value.encode('utf-8')
        except UnicodeEncodeError:
            raise ValueError('note must be valid Unicode') from None
        return value.strip()


class SupportStateOut(BaseModel):
    status: SupportStatus
    actions: list[SupportAction]
    version: int
    updated_at: datetime | None
    updated_by: str | None


class SupportSaveOut(SupportStateOut):
    saved_entry_id: str
    replayed: bool


class ProfileHistoryEventOut(BaseModel):
    event_id: str
    kind: Literal['support_update', 'prediction_updated', 'brief_created', 'brief_edited', 'brief_decision']
    occurred_at: datetime
    title: str
    actor_name: str
    note: str | None
    status: SupportStatus | None
    previous_status: SupportStatus | None
    actions: list[SupportAction]
    brief_id: int | None
    brief_version: int | None


class ProfileHistoryOut(BaseModel):
    items: list[ProfileHistoryEventOut]
    limit: int
    offset: int
    has_more: bool
    snapshot_at: datetime


def register_support_routes(app: FastAPI, session_factory):
    def service():
        if session_factory is None:
            raise HTTPException(503, 'database_not_configured')
        return SupportTrackingService(session_factory)

    @app.get('/predictions/{code_module}/{code_presentation}/{student_key}/support', response_model=SupportStateOut, tags=['advisor'])
    def read_support(code_module: str, code_presentation: str, student_key: str, principal: Actor):
        return service().get((code_module, code_presentation, student_key))

    @app.post('/predictions/{code_module}/{code_presentation}/{student_key}/support', response_model=SupportSaveOut, tags=['advisor'])
    def save_support(code_module: str, code_presentation: str, student_key: str, body: SupportWrite, principal: Actor):
        return service().save((code_module, code_presentation, student_key), actor_id=principal.user_id,
            status=body.status, actions=body.actions, note=body.note, expected_version=body.expected_version, request_id=str(body.request_id))

    @app.get('/predictions/{code_module}/{code_presentation}/{student_key}/history', response_model=ProfileHistoryOut, tags=['advisor'])
    def profile_history(code_module: str, code_presentation: str, student_key: str, principal: Actor,
                        limit: Annotated[int, Query(ge=1, le=50)] = 20,
                        offset: Annotated[int, Query(ge=0, le=5000)] = 0,
                        snapshot_at: datetime | None = None):
        return service().history((code_module, code_presentation, student_key), limit=limit, offset=offset, snapshot_at=snapshot_at)
