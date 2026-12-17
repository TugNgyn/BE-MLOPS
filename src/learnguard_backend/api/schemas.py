"""Request and response contracts for authentication and advisor workflows."""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, SecretStr

Role = Literal["advisor", "admin", "manager"]


class LoginRequest(BaseModel):
    email: str
    password: SecretStr


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    role: Role
    display_name: str


class CurrentUserResponse(BaseModel):
    user_id: int
    email: str
    role: Role
    display_name: str


@dataclass
class DecisionRequest:
    action: str
    feedback: str | None = None


@dataclass
class StudentListFilters:
    risk_state: str | None = None
    code_module: str | None = None
    code_presentation: str | None = None
    limit: int = 100
    offset: int = 0


@dataclass
class BriefEditRequest:
    content: dict[str, Any]


@dataclass
class BriefResponse:
    brief_id: int
    prediction_id: int
    version: int
    status: str
    content: dict[str, Any]
