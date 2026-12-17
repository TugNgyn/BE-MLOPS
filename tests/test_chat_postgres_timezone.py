"""PostgreSQL preserves chat timestamps and their UTC offset through API serialization."""
import os
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from learnguard_backend.api.app import _to_chat_message_out, _to_chat_session_out
from learnguard_backend.db.entities import ChatMessage, ChatSession, User
from learnguard_backend.db.repository import SQLChatRepository


@pytest.mark.skipif(not os.getenv("CHAT_TEST_PG_DSN"), reason="disposable PostgreSQL not requested")
def test_chat_timestamps_preserve_instants_in_non_utc_timezone():
    dsn = os.environ["CHAT_TEST_PG_DSN"]
    url = make_url(dsn)
    assert (url.host, url.port, url.database) == ("127.0.0.1", 55432, "gapqa")
    engine = create_engine(dsn)
    instant = datetime(2026, 1, 2, 12, 30, tzinfo=timezone.utc)
    try:
        with Session(engine) as session:
            session.execute(text("SET LOCAL TIME ZONE 'Asia/Ho_Chi_Minh'"))
            user = User(email="timezone-test@example.test", full_name="Test", role="advisor", password_hash="!")
            session.add(user)
            session.flush()
            chat = ChatSession(student_key="a" * 16, code_module="AAA", code_presentation="2014B",
                               user_id=user.user_id, title="Test", status="active",
                               created_at=instant, updated_at=instant)
            session.add(chat)
            session.flush()
            message = ChatMessage(session_id=chat.session_id, role="advisor", content="Test",
                                  cited_evidence=[], tokens_used=0, created_at=instant)
            session.add(message)
            session.flush()
            session.expire_all()
            session_out = _to_chat_session_out(SQLChatRepository._to_session_record(chat))
            message_out = _to_chat_message_out(SQLChatRepository._to_message_record(message))
            for value in (session_out.created_at, session_out.updated_at, message_out.created_at):
                assert value is not None
                parsed = datetime.fromisoformat(value)
                assert parsed.utcoffset() == timedelta(hours=7)
                assert parsed.astimezone(timezone.utc) == instant
            session.rollback()
    finally:
        engine.dispose()
