"""Real PostgreSQL workflow with JWT, advisor feedback and a fake provider."""
import json
import unittest
import uuid
from types import SimpleNamespace

from fastapi.testclient import TestClient
from passlib.hash import bcrypt
from sqlalchemy import text

from learnguard_backend.api.app import create_app
from learnguard_backend.db.models import ChatMessageRecord, UserRecord
from learnguard_backend.db.repository import (
    SQLChatRepository,
    SQLMLPredictionRepository,
    SQLUserRepository,
)
from learnguard_backend.db.session import create_session_factory
from learnguard_backend.settings import BackendSettings

DSN = 'postgresql://learnguard:learnguard@localhost:5432/learnguard'

class AuthenticatedWorkflowTests(unittest.TestCase):
    def test_advisor_workflow_persists_actor_feedback_and_chat_calls(self):
        factory = create_session_factory(DSN)
        try:
            with factory() as session: session.execute(text('SELECT 1'))
        except Exception:  # noqa: BLE001
            self.skipTest('test PostgreSQL unavailable')
        users = SQLUserRepository(factory)
        email = f'test-{uuid.uuid4().hex}@example.test'
        users.seed([UserRecord(None, email, 'Test advisor', 'advisor', bcrypt.using(rounds=4).hash('test-workflow-password'))], force=False)
        user = users.find_by_email(email)
        record = SQLMLPredictionRepository(factory).list(status='scored', code_presentation='2014B', limit=1, offset=10).items[0]
        ref = {k: getattr(record, k) for k in ('code_module', 'code_presentation', 'student_key')}
        feature = json.loads(record.top_signals_json)[0]['feature_name']
        calls = []
        def complete(messages, **kwargs):
            calls.append(messages)
            return SimpleNamespace(content=json.dumps({'summary': 'Review evidence',
                'reasons': [{'text': 'Observed signal', 'evidence_features': [feature]}],
                'support_suggestions': ['Advisor review'], 'limitations': ['Day 27 only']}),
                model='fake-provider', latency_ms=10, cost_usd=.001,
                usage=SimpleNamespace(total_tokens=20, prompt_tokens=10, completion_tokens=10))
        client = TestClient(create_app(BackendSettings(database_url=DSN, jwt_secret='workflow-test-secret-at-least-32-characters'),
                                      llm_service=SimpleNamespace(complete=complete)))
        brief_id = sid = None
        with factory.begin() as session:
            session.execute(text(
                "INSERT INTO advisor_assignments "
                "(code_module, code_presentation, student_key, advisor_id, assigned_by, assigned_at) "
                "VALUES (:code_module, :code_presentation, :student_key, :actor, :actor, now())"
            ), {**ref, "actor": user.user_id})
        try:
            login = client.post('/auth/login', json={'email': email, 'password': 'test-workflow-password'})
            self.assertEqual(login.status_code, 200)
            headers = {'Authorization': 'Bearer ' + login.json()['access_token']}
            self.assertEqual(client.get('/predictions').status_code, 401)
            generated = client.post('/briefs/generate', json=ref, headers=headers)
            self.assertEqual(generated.status_code, 200, generated.text)
            brief_id = generated.json()['brief_id']
            decision = client.post(f'/briefs/{brief_id}/decision', json={'decision': 'accepted', 'feedback': 'Checked original signals'}, headers=headers)
            self.assertEqual(decision.status_code, 200, decision.text)
            self.assertEqual(decision.json()['feedback'], 'Checked original signals')
            latest = client.get(f"/predictions/{record.code_module}/{record.code_presentation}/{record.student_key}/brief", headers=headers)
            self.assertEqual(latest.json()['brief_id'], brief_id)
            self.assertEqual(latest.json()['review_status'], 'accepted')
            created = client.post('/briefs/chat/sessions', json=ref, headers=headers)
            self.assertEqual(created.status_code, 200, created.text)
            sid = created.json()['session_id']
            repo = SQLChatRepository(factory)
            for i in range(24):
                repo.add_message(ChatMessageRecord(None, sid, 'advisor' if i % 2 == 0 else 'assistant', f'history-{i}'))
            response = client.post(f'/briefs/chat/sessions/{sid}/messages', json={'content': 'Explain current signals'}, headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            contents = [m['content'] for m in calls[-1]]
            self.assertIn('history-23', contents)
            self.assertNotIn('history-0', contents)
            with factory() as session:
                row = session.execute(text('SELECT user_id,feedback FROM decisions WHERE brief_id=:id ORDER BY decision_id DESC LIMIT 1'), {'id': brief_id}).first()
                self.assertEqual(tuple(row), (user.user_id, 'Checked original signals'))
                count = session.execute(text("SELECT count(*) FROM llm_calls WHERE model='fake-provider' AND brief_id IS NULL")).scalar_one()
                self.assertGreaterEqual(count, 1)
        finally:
            with factory() as session, session.begin():
                if sid:
                    session.execute(text('DELETE FROM chat_messages WHERE session_id=:id'), {'id': sid})
                    session.execute(text('DELETE FROM chat_sessions WHERE session_id=:id'), {'id': sid})
                if brief_id:
                    for table in ('decisions', 'llm_calls'):
                        session.execute(text(f'DELETE FROM {table} WHERE brief_id=:id'), {'id': brief_id})
                    session.execute(text('DELETE FROM briefs WHERE brief_id=:id'), {'id': brief_id})
                session.execute(text('DELETE FROM audit_logs WHERE user_id=:id'), {'id': user.user_id})
                session.execute(text("DELETE FROM advisor_assignments WHERE advisor_id=:id"),
                                {"id": user.user_id})
                session.execute(text('DELETE FROM users WHERE user_id=:id'), {'id': user.user_id})
                session.execute(text("DELETE FROM llm_calls WHERE model='fake-provider' AND brief_id IS NULL"))
