"""Advisor ledger: durable notes, optimistic concurrency, replay safety and scoped history."""
import json
import unittest
from datetime import datetime, timedelta, timezone
from uuid import uuid4
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import select
from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import AdvisorAssignment, AuditLog, Brief, Decision, LLMCall, MLPrediction, PredictionRescore, SupportCase, SupportEntry, User
from learnguard_backend.settings import BackendSettings
from dev_settings import dev_settings
from test_ai_failure_controls import _sqlite_factory


class SupportTrackingTests(unittest.TestCase):
    def setUp(self):
        self.factory = _sqlite_factory()
        self.addCleanup(self.factory.kw['bind'].dispose)
        self.key = 'aaaaaaaaaaaaaaaa'
        self.url = f'/predictions/AAA/2014B/{self.key}'
        self.other_url = f'/predictions/BBB/2014B/{self.key}'
        self.at = datetime.now(timezone.utc) - timedelta(days=3)
        with self.factory.begin() as s:
            s.add(User(user_id=1, email='dev@example.test', full_name='Cố vấn A', role='admin', password_hash='!', active=True))
            s.add(User(user_id=2, email='advisor@example.test', full_name='Cố vấn B', role='advisor', password_hash='!', active=True))
            for module in ['AAA', 'BBB']:
                s.add(MLPrediction(code_module=module, code_presentation='2014B', student_key=self.key,
                    split='test', risk_score=.8, predicted_label=1, threshold=.5, uncertainty=.1, status='scored',
                    model_version='model', snapshot_version='snapshot', cutoff_day=27, run_id='run-' + module,
                    features_json='{}', scored_at=self.at))
        patcher = patch('learnguard_backend.api.app.get_session_factory', return_value=self.factory)
        patcher.start(); self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(dev_settings(database_url='sqlite://')))

    def body(self, **updates):
        return dict(status='contacted', actions=['one_to_one'], note='Đã trao đổi về tiến độ học tập.', expected_version=0, request_id=str(uuid4()), **updates)

    def test_read_is_virtual_and_save_is_atomic_and_replayable(self):
        response = self.client.get(self.url + '/support')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['version'], 0)
        with self.factory() as s:
            self.assertEqual(s.query(SupportCase).count(), 0)
        body = self.body()
        saved = self.client.post(self.url + '/support', json=body)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json()['version'], 1)
        self.assertEqual(saved.json()['updated_by'], 'Cố vấn A')
        replay = self.client.post(self.url + '/support', json=body)
        self.assertEqual(replay.status_code, 200, replay.text)
        self.assertTrue(replay.json()['replayed'])
        self.assertEqual(replay.json()['version'], 1)
        with self.factory() as s:
            self.assertEqual(s.query(SupportEntry).count(), 1)
            log = s.query(AuditLog).filter_by(action='support_record').one()
            self.assertNotIn(body['note'], json.dumps(log.payload))
            self.assertEqual(s.query(LLMCall).count(), 0)
            self.assertEqual(s.get(MLPrediction, ('AAA', '2014B', self.key)).run_id, 'run-AAA')
        changed = {**body, 'note': 'Changed payload'}
        self.assertEqual(self.client.post(self.url + '/support', json=changed).status_code, 409)

    def test_conflicts_and_reopening_keep_previous_notes(self):
        first = self.body()
        self.client.post(self.url + '/support', json=first)
        conflicting = {**first, 'request_id': str(uuid4()), 'note': 'Ghi chú mới'}
        self.assertEqual(self.client.post(self.url + '/support', json=conflicting).status_code, 409)
        second = {**conflicting, 'expected_version': 1, 'status': 'closed'}
        self.assertEqual(self.client.post(self.url + '/support', json=second).json()['version'], 2)
        third = {**second, 'expected_version': 2, 'request_id': str(uuid4()), 'status': 'following_up', 'note': 'Theo dõi thêm sau trao đổi.'}
        self.assertEqual(self.client.post(self.url + '/support', json=third).json()['status'], 'following_up')
        history = self.client.get(self.url + '/history').json()['items']
        notes = [event['note'] for event in history if event['kind'] == 'support_update']
        self.assertEqual(len(notes), 3)
        self.assertIn(first['note'], notes)

    def test_validation_empty_changes_and_cross_profile_replay(self):
        empty = {**self.body(), 'status': 'not_contacted', 'actions': [], 'note': '   '}
        self.assertEqual(self.client.post(self.url + '/support', json=empty).status_code, 400)
        for updates in [{'status': 'dangerous'}, {'actions': ['unknown']}, {'note': 'x' * 4001}, {'note': 'x\x00y'}, {'expected_version': -1}, {'request_id': 'invalid'}]:
            response = self.client.post(self.url + '/support', json={**self.body(), **updates})
            self.assertEqual(response.status_code, 422, response.text)
        body = self.body()
        self.client.post(self.url + '/support', json=body)
        self.assertEqual(self.client.post(self.other_url + '/support', json=body).status_code, 409)
        self.assertEqual(self.client.get(self.other_url + '/support').json()['version'], 0)
        self.assertEqual(self.client.get('/predictions/AAA/2014B/missing/support').status_code, 404)

    def test_history_sources_scope_pagination_and_snapshot(self):
        with self.factory.begin() as s:
            for brief_id, module in [(1, 'AAA'), (2, 'BBB')]:
                s.add(Brief(brief_id=brief_id, code_module=module, code_presentation='2014B', student_key=self.key,
                    version=2, content={'summary': 'Only current text'}, citations=[], status='accepted', created_by=1, created_at=self.at))
            s.flush()
            for log_id, action in [(1, 'brief_generate'), (2, 'brief_edit')]:
                s.add(AuditLog(log_id=log_id, user_id=1, action=action, entity='brief', entity_id='1',
                    payload={'version': 1}, at=self.at + timedelta(hours=log_id)))
            s.add(Decision(decision_id=1, brief_id=1, user_id=2, action='accept', feedback='Đã xác minh số liệu.', decided_at=self.at + timedelta(hours=4)))
            s.add(Decision(decision_id=2, brief_id=2, user_id=1, action='reject', feedback='PRIVATE_OTHER_MODULE', decided_at=self.at + timedelta(hours=5)))
            s.add(PredictionRescore(request_id=str(uuid4()), code_module='AAA', code_presentation='2014B', student_key=self.key,
                actor_id=1, state='confirmed', before_json='{}', after_json=json.dumps({'run_id': 'run-AAA'}), artifact_stamp='s',
                created_at=self.at, confirmed_at=self.at + timedelta(hours=3)))
        self.client.post(self.url + '/support', json=self.body())
        first = self.client.get(self.url + '/history?limit=2').json()
        # A new entry after the first page must not shift subsequent snapshot pages.
        self.client.post(self.url + '/support', json={**self.body(), 'expected_version': 1, 'note': 'AFTER_SNAPSHOT'})
        all_items = list(first['items'])
        for offset in [2, 4]:
            page = self.client.get(self.url + '/history', params={'limit': 2, 'offset': offset, 'snapshot_at': first['snapshot_at']})
            self.assertEqual(page.status_code, 200, page.text)
            all_items.extend(page.json()['items'])
        self.assertEqual(len(all_items), 5)
        self.assertEqual(len({e['event_id'] for e in all_items}), 5)
        self.assertEqual({e['kind'] for e in all_items}, {'support_update', 'prediction_updated', 'brief_created', 'brief_edited', 'brief_decision'})
        self.assertNotIn('PRIVATE_OTHER_MODULE', json.dumps(all_items))
        self.assertNotIn('AFTER_SNAPSHOT', json.dumps(all_items))
        self.assertNotIn('Only current text', json.dumps(all_items))
        decision = next(e for e in all_items if e['kind'] == 'brief_decision')
        self.assertEqual(decision['note'], 'Đã xác minh số liệu.')
        self.assertEqual(decision['actor_name'], 'Cố vấn B')
        self.assertEqual(self.client.get(self.url + '/history?limit=51').status_code, 422)

    def test_advisor_access_and_authentication(self):
        settings = BackendSettings(database_url='sqlite://', auth_required=False, dev_user_id=2, dev_user_email='advisor@example.test', dev_user_role='advisor')
        advisor = TestClient(create_app(settings))
        self.assertEqual(advisor.get(self.url + '/support').status_code, 403)
        with self.factory.begin() as s:
            s.add(AdvisorAssignment(code_module='AAA', code_presentation='2014B', student_key=self.key,
                advisor_id=2, assigned_by=1, assigned_at=self.at))
        self.assertEqual(advisor.get(self.other_url + '/history').status_code, 403)
        self.assertEqual(advisor.post(self.url + '/support', json=self.body()).status_code, 200)
        self.assertEqual(advisor.get(self.url + '/history').status_code, 200)
        self.assertEqual(self.client.get(self.url + '/support').json()['updated_by'], 'Cố vấn B')
        public = TestClient(create_app(BackendSettings(jwt_secret='s' * 32)))
        self.assertEqual(public.get(self.url + '/support').status_code, 401)
        self.assertEqual(public.get(self.url + '/history').status_code, 401)
        self.assertEqual(public.post(self.url + '/support', json=self.body()).status_code, 401)
