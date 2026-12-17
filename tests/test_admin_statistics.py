"""Operational ratios use recorded calls and current brief statuses, without join inflation."""
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import patch
from fastapi.testclient import TestClient
from sqlalchemy import update
from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import Brief, Decision, LLMCall, User
from learnguard_backend.services.admin_statistics import build_admin_statistics
from learnguard_backend.settings import BackendSettings
from dev_settings import dev_settings
from test_ai_failure_controls import _sqlite_factory


class AdminStatisticsTests(unittest.TestCase):
    def setUp(self):
        self.factory = _sqlite_factory()
        self.addCleanup(self.factory.kw['bind'].dispose)

    def seed(self):
        with self.factory.begin() as s:
            s.add_all([
                User(user_id=1, email='dev@example.test', full_name='Admin', role='admin', password_hash='!', active=True),
                User(user_id=2, email='advisor@example.test', full_name='Advisor', role='advisor', password_hash='!', active=True),
            ])
            for i, status in enumerate(['accepted', 'rejected', 'awaiting_review', 'awaiting_review'], 1):
                s.add(Brief(brief_id=i, student_key=f'{i:016x}', code_module='AAA', code_presentation='2014J', version=1, content={}, citations=[], status=status))
            s.flush()
            for i, (brief, status, latency) in enumerate([(1, 'ok', 1000), (1, 'ok', 3000), (2, 'api_error', 0), (None, 'validation_failed', 1500), (None, 'ok', 2000)], 1):
                s.add(LLMCall(call_id=i, brief_id=brief, model='test/model', latency_ms=latency, status=status))
            for i, action in enumerate(['accept', 'reject', 'edit', 'accept'], 1):
                s.add(Decision(decision_id=i, brief_id=1, user_id=1, action=action))

    def test_empty_denominators_are_unavailable(self):
        result = build_admin_statistics(self.factory)
        self.assertIsNone(result['llm']['success_rate'])
        self.assertIsNone(result['llm']['average_success_latency_ms'])
        self.assertIsNone(result['briefs']['acceptance_rate'])
        self.assertIsNone(result['briefs']['llm_call_rate'])
        self.assertEqual(result['briefs']['total'], 0)
        self.assertEqual(len(result['llm_daily']['items']), 7)
        self.assertTrue(all(point['total_calls'] == 0 for point in result['llm_daily']['items']))

    def test_counts_ignore_repeated_calls_and_decisions_for_ratios(self):
        self.seed()
        result = build_admin_statistics(self.factory)
        self.assertEqual(result['scope'], 'all_time')
        self.assertEqual(result['llm'], {'total_calls': 5, 'successful_calls': 3, 'validation_failed_calls': 1,
                                      'api_error_calls': 1, 'success_rate': .6, 'average_success_latency_ms': 2000.0})
        self.assertEqual(result['briefs'], {'total': 4, 'accepted': 1, 'rejected': 1, 'awaiting_review': 2,
                                         'reviewed': 2, 'with_llm_calls': 2, 'acceptance_rate': .5, 'llm_call_rate': .5})
        # Regeneration resets review status; historical decisions must not keep it accepted.
        with self.factory.begin() as s:
            s.execute(update(Brief).values(status='awaiting_review'))
        refreshed = build_admin_statistics(self.factory)
        self.assertEqual(refreshed['briefs']['awaiting_review'], 4)
        self.assertIsNone(refreshed['briefs']['acceptance_rate'])

    def test_all_failed_calls_have_zero_success_but_no_success_latency(self):
        self.seed()
        with self.factory.begin() as s:
            s.execute(update(LLMCall).values(status='api_error'))
        result = build_admin_statistics(self.factory)
        self.assertEqual(result['llm']['success_rate'], 0)
        self.assertIsNone(result['llm']['average_success_latency_ms'])

    def test_daily_counts_follow_vietnam_midnight_and_fill_zero_days(self):
        now = datetime(2026, 12, 10, 16, 0, tzinfo=timezone.utc)
        dates = [
            (datetime(2026, 12, 3, 16, 59, 59, tzinfo=timezone.utc), 'ok'),
            (datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc), 'ok'),
            (datetime(2026, 12, 9, 16, 59, 59, tzinfo=timezone.utc), 'validation_failed'),
            (datetime(2026, 12, 9, 17, 0, tzinfo=timezone.utc), 'api_error'),
            (now, 'ok'),
            (datetime(2026, 12, 10, 16, 0, 1, tzinfo=timezone.utc), 'ok'),
        ]
        with self.factory.begin() as session:
            for index, (at, status) in enumerate(dates, 1):
                session.add(LLMCall(call_id=index, model='test/model', status=status, latency_ms=1000, called_at=at))
        timeline = build_admin_statistics(self.factory, 7, now=now)['llm_daily']
        self.assertEqual(timeline['timezone'], 'Asia/Ho_Chi_Minh')
        self.assertEqual(timeline['start_date'], '2026-12-04')
        self.assertEqual(timeline['end_date'], '2026-12-10')
        self.assertEqual(sum(p['total_calls'] for p in timeline['items']), 4)
        self.assertEqual(timeline['items'][0]['successful_calls'], 1)
        self.assertEqual(timeline['items'][1]['total_calls'], 0)
        self.assertEqual(timeline['items'][-2]['validation_failed_calls'], 1)
        self.assertEqual(timeline['items'][-1]['total_calls'], 2)
        self.assertEqual(timeline['items'][-1]['api_error_calls'], 1)
        month = build_admin_statistics(self.factory, 30, now=now)['llm_daily']
        self.assertEqual(len(month['items']), 30)
        self.assertEqual(sum(p['total_calls'] for p in month['items']), 5)
        for bad in [0, 31, True]:
            with self.subTest(days=bad), self.assertRaises(ValueError):
                build_admin_statistics(self.factory, bad, now=now)

    def test_admin_only_and_database_configuration(self):
        self.seed()
        with patch('learnguard_backend.api.app.get_session_factory', return_value=self.factory):
            settings = dev_settings(database_url='sqlite://')
            response = TestClient(create_app(settings)).get('/admin/statistics')
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['briefs']['acceptance_rate'], .5)
            self.assertEqual(len(TestClient(create_app(settings)).get('/admin/statistics?days=30').json()['llm_daily']['items']), 30)
            self.assertEqual(TestClient(create_app(settings)).get('/admin/statistics?days=31').status_code, 422)
            advisor = replace(settings, dev_user_id=2, dev_user_email='advisor@example.test', dev_user_role='advisor')
            self.assertEqual(TestClient(create_app(advisor)).get('/admin/statistics').status_code, 403)
        self.assertEqual(TestClient(create_app(BackendSettings(jwt_secret='s' * 32))).get('/admin/statistics').status_code, 401)
        self.assertEqual(TestClient(create_app(dev_settings())).get('/admin/statistics').status_code, 503)
