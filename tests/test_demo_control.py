"""Runtime switches on isolated SQLite; no real LLM or production writes."""
from dataclasses import replace
from time import monotonic
from unittest.mock import patch
import unittest

from fastapi.testclient import TestClient
from test_ai_failure_controls import ApiTestCase, _brief_json, FEATURE, KEYS
from learnguard_backend.api.app import create_app
from learnguard_backend.services.demo_control import DemoChange, DemoControl
from dev_settings import dev_settings


class DemoControlTests(ApiTestCase):
    settings_overrides = {'llm_api_key': 'test-key', 'demo_control_enabled': True, 'cors_origins': 'http://localhost:5173'}

    def setUp(self):
        super().setUp()
        self.client = TestClient(self.client.app, client=('127.0.0.1', 50000))

    def test_runtime_llm_failure_and_recovery_for_all_generation_paths(self):
        self.assertEqual(self.client.get('/demo-control').status_code, 200)
        for mode in ('timeout', 'invalid', 'uncited'):
            with self.subTest(mode=mode):
                switched = self.client.post('/demo-control', json={'llm_mode': mode})
                self.assertEqual(switched.status_code, 200)
                calls_before = self.fake.calls
                self.assertEqual(self.generate()['status'], 'fallback_review')
                session = self.chat_session()
                self.assertEqual(self.say(session).status_code, 200)
                self.assertEqual(self.finalize(session).json()['status'], 'fallback_review')
                self.assertEqual(self.fake.calls, calls_before)
        self.assertEqual(self.client.post('/demo-control/reset').json()['llm_mode'], 'off')
        self.fake.content = _brief_json([FEATURE])
        self.assertEqual(self.generate()['status'], 'generated')
        self.assertGreater(self.fake.calls, 0)

    def test_outage_returns_real_503_but_controls_auth_cors_and_recovery_survive(self):
        original = self.client.get('/predictions').json()['total']
        self.client.post('/demo-control', json={'api_outage': True})
        for path in ('/predictions', '/briefs/1', '/health'):
            response = self.client.get(path, headers={'Origin': 'http://localhost:5173'})
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()['detail']['code'], 'DEMO_API_UNAVAILABLE')
            self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')
        self.assertEqual(self.client.get('/auth/me').status_code, 200)
        self.assertEqual(self.client.get('/demo-control').status_code, 200)
        self.assertEqual(self.client.options('/demo-control', headers={'Origin':'http://localhost:5173', 'Access-Control-Request-Method':'POST'}).status_code, 200)
        self.client.post('/demo-control/reset')
        self.assertEqual(self.client.get('/predictions').json()['total'], original)

    def test_remote_and_proxy_control_requests_are_rejected(self):
        remote = TestClient(self.client.app, client=('192.0.2.10', 50000))
        self.assertEqual(remote.post('/demo-control', json={'api_outage':True}).status_code, 404)
        for header in ('X-Forwarded-For','X-Real-IP','Forwarded','X-Forwarded-Host'):
            self.assertEqual(self.client.post('/demo-control', json={'api_outage':True}, headers={header:'127.0.0.1'}).status_code,404)
        self.assertFalse(self.client.get('/demo-control').json()['api_outage'])

    def test_invalid_mode_or_duration_does_not_modify_state(self):
        for body in ({'llm_mode':'unknown'}, {'duration_seconds':0}, {'duration_seconds':601}):
            self.assertEqual(self.client.post('/demo-control', json=body).status_code,422)
        self.assertEqual(self.client.get('/demo-control').json()['revision'],0)

    def test_status_gates_still_skip_llm_with_runtime_fault(self):
        self.client.post('/demo-control', json={'llm_mode':'timeout'})
        for status in ('manual_review','insufficient_data'):
            brief = self.generate(status)
            self.assertEqual(brief['status'],'fallback_review')
            self.assertNotIn('TimeoutError',str(brief))
        self.assertEqual(self.fake.calls,0)

    def test_advisor_is_not_allowed(self):
        from learnguard_backend.db.entities import User
        with self.factory.begin() as db:
            db.get(User, 1).role = 'advisor'
        settings = replace(dev_settings(database_url='sqlite://'), demo_control_enabled=True, dev_user_role='advisor')
        with patch('learnguard_backend.api.app.get_session_factory', return_value=self.factory):
            client = TestClient(create_app(settings, llm_service=self.fake),client=('127.0.0.1',50000))
        self.assertEqual(client.post('/demo-control',json={'api_outage':True}).status_code,403)


class DemoControlSafetyTests(unittest.TestCase):
    def test_disabled_by_default_and_production_refuses_startup(self):
        client = TestClient(create_app(dev_settings()),client=('127.0.0.1',50000))
        self.assertEqual(client.get('/demo-control').status_code,404)
        with self.assertRaises(ValueError):
            create_app(replace(dev_settings(),auth_required=True,jwt_secret='s'*40,app_env='production',demo_control_enabled=True))

    def test_expiry_resets_both_faults_and_does_not_rearm_on_poll(self):
        control = DemoControl()
        control.change(DemoChange(llm_mode='timeout',api_outage=True,duration_seconds=60))
        deadline = control.deadline
        control.snapshot()
        self.assertEqual(control.deadline,deadline)
        with patch('learnguard_backend.services.demo_control.monotonic',return_value=deadline+1):
            self.assertEqual(control.snapshot()['llm_mode'],'off')
            self.assertFalse(control.snapshot()['api_outage'])

    def test_updates_preserve_other_fault_until_reset(self):
        control = DemoControl()
        control.change(DemoChange(llm_mode='timeout'))
        self.assertEqual(control.change(DemoChange(api_outage=True))['llm_mode'],'timeout')
        self.assertFalse(control.reset()['api_outage'])
