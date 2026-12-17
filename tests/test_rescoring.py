"""ML refresh consistency against SQLite; never calls a provider or real DB."""
import copy
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from dev_settings import dev_settings
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from test_ai_failure_controls import _sqlite_factory

from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import (
    AuditLog,
    Brief,
    MLPrediction,
    PredictionRescore,
    StreamCommand,
    StreamStatus,
    User,
)
from learnguard_backend.services.rescoring import RescoringService

KEY = ('BBB', '2014B', '364e091fc99f48e3')


class RescoringTests(unittest.TestCase):
    def setUp(self):
        self.factory = _sqlite_factory()
        with self.factory.begin() as s:
            s.add(User(user_id=1, email='dev@example.test', full_name='A', role='admin', password_hash='!', active=True))
            s.flush()
            s.add(MLPrediction(code_module=KEY[0], code_presentation=KEY[1], student_key=KEY[2],
                split='validation', risk_score=.7, predicted_label=1, threshold=.5, uncertainty=.6,
                status='scored', review_reason=None, model_version='old-model', snapshot_version='old-snapshot',
                cutoff_day=27, top_signals_json='[]', features_json='{}', run_id='original',
                scored_at=datetime(2026, 1, 1, tzinfo=timezone.utc)))
            s.add(Brief(brief_id=1, code_module=KEY[0], code_presentation=KEY[1], student_key=KEY[2],
                version=1, content={'summary': 'old'}, citations=[], status='awaiting_review', created_by=1))
        self.actor = SimpleNamespace(user_id=1)
        self.service = RescoringService(self.factory, dev_settings())
        self.stamp = patch.object(self.service, 'stamp', return_value='stamp')
        self.stamp.start(); self.addCleanup(self.stamp.stop)
        self.infer = patch.object(self.service, 'infer', side_effect=lambda before: {
            **copy.deepcopy(before), 'risk_score': .8, 'uncertainty': .4, 'model_version': 'published-model',
        })
        self.infer.start(); self.addCleanup(self.infer.stop)

    def test_preview_is_read_only_confirm_is_atomic_and_idempotent(self):
        job = self.service.preview(KEY, self.actor)
        with self.factory() as s:
            self.assertEqual(s.get(MLPrediction, KEY).risk_score, .7)
            self.assertFalse((s.get(Brief, 1).content or {}).get('prediction_stale'))
        saved = self.service.confirm(KEY, job['request_id'], self.actor)
        self.assertEqual(saved['state'], 'confirmed')
        self.assertEqual(saved['before']['risk_score'], .7)
        self.assertEqual(saved['after']['risk_score'], .8)
        self.assertEqual(self.service.confirm(KEY, job['request_id'], self.actor), saved)
        with self.factory() as s:
            self.assertEqual(s.get(MLPrediction, KEY).run_id, saved['after']['run_id'])
            self.assertTrue(s.get(Brief, 1).content['prediction_stale'])
            self.assertEqual(s.scalar(select(func.count()).select_from(AuditLog).where(AuditLog.action == 'prediction_rescore_confirm')), 1)
        self.assertEqual(len(self.service.history(KEY)), 1)

    def test_weekly_stream_profile_queues_a_stream_rescore(self):
        with self.factory.begin() as s:
            s.get(MLPrediction, KEY).cutoff_day = 34
        actor = SimpleNamespace(user_id=1, email='dev@example.test')
        self.assert_status(503, lambda: self.service.preview(KEY, actor))
        with self.factory.begin() as s:
            s.add(StreamStatus(id=1, current_day=34, heartbeat_at=datetime.now(timezone.utc)))
        queued = self.service.preview(KEY, actor)
        self.assertEqual(queued['status'], 'queued')
        with self.factory() as s:
            command = s.get(StreamCommand, queued['command_id'])
            self.assertEqual((command.action, command.status), ('rescore', 'pending'))
            self.assertEqual(s.scalar(select(func.count()).select_from(PredictionRescore)), 0)
        self.assert_status(409, lambda: self.service.preview(KEY, actor))

    def assert_status(self, status, fn):
        with self.assertRaises(HTTPException) as error: fn()
        self.assertEqual(error.exception.status_code, status)

    def test_concurrent_preview_cannot_overwrite_newer_result(self):
        a = self.service.preview(KEY, self.actor); b = self.service.preview(KEY, self.actor)
        self.service.confirm(KEY, a['request_id'], self.actor)
        self.assert_status(409, lambda: self.service.confirm(KEY, b['request_id'], self.actor))
        self.assertEqual(len(self.service.history(KEY)), 1)

    def test_preview_owner_and_profile_are_enforced(self):
        job = self.service.preview(KEY, self.actor)
        self.assert_status(403, lambda: self.service.confirm(KEY, job['request_id'], SimpleNamespace(user_id=2)))
        self.assert_status(404, lambda: self.service.confirm(KEY, 'missing', self.actor))

    def test_expired_preview_cannot_write(self):
        job = self.service.preview(KEY, self.actor)
        with self.factory.begin() as s:
            s.get(PredictionRescore, job['request_id']).created_at = datetime.now(timezone.utc) - timedelta(minutes=16)
        self.assert_status(409, lambda: self.service.confirm(KEY, job['request_id'], self.actor))

    def test_changed_artifacts_cannot_write(self):
        job = self.service.preview(KEY, self.actor)
        self.service.stamp.return_value = 'another-model'
        self.assert_status(409, lambda: self.service.confirm(KEY, job['request_id'], self.actor))

    def test_database_change_without_run_id_change_is_detected(self):
        job = self.service.preview(KEY, self.actor)
        with self.factory.begin() as s: s.get(MLPrediction, KEY).features_json = '{"new": 1}'
        self.assert_status(409, lambda: self.service.confirm(KEY, job['request_id'], self.actor))

    def test_cutoff_and_rate_limit(self):
        with self.factory.begin() as s: s.get(MLPrediction, KEY).cutoff_day = 20
        with self.assertRaises(HTTPException) as error:
            self.service.preview(KEY, self.actor)
        self.assertEqual(error.exception.status_code, 409)
        self.assertEqual(error.exception.detail['code'], 'rescore_requires_day_27_and_threshold')
        self.assertIn('ngày 27', error.exception.detail['message'])
        with self.factory.begin() as s: s.get(MLPrediction, KEY).cutoff_day = 27
        for _ in range(5): self.service.preview(KEY, self.actor)
        self.assert_status(429, lambda: self.service.preview(KEY, self.actor))

    def test_missing_config_is_explicit(self):
        self.assert_status(503, lambda: RescoringService(self.factory, dev_settings()).stamp())

    def test_failed_confirmation_rolls_back_prediction_history_and_audit(self):
        job = self.service.preview(KEY, self.actor)
        with patch.object(self.service, 'out', side_effect=RuntimeError('response failed')), self.assertRaises(RuntimeError):
            self.service.confirm(KEY, job['request_id'], self.actor)
        with self.factory() as session:
            self.assertEqual(session.get(MLPrediction, KEY).risk_score, .7)
            self.assertEqual(session.get(PredictionRescore, job['request_id']).state, 'preview')
            self.assertFalse(session.get(Brief, 1).content.get('prediction_stale'))

    def test_worker_rejects_bad_results_and_timeout(self):
        import subprocess
        before = self.service.preview(KEY, self.actor)['before']
        service = RescoringService(self.factory, dev_settings(ml_repo_dir='.'))
        with patch('learnguard_backend.services.rescoring.subprocess.run', side_effect=subprocess.TimeoutExpired('ML', 60)):
            self.assert_status(504, lambda: service.infer(before))
        base = {k: v for k, v in before.items() if k not in ('run_id', 'scored_at')}
        for change in ({'student_key': 'other'}, {'risk_score': 2}, {'predicted_label': 0},
                       {'features_json': '{"gender": 1}'}, {'status': 'unknown'}):
            with self.subTest(change=change), patch('learnguard_backend.services.rescoring.subprocess.run',
                return_value=SimpleNamespace(stdout=json.dumps({**base, **change}))):
                self.assert_status(503, lambda: service.infer(before))

    def test_real_ml_worker_through_api(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        model = root / 'evaluation-2026-11-30/model-runs/audit-xgb'
        if not (model / 'model.manifest.json').is_file(): self.skipTest('local artifacts absent')
        config = dev_settings(database_url='sqlite://', ml_repo_dir=str(root / 'ml-data'),
            ml_rescore_snapshot='artifacts/feature_snapshot_m2/snapshot.parquet',
            ml_rescore_model_dir=str(model), ml_rescore_preprocessing_dir='artifacts/preprocessing-runs/local-pre-v1')
        with patch('learnguard_backend.api.app.get_session_factory', return_value=self.factory):
            client = TestClient(create_app(config))
            path = '/predictions/' + '/'.join(KEY)
            preview = client.post(path + '/rescore')
            self.assertEqual(preview.status_code, 200, preview.text)
            data = preview.json()
            self.assertAlmostEqual(data['after']['risk_score'], .9708149433135986)
            self.assertTrue(data['after']['model_version'].startswith('xgb-'))
            self.assertEqual(client.get(path).json()['risk_score'], .7)
            saved = client.post(path + '/rescore/' + data['request_id'] + '/confirm')
            self.assertEqual(saved.status_code, 200, saved.text)
            self.assertEqual(client.get(path).json()['run_id'], data['after']['run_id'])

    def test_api_routes_and_stale_brief_survive_reload(self):
        with patch('learnguard_backend.api.app.get_session_factory', return_value=self.factory), \
             patch.object(RescoringService, 'stamp', return_value='stamp'), \
             patch.object(RescoringService, 'infer', side_effect=lambda before: {**before, 'risk_score': .8}):
            client = TestClient(create_app(dev_settings(database_url="sqlite://")))
            path = '/predictions/' + '/'.join(KEY)
            response = client.post(path + '/rescore')
            self.assertEqual(response.status_code, 200, response.text)
            request_id = response.json()['request_id']
            self.assertEqual(client.post(path + '/rescore/' + request_id + '/confirm').status_code, 200)
            self.assertEqual(len(client.get(path + '/rescores').json()), 1)
            self.assertTrue(client.get(path + '/brief').json()['prediction_stale'])
            self.assertEqual(client.post('/briefs/1/decision', json={'decision': 'accepted'}).status_code, 409)
            self.assertEqual(client.get(path).json()['risk_score'], .8)


if __name__ == '__main__': unittest.main()
