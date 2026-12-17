"""Advisor ML refresh: durable preview, optimistic concurrency and atomic history.

v1.1 serving exception to the read-only prediction contract: only a confirmed
server-produced ML result may update the current row. No client scores/features.
"""
import json
import math
import subprocess
import uuid
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func, select

from learnguard_backend.api.stream import _online, queue_command
from learnguard_backend.db.entities import (
    AuditLog,
    Brief,
    ChatSession,
    MLPrediction,
    PredictionRescore,
    StreamStatus,
)
from learnguard_backend.db.repository import SQLMLPredictionRepository
from learnguard_backend.services.auto_assignment import assign_unassigned
from learnguard_backend.services.live_activity import LIVE_PRESENTATION


def _json(value):
    return json.dumps(value, default=lambda x: x.isoformat(), sort_keys=True, allow_nan=False)


def _record(row):
    return asdict(SQLMLPredictionRepository._to_record(row))


def _fingerprint(data):
    normalized = dict(data)
    date = normalized.get('scored_at')
    if date:
        date = datetime.fromisoformat(date) if isinstance(date, str) else date
        normalized['scored_at'] = _utc(date).isoformat()
    return sha256(_json(normalized).encode()).hexdigest()


def _utc(date):
    return date.replace(tzinfo=timezone.utc) if date.tzinfo is None else date.astimezone(timezone.utc)


class RescoringService:
    def __init__(self, factory, settings):
        self.factory, self.settings = factory, settings

    def stamp(self):
        config = self.settings
        if not all((config.ml_repo_dir, config.ml_rescore_snapshot,
                    config.ml_rescore_model_dir, config.ml_rescore_preprocessing_dir)):
            raise HTTPException(503, 'rescore_not_configured')
        try:
            root = Path(config.ml_repo_dir)
            digest = sha256()
            paths = [root / config.ml_rescore_snapshot,
                     root / (config.ml_rescore_training_snapshot or config.ml_rescore_snapshot)]
            for directory in (root / config.ml_rescore_model_dir, root / config.ml_rescore_preprocessing_dir):
                paths.extend(sorted(p for p in directory.iterdir() if p.is_file()))
            for path in paths:
                digest.update(str(path).encode())
                with path.open('rb') as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b''):
                        digest.update(chunk)
            return digest.hexdigest()
        except OSError:
            raise HTTPException(503, 'rescore_artifacts_unavailable') from None

    def infer(self, before):
        config = self.settings
        root = Path(config.ml_repo_dir).resolve()
        request = {k: before[k] for k in ('code_module', 'code_presentation', 'student_key', 'split', 'threshold', 'cutoff_day')}
        try:
            result = subprocess.run([
                str(root / config.ml_rescore_python), '-m', 'learnguard.ml.rescore',
                '--snapshot', str(root / config.ml_rescore_snapshot),
                '--model-dir', str(root / config.ml_rescore_model_dir),
                '--preprocessing-dir', str(root / config.ml_rescore_preprocessing_dir),
                '--training-snapshot', str(root / (config.ml_rescore_training_snapshot or config.ml_rescore_snapshot)),
            ], input=_json(request), text=True, capture_output=True, cwd=root,
                timeout=60, check=True)
            output = json.loads(result.stdout)
            if any(output.get(k) != before[k] for k in ('code_module', 'code_presentation', 'student_key', 'split', 'cutoff_day', 'threshold')):
                raise ValueError('context_mismatch')
            score = output['risk_score']
            if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('invalid_probability')
            expected_fields = set(before) - {'run_id', 'scored_at'}
            if set(output) != expected_fields:
                raise ValueError('invalid_worker_fields')
            if output['status'] not in ('scored', 'manual_review', 'insufficient_data'):
                raise ValueError('invalid_worker_status')
            if not math.isclose(output['uncertainty'], 1 - abs(2 * score - 1), abs_tol=1e-9):
                raise ValueError('invalid_worker_uncertainty')
            status = output['status']
            expected_status = 'insufficient_data' if status == 'insufficient_data' else ('manual_review' if output['uncertainty'] >= .8 else 'scored')
            reason = {'scored': None, 'manual_review': 'high_uncertainty', 'insufficient_data': 'insufficient_data'}[status]
            if status != expected_status or output['review_reason'] != reason:
                raise ValueError('invalid_review_state')
            expected_label = None if status == 'insufficient_data' else int(score >= before['threshold'])
            if output['predicted_label'] != expected_label:
                raise ValueError('invalid_worker_label')
            if any(not isinstance(output[k], str) or not 1 <= len(output[k]) <= 128 for k in ('model_version', 'snapshot_version')):
                raise ValueError('invalid_worker_version')
            features = json.loads(output['features_json'])
            allowed_features = {'n_clicks_before_cutoff', 'click_trend_w3_w4', 'n_submitted_before_cutoff', 'avg_score_submitted', 'num_of_prev_attempts', 'studied_credits'}
            if not isinstance(features, dict) or not set(features).issubset(allowed_features):
                raise ValueError('invalid_worker_features')
            if any(v is not None and (not isinstance(v, (int, float)) or not math.isfinite(v)) for v in features.values()):
                raise ValueError('invalid_worker_feature_values')
            signals = json.loads(output['top_signals_json'])
            if not isinstance(signals, list) or len(signals) > 5:
                raise ValueError('invalid_worker_signals')
            for signal in signals:
                if not isinstance(signal, dict) or not isinstance(signal.get('feature_name'), str) or signal.get('direction') not in ('increases_risk', 'decreases_risk', 'neutral') or not math.isfinite(signal['contribution']):
                    raise ValueError('invalid_worker_signal')
            return output
        except subprocess.TimeoutExpired:
            raise HTTPException(504, 'rescore_timeout') from None
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError):
            raise HTTPException(503, 'rescore_inference_failed') from None

    @staticmethod
    def query(key):
        return select(MLPrediction).where(
            MLPrediction.code_module == key[0], MLPrediction.code_presentation == key[1],
            MLPrediction.student_key == key[2])

    def queue_stream_rescore(self, actor):
        """Weekly-stream scores cannot be recomputed one by one: ask the stream service instead."""
        with self.factory() as session:
            online = _online(session.get(StreamStatus, 1))
        if not online:
            raise HTTPException(503, {
                'code': 'stream_service_offline',
                'message': 'Dịch vụ luồng dữ liệu đang tắt nên chưa chấm lại được. Điểm hiện tại được giữ nguyên.',
            })
        command = queue_command(self.factory, 'rescore', actor)
        return {
            'status': 'queued',
            'command_id': command['id'],
            'message': 'Đã gửi yêu cầu chấm lại. Dịch vụ luồng dữ liệu sẽ chấm lại cả khoá 2014B đến ngày đã '
                       'phát gần nhất và tự lưu kết quả. Vui lòng tải lại hồ sơ sau vài phút.',
        }

    def preview(self, key, actor):
        now = datetime.now(timezone.utc)
        with self.factory() as session:
            count = session.scalar(select(func.count()).select_from(PredictionRescore).where(
                PredictionRescore.actor_id == actor.user_id,
                PredictionRescore.created_at > now - timedelta(minutes=1)))
            if count >= 5:
                raise HTTPException(429, 'rescore_rate_limit')
            row = session.scalar(self.query(key))
            if row is None:
                raise HTTPException(404, 'prediction_not_found')
            before = _record(row)
        if key[1] == LIVE_PRESENTATION and before['cutoff_day'] > 27:
            return self.queue_stream_rescore(actor)
        if before['cutoff_day'] != 27 or before['threshold'] is None:
            raise HTTPException(409, {
                'code': 'rescore_requires_day_27_and_threshold',
                'message': 'Chỉ chấm lại thủ công được hồ sơ chốt số liệu ở ngày 27 và có ngưỡng. '
                           'Hồ sơ này được cập nhật theo luồng dữ liệu hằng tuần.',
            })
        stamp = self.stamp()
        output = self.infer(before)
        if self.stamp() != stamp:
            raise HTTPException(409, 'rescore_artifacts_changed')
        request_id = str(uuid.uuid4())
        after = {**before, **output, 'run_id': f'rescore-{request_id}', 'scored_at': now.isoformat()}
        with self.factory.begin() as session:
            job = PredictionRescore(request_id=request_id, code_module=key[0], code_presentation=key[1],
                student_key=key[2], actor_id=actor.user_id, state='preview', before_json=_json(before),
                after_json=_json(after), artifact_stamp=stamp, created_at=now)
            session.add(job)
            session.add(AuditLog(user_id=actor.user_id, action='prediction_rescore_preview', entity='prediction',
                entity_id=key[2], payload={'request_id': request_id, 'model_version': after['model_version']}))
            session.flush()
            return self.out(job)

    def confirm(self, key, request_id, actor):
        with self.factory.begin() as session:
            # Always lock prediction before request: serializes confirmations for a profile.
            row = session.scalar(self.query(key).with_for_update())
            if row is None:
                raise HTTPException(404, 'prediction_not_found')
            job = session.scalar(select(PredictionRescore).where(PredictionRescore.request_id == request_id).with_for_update())
            if job is None or (job.code_module, job.code_presentation, job.student_key) != key:
                raise HTTPException(404, 'rescore_not_found')
            if job.actor_id != actor.user_id:
                raise HTTPException(403, 'rescore_owner_required')
            if job.state == 'confirmed':
                return self.out(job)  # idempotent: same confirmation never overwrites newer results
            if _utc(job.created_at) < datetime.now(timezone.utc) - timedelta(minutes=15):
                raise HTTPException(409, 'rescore_preview_expired')
            if self.stamp() != job.artifact_stamp:
                raise HTTPException(409, 'rescore_artifacts_changed')
            if _fingerprint(_record(row)) != _fingerprint(json.loads(job.before_json)):
                raise HTTPException(409, 'prediction_changed_refresh_preview')
            after = json.loads(job.after_json)
            now = datetime.now(timezone.utc)
            after['scored_at'] = now.isoformat()
            for name, value in after.items():
                setattr(row, name, now if name == 'scored_at' else value)
            job.after_json, job.confirmed_at, job.state = _json(after), now, 'confirmed'
            for brief in session.scalars(select(Brief).where(
                Brief.code_module == key[0], Brief.code_presentation == key[1], Brief.student_key == key[2])):
                brief.content = {**(brief.content or {}), 'prediction_stale': True}
            # New chats start with fresh context; existing transcript remains readable.
            for chat in session.scalars(select(ChatSession).where(
                ChatSession.code_module == key[0], ChatSession.code_presentation == key[1],
                ChatSession.student_key == key[2], ChatSession.status == 'active')):
                chat.status = 'archived'
            session.add(AuditLog(user_id=actor.user_id, action='prediction_rescore_confirm', entity='prediction',
                entity_id=key[2], payload={'request_id': request_id, 'run_id': after['run_id']}))
            session.flush()
            if self.settings.auto_assignment_enabled:
                assign_unassigned(session, self.settings.current_presentation)
            return self.out(job)

    def history(self, key):
        with self.factory() as session:
            rows = session.scalars(select(PredictionRescore).where(
                PredictionRescore.code_module == key[0], PredictionRescore.code_presentation == key[1],
                PredictionRescore.student_key == key[2], PredictionRescore.state == 'confirmed'
            ).order_by(PredictionRescore.confirmed_at.desc()).limit(20))
            return [self.out(row) for row in rows]

    @staticmethod
    def out(job):
        return {'request_id': job.request_id, 'state': job.state, 'actor_id': job.actor_id,
                'created_at': _utc(job.created_at).isoformat(),
                'confirmed_at': _utc(job.confirmed_at).isoformat() if job.confirmed_at else None,
                'before': json.loads(job.before_json), 'after': json.loads(job.after_json)}
