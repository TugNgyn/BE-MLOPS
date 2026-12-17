"""Shared advisor support ledger and scoped profile timeline. Never calls an LLM."""
from datetime import datetime, timezone
from hashlib import sha256
import json

from fastapi import HTTPException
from sqlalchemy import String, cast, select, update
from sqlalchemy.exc import IntegrityError
from learnguard_backend.db.entities import (
    AuditLog, Brief, Decision, MLPrediction, PredictionRescore, SupportCase, SupportEntry, User,
)

STATUS_LABELS = {'not_contacted': 'Chưa liên hệ', 'contacted': 'Đã trao đổi',
                 'following_up': 'Đang theo dõi', 'closed': 'Kết thúc hỗ trợ'}
ACTION_LABELS = {'contact_student': 'Liên hệ sinh viên', 'one_to_one': 'Trao đổi riêng',
                 'study_plan': 'Cùng lập kế hoạch học tập', 'learning_resources': 'Hướng dẫn học liệu',
                 'refer_support': 'Kết nối dịch vụ hỗ trợ', 'monitor_progress': 'Theo dõi tiến triển',
                 'other': 'Hành động khác'}


def utc(value):
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def profile_filter(entity, key):
    return (entity.code_module == key[0], entity.code_presentation == key[1], entity.student_key == key[2])


def require_profile(session, key):
    prediction = session.get(MLPrediction, key)
    if prediction is None:
        raise HTTPException(404, 'prediction_not_found')
    return prediction


def state_out(session, key):
    row = session.get(SupportCase, key)
    if row is None:
        return {'status': 'not_contacted', 'actions': [], 'version': 0, 'updated_at': None, 'updated_by': None}
    actor = session.get(User, row.updated_by)
    return {'status': row.status, 'actions': row.actions, 'version': row.version,
            'updated_at': utc(row.updated_at), 'updated_by': actor.full_name if actor else 'Cố vấn'}


class SupportTrackingService:
    def __init__(self, session_factory):
        self.factory = session_factory

    def get(self, key):
        with self.factory() as session:
            require_profile(session, key)
            return state_out(session, key)

    def save(self, key, *, actor_id, status, actions, note, expected_version, request_id):
        actions = sorted(set(actions))
        note = note.strip()
        fingerprint = sha256(json.dumps({'key': key, 'actor': actor_id, 'status': status,
            'actions': actions, 'note': note, 'expected_version': expected_version},
            ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        try:
            with self.factory.begin() as session:
                require_profile(session, key)
                existing = session.get(SupportEntry, request_id)
                if existing:
                    if existing.payload_sha256 != fingerprint:
                        raise HTTPException(409, 'support_request_reused')
                    return {**state_out(session, key), 'saved_entry_id': request_id, 'replayed': True}
                current = session.get(SupportCase, key)
                version = current.version if current else 0
                previous = current.status if current else 'not_contacted'
                if version != expected_version:
                    raise HTTPException(409, 'support_version_conflict')
                if not note and status == previous and actions == sorted(current.actions if current else []):
                    raise HTTPException(400, 'support_no_changes')
                now = datetime.now(timezone.utc)
                values = dict(status=status, actions=actions, version=version + 1, updated_at=now, updated_by=actor_id)
                if current is None:
                    session.add(SupportCase(code_module=key[0], code_presentation=key[1], student_key=key[2], **values))
                    session.flush()
                else:
                    result = session.execute(update(SupportCase).where(*profile_filter(SupportCase, key),
                        SupportCase.version == version).values(**values).execution_options(synchronize_session=False))
                    if result.rowcount != 1:
                        raise HTTPException(409, 'support_version_conflict')
                session.add(SupportEntry(entry_id=request_id, code_module=key[0], code_presentation=key[1],
                    student_key=key[2], version=version + 1, previous_status=previous, status=status,
                    actions=actions, note=note, actor_id=actor_id, created_at=now, payload_sha256=fingerprint))
                session.add(AuditLog(user_id=actor_id, action='support_record', entity='support_case', entity_id=key[2],
                    payload={'code_module': key[0], 'code_presentation': key[1], 'student_key': key[2],
                             'entry_id': request_id, 'version': version + 1, 'status': status,
                             'previous_status': previous, 'has_note': bool(note), 'actions_count': len(actions)}, at=now))
                session.flush()
                session.expire_all()
                return {**state_out(session, key), 'saved_entry_id': request_id, 'replayed': False}
        except IntegrityError:
            # Concurrent creation or a retry with the same id must never append twice.
            with self.factory() as session:
                existing = session.get(SupportEntry, request_id)
                if existing and existing.payload_sha256 == fingerprint:
                    return {**state_out(session, key), 'saved_entry_id': request_id, 'replayed': True}
            raise HTTPException(409, 'support_version_conflict') from None

    def history(self, key, *, limit=20, offset=0, snapshot_at=None):
        snapshot = snapshot_at or datetime.now(timezone.utc)
        if snapshot.tzinfo is None:
            raise HTTPException(422, 'history_snapshot_timezone_required')
        snapshot = utc(snapshot)
        size = offset + limit + 1
        events = []
        def add(event_id, kind, at, title, actor=None, note=None, **extra):
            if at is not None and utc(at) <= snapshot:
                events.append({'event_id': event_id, 'kind': kind, 'occurred_at': utc(at),
                    'title': title, 'actor_name': actor or 'Hệ thống', 'note': note or None,
                    'status': None, 'previous_status': None, 'actions': [], 'brief_id': None,
                    'brief_version': None, **extra})
        with self.factory() as session:
            prediction = require_profile(session, key)
            notes = session.execute(select(SupportEntry, User.full_name).outerjoin(User, User.user_id == SupportEntry.actor_id)
                .where(*profile_filter(SupportEntry, key), SupportEntry.created_at <= snapshot)
                .order_by(SupportEntry.created_at.desc(), SupportEntry.entry_id.desc()).limit(size)).all()
            for row, name in notes:
                add(f'support:{row.entry_id}', 'support_update', row.created_at, 'Ghi nhận hỗ trợ', name, row.note,
                    status=row.status, previous_status=row.previous_status, actions=row.actions)
            refreshes = session.execute(select(PredictionRescore, User.full_name).outerjoin(User, User.user_id == PredictionRescore.actor_id)
                .where(*profile_filter(PredictionRescore, key), PredictionRescore.state == 'confirmed', PredictionRescore.confirmed_at <= snapshot)
                .order_by(PredictionRescore.confirmed_at.desc(), PredictionRescore.request_id.desc()).limit(size)).all()
            refreshed_runs = set()
            for row, name in refreshes:
                try:
                    refreshed_runs.add(json.loads(row.after_json).get('run_id'))
                except (ValueError, TypeError):
                    pass
                add(f'refresh:{row.request_id}', 'prediction_updated', row.confirmed_at, 'Cập nhật dữ liệu học tập', name,
                    'Đã xác nhận lưu kết quả đánh giá mới cho hồ sơ.')
            if prediction.run_id not in refreshed_runs:
                add(f'data:{prediction.run_id}', 'prediction_updated', prediction.scored_at, 'Dữ liệu học tập được ghi nhận',
                    note=f'Số liệu theo dõi đến ngày {prediction.cutoff_day} của học phần.')
            audits = session.execute(select(AuditLog, Brief.brief_id, User.full_name).join(Brief,
                (AuditLog.entity_id == cast(Brief.brief_id, String)) & AuditLog.entity.in_(['brief', 'briefs']))
                .outerjoin(User, User.user_id == AuditLog.user_id)
                .where(*profile_filter(Brief, key), AuditLog.action.in_(['brief_generate', 'chat_finalize_brief', 'brief_edit']), AuditLog.at <= snapshot)
                .order_by(AuditLog.at.desc(), AuditLog.log_id.desc()).limit(size)).all()
            titles = {'brief_generate': 'Tạo bản tóm tắt', 'chat_finalize_brief': 'Tổng hợp hội thoại thành bản tóm tắt', 'brief_edit': 'Chỉnh sửa bản tóm tắt'}
            for row, brief_id, name in audits:
                version = (row.payload or {}).get('version')
                add(f'brief_audit:{row.log_id:020d}', 'brief_edited' if row.action == 'brief_edit' else 'brief_created', row.at,
                    titles[row.action], name, brief_id=brief_id, brief_version=version if isinstance(version, int) else None)
            # Legacy seeded briefs may predate generation audit logs. Show the
            # known record, never fabricate its older contents or versions.
            audited = select(AuditLog.entity_id).where(AuditLog.entity.in_(['brief', 'briefs']),
                AuditLog.action.in_(['brief_generate', 'chat_finalize_brief']), AuditLog.entity_id.is_not(None), AuditLog.at <= snapshot)
            legacy = session.execute(select(Brief, User.full_name).outerjoin(User, User.user_id == Brief.created_by)
                .where(*profile_filter(Brief, key), Brief.created_at <= snapshot, ~cast(Brief.brief_id, String).in_(audited))
                .order_by(Brief.created_at.desc(), Brief.brief_id.desc()).limit(size)).all()
            for row, name in legacy:
                add(f'brief:{row.brief_id:020d}', 'brief_created', row.created_at, 'Bản tóm tắt hiện có', name,
                    brief_id=row.brief_id, brief_version=row.version)
            decisions = session.execute(select(Decision, User.full_name).join(Brief, Brief.brief_id == Decision.brief_id)
                .outerjoin(User, User.user_id == Decision.user_id).where(*profile_filter(Brief, key), Decision.decided_at <= snapshot)
                .order_by(Decision.decided_at.desc(), Decision.decision_id.desc()).limit(size)).all()
            labels = {'accept': 'Chấp nhận bản tóm tắt', 'reject': 'Từ chối bản tóm tắt', 'edit': 'Ghi nhận chỉnh sửa bản tóm tắt'}
            for row, name in decisions:
                add(f'decision:{row.decision_id:020d}', 'brief_decision', row.decided_at, labels.get(row.action, 'Xem xét bản tóm tắt'),
                    name, row.feedback, brief_id=row.brief_id)
        events.sort(key=lambda event: (event['occurred_at'], event['event_id']), reverse=True)
        return {'items': events[offset:offset + limit], 'limit': limit, 'offset': offset,
                'has_more': len(events) > offset + limit, 'snapshot_at': snapshot}
