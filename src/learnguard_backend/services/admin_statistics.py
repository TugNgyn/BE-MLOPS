"""Persistent all-time operational statistics; no in-memory counters or PII."""
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo
from sqlalchemy import and_, case, distinct, func, select, true
from learnguard_backend.db.entities import Brief, LLMCall


def build_admin_statistics(session_factory, days: int = 7, *, now: datetime | None = None):
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 30:
        raise ValueError('days must be between 1 and 30')
    generated_at = now or datetime.now(timezone.utc)
    local_zone = ZoneInfo('Asia/Ho_Chi_Minh')
    end_date = generated_at.astimezone(local_zone).date()
    start_date = end_date - timedelta(days=days - 1)
    dates = [start_date + timedelta(days=index) for index in range(days)]
    daily_columns = []
    for index, day in enumerate(dates):
        start = datetime.combine(day, time.min, tzinfo=local_zone).astimezone(timezone.utc)
        end = start + timedelta(days=1)
        for status in ('ok', 'validation_failed', 'api_error'):
            condition = and_(LLMCall.called_at >= start, LLMCall.called_at < end,
                             LLMCall.called_at <= generated_at, LLMCall.status == status)
            daily_columns.append(func.sum(case((condition, 1), else_=0)).label(f'day_{index}_{status}'))
    calls = select(
        func.count().label('total_calls'),
        func.sum(case((LLMCall.status == 'ok', 1), else_=0)).label('successful_calls'),
        func.sum(case((LLMCall.status == 'validation_failed', 1), else_=0)).label('validation_failed_calls'),
        func.sum(case((LLMCall.status == 'api_error', 1), else_=0)).label('api_error_calls'),
        func.avg(case((LLMCall.status == 'ok', LLMCall.latency_ms), else_=None)).label('average_success_latency_ms'),
        *daily_columns,
    ).select_from(LLMCall).subquery()
    briefs = select(
        func.count().label('total_briefs'),
        func.sum(case((Brief.status == 'accepted', 1), else_=0)).label('accepted'),
        func.sum(case((Brief.status == 'rejected', 1), else_=0)).label('rejected'),
        func.sum(case((Brief.status == 'awaiting_review', 1), else_=0)).label('awaiting_review'),
    ).select_from(Brief).subquery()
    covered = select(func.count(distinct(LLMCall.brief_id))).join(
        Brief, Brief.brief_id == LLMCall.brief_id,
    ).scalar_subquery()
    # One statement gives a single DB snapshot and avoids row multiplication
    # when a brief has several LLM calls or repeated advisor decisions.
    query = select(calls, briefs, covered.label('with_llm_calls')).select_from(calls.join(briefs, true()))
    with session_factory() as session:
        row = session.execute(query).mappings().one()
    llm = {key: int(row[key] or 0) for key in ('total_calls', 'successful_calls', 'validation_failed_calls', 'api_error_calls')}
    llm['success_rate'] = llm['successful_calls'] / llm['total_calls'] if llm['total_calls'] else None
    latency = row['average_success_latency_ms']
    llm['average_success_latency_ms'] = float(latency) if latency is not None else None
    brief = {key: int(row[key] or 0) for key in ('accepted', 'rejected', 'awaiting_review', 'with_llm_calls')}
    brief['total'] = int(row['total_briefs'])
    brief['reviewed'] = brief['accepted'] + brief['rejected']
    brief['acceptance_rate'] = brief['accepted'] / brief['reviewed'] if brief['reviewed'] else None
    brief['llm_call_rate'] = brief['with_llm_calls'] / brief['total'] if brief['total'] else None
    daily = []
    for index, day in enumerate(dates):
        counts = {status: int(row[f'day_{index}_{status}'] or 0) for status in ('ok', 'validation_failed', 'api_error')}
        daily.append({'date': day.isoformat(), 'total_calls': sum(counts.values()),
                      'successful_calls': counts['ok'], 'validation_failed_calls': counts['validation_failed'],
                      'api_error_calls': counts['api_error']})
    return {'scope': 'all_time', 'generated_at': generated_at, 'llm': llm, 'briefs': brief,
            'llm_daily': {'days': days, 'timezone': 'Asia/Ho_Chi_Minh', 'start_date': start_date.isoformat(),
                          'end_date': end_date.isoformat(), 'items': daily}}
