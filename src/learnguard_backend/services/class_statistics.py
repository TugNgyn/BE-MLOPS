"""Point-in-time means for the entire active OULAD class, not the prediction sample."""
import csv
from copy import deepcopy
import math
import mmap
import threading
from functools import lru_cache
from itertools import chain
from pathlib import Path
from typing import Any

from learnguard_backend.services.live_activity import LiveDays, live_days, live_rows
from learnguard_backend.services.student_activity import (
    STUDENT_ACTIVITY_CUTOFF_DAY, _iter_csv, _parse_int, _presentation_block,
)

FILES = ('studentRegistration.csv', 'studentVle.csv', 'assessments.csv', 'studentAssessment.csv')
_LOCK_GUARD = threading.Lock()
_KEY_LOCKS: dict[tuple[Any, ...], threading.Lock] = {}


def _lock_for(key: tuple[Any, ...]) -> threading.Lock:
    with _LOCK_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


class ClassNotFound(ValueError):
    pass


class CutoffOutOfRange(ValueError):
    pass


def _vle_rows(path: Path, module: str, presentation: str):
    """Scan the presentation block once for all students; handle unquoted CSV too."""
    with path.open('rb') as handle:
        if not path.stat().st_size:
            return
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            block = _presentation_block(view, module, presentation)
            if block is None:
                view.seek(0)
                lines = iter(view.readline, b'')
            else:
                view.seek(block[0])
                def block_lines():
                    while view.tell() < block[1]:
                        yield view.readline()
                lines = block_lines()
            for row in csv.reader(line.decode('utf-8') for line in lines):
                if len(row) >= 6 and row[0] == module and row[1] == presentation:
                    yield row


def build_class_statistics(data_dir: Path, module: str, presentation: str, cutoff: int = 27):
    # Days after the cutoff exist only as far as the data stream has replayed them.
    live = live_days(data_dir, presentation)[:max(cutoff - STUDENT_ACTIVITY_CUTOFF_DAY, 0)]
    if not 0 <= cutoff <= STUDENT_ACTIVITY_CUTOFF_DAY + len(live):
        raise CutoffOutOfRange('cutoff_day_out_of_range')
    # Source replacement invalidates the cached aggregates without restarting the API.
    signature = tuple((name, (data_dir / name).stat().st_mtime_ns, (data_dir / name).stat().st_size) for name in FILES)
    folder = str(data_dir.resolve())
    with _lock_for((folder, module, presentation, cutoff, signature, live)):
        return deepcopy(_cached_statistics(folder, module, presentation, cutoff, signature, live))


@lru_cache(maxsize=32)
def _cached_statistics(folder: str, module: str, presentation: str, cutoff: int, signature: tuple,
                       live: LiveDays):
    root = Path(folder)
    students = {}
    with _iter_csv(root / 'studentRegistration.csv') as rows:
        for row in rows:
            if row.get('code_module') != module or row.get('code_presentation') != presentation:
                continue
            student = _parse_int(row.get('id_student'))
            registered = _parse_int(row.get('date_registration'))
            withdrawn = _parse_int(row.get('date_unregistration'))
            if student is None or (registered is not None and registered > cutoff) or (withdrawn is not None and withdrawn <= cutoff):
                continue
            students[student] = {'total': 0, 'days': set(), 'early': 0, 'late': 0, 'last': None, 'submitted': 0, 'scores': []}
    if not students:
        raise ClassNotFound('class_not_found')
    daily_totals = {day: 0 for day in range(-14, cutoff + 1)}
    recorded_to = min(cutoff, STUDENT_ACTIVITY_CUTOFF_DAY) if live else cutoff
    recorded = (
        (_parse_int(row[2]), _parse_int(row[4]), _parse_int(row[5]))
        for row in _vle_rows(root / 'studentVle.csv', module, presentation)
    )
    streamed = ((student, day, clicks) for student, _, day, clicks in live_rows(live, module, presentation))
    for student, day, clicks in chain(
        (row for row in recorded if row[1] is not None and row[1] <= recorded_to), streamed
    ):
        if student not in students or day is None or clicks is None or clicks <= 0:
            continue
        stats = students[student]
        # Pipeline total clicks includes all negative days; other activity cards
        # use days 0..cutoff and the chart window -14..cutoff respectively.
        stats['total'] += clicks
        if day >= -14:
            daily_totals[day] += clicks
            stats['last'] = day if stats['last'] is None else max(day, stats['last'])
        if day >= 0:
            stats['days'].add(day)
            if day <= STUDENT_ACTIVITY_CUTOFF_DAY:  # streamed weeks are not "weeks 3-4"
                stats['early' if day <= 13 else 'late'] += clicks
    eligible_assessments = set()
    with _iter_csv(root / 'assessments.csv') as rows:
        for row in rows:
            day = _parse_int(row.get('date'))
            if row.get('code_module') == module and row.get('code_presentation') == presentation and day is not None and day <= cutoff:
                eligible_assessments.add(row.get('id_assessment'))
    with _iter_csv(root / 'studentAssessment.csv') as rows:
        for row in rows:
            student, day = _parse_int(row.get('id_student')), _parse_int(row.get('date_submitted'))
            if student not in students or row.get('id_assessment') not in eligible_assessments or day is None or day > cutoff:
                continue
            stats = students[student]
            stats['submitted'] += 1
            try:
                score = float(row.get('score') or '')
            except ValueError:
                continue
            if math.isfinite(score) and 0 <= score <= 100:
                stats['scores'].append(score)
    count = len(students)
    def metric(values):
        known = [value for value in values if value is not None]
        return {'mean': math.fsum(known) / len(known) if known else None,
                'sample_size': len(known), 'missing_count': count - len(known)}
    rows = list(students.values())
    return {
        'code_module': module, 'code_presentation': presentation, 'cutoff_day': cutoff,
        'student_count': count, 'source': 'oulad_active_registrations', 'includes_current_student': True,
        'metrics': {
            'total_clicks': metric([s['total'] for s in rows]),
            'active_days': metric([len(s['days']) for s in rows]),
            # Average per student's mean, so students with more assignments do not dominate.
            'average_score': metric([math.fsum(s['scores']) / len(s['scores']) if s['scores'] else None for s in rows]),
            'submitted_assignments': metric([s['submitted'] for s in rows]),
            'clicks_weeks_1_2': metric([s['early'] for s in rows]),
            'clicks_weeks_3_4': metric([s['late'] for s in rows]),
            'days_since_last_activity': metric([cutoff - s['last'] if s['last'] is not None else None for s in rows]),
        },
        'daily': [{'day': day, 'mean_clicks': clicks / count} for day, clicks in daily_totals.items()],
    }
