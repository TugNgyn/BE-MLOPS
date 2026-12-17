"""Warning signals per student enrolment, computed from the OULAD CSVs (design 06, section 2).

Everything is read once per presentation and cached; a board load never queries per
person and never builds a long SQL ``IN`` list. Only rows up to ``course_day`` count,
so the board can replay the course day by day.

Signals (all as of ``course_day``):

- ``idle14``: no click in the last 14 days (or never any click).
- ``missed_deadline``: an assessment due on or before ``course_day`` has no submission
  by ``course_day``. Exams are skipped: their date is the end of the course.
- ``low_score``: an assessment submitted in the last 7 days scored below 40.
"""

import csv
import logging
import mmap
import threading
from array import array
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from learnguard_backend.services.student_activity import (
    _parse_int,
    _presentation_block,
    _scan_prefix_rows,
)
from learnguard_backend.services.student_keys import pseudonymous_key

logger = logging.getLogger(__name__)

IDLE_DAYS = 14
LOW_SCORE_BELOW = 40
RECENT_SUBMISSION_DAYS = 7
_load_lock = threading.RLock()


@dataclass(frozen=True)
class Signals:
    idle14: bool = False
    missed_deadline: bool = False
    low_score: bool = False


@dataclass(frozen=True)
class _Presentation:
    key_to_id: dict[str, int]
    # id_student -> sorted days with at least one click
    active_days: dict[int, array]
    # (due day, id_assessment) for non-exam assessments with a date
    assessments: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class _Submissions:
    # id_assessment -> id_student -> (day submitted, score or None)
    by_assessment: dict[str, dict[int, tuple[int | None, int | None]]]


def _stamp(data_dir: Path) -> tuple[int, ...]:
    names = ("studentInfo.csv", "studentVle.csv", "assessments.csv", "studentAssessment.csv")
    return tuple(
        (data_dir / name).stat().st_mtime_ns if (data_dir / name).exists() else 0 for name in names
    )


@lru_cache(maxsize=4)
def _submissions(data_dir: Path, stamp: tuple[int, ...]) -> _Submissions:
    by_assessment: dict[str, dict[int, tuple[int | None, int | None]]] = {}
    path = data_dir / "studentAssessment.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                student = _parse_int(row.get("id_student"))
                assessment = (row.get("id_assessment") or "").strip()
                if student is None or not assessment:
                    continue
                by_assessment.setdefault(assessment, {})[student] = (
                    _parse_int(row.get("date_submitted")), _parse_int(row.get("score")),
                )
    return _Submissions(by_assessment)


@lru_cache(maxsize=128)
def _presentation(data_dir: Path, module: str, presentation: str,
                  stamp: tuple[int, ...]) -> _Presentation:
    key_to_id: dict[str, int] = {}
    info = data_dir / "studentInfo.csv"
    if info.exists():
        with info.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("code_module") == module and row.get("code_presentation") == presentation:
                    student = _parse_int(row.get("id_student"))
                    if student is not None:
                        key_to_id[pseudonymous_key(module, presentation, student)] = student

    days: dict[int, set[int]] = {}
    vle = data_dir / "studentVle.csv"
    if vle.exists() and vle.stat().st_size:
        with vle.open("rb") as binary, mmap.mmap(binary.fileno(), 0, access=mmap.ACCESS_READ) as view:
            block = _presentation_block(view, module, presentation)
            lo, hi = block if block is not None else (0, len(view))
            prefix = f'"{module}","{presentation}",'.encode()
            for fields in _scan_prefix_rows(view, prefix, lo, hi):
                if len(fields) < 6:
                    continue
                student, day, clicks = (_parse_int(fields[i]) for i in (2, 4, 5))
                if student is not None and day is not None and clicks is not None and clicks > 0:
                    days.setdefault(student, set()).add(day)

    assessments: list[tuple[int, str]] = []
    path = data_dir / "assessments.csv"
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("code_module") != module or row.get("code_presentation") != presentation:
                    continue
                due = _parse_int(row.get("date"))
                identifier = (row.get("id_assessment") or "").strip()
                if due is not None and identifier and (row.get("assessment_type") or "") != "Exam":
                    assessments.append((due, identifier))
    return _Presentation(
        key_to_id,
        {student: array("i", sorted(values)) for student, values in days.items()},
        tuple(sorted(assessments)),
    )


def warm_oulad_cache(data_dir: str) -> None:
    """Load the board's shared data for every presentation in the dataset."""
    if not data_dir:
        return
    root = Path(data_dir)
    with _load_lock:
        for name in ("studentInfo.csv", "studentVle.csv", "assessments.csv", "studentAssessment.csv"):
            if not (root / name).is_file():
                raise FileNotFoundError(f"Missing OULAD file: {name}")
        with (root / "studentInfo.csv").open(encoding="utf-8", newline="") as handle:
            presentations = {
                (row["code_module"], row["code_presentation"])
                for row in csv.DictReader(handle)
            }
        stamp = _stamp(root)
        _submissions(root, stamp)
        for module, presentation in sorted(presentations):
            _presentation(root, module, presentation, stamp)


def compute_signals(
    data_dir: str, enrolments: list[tuple[str, str, str]], course_day: int
) -> dict[tuple[str, str, str], Signals]:
    # functools.lru_cache permits duplicate computations on concurrent misses.
    with _load_lock:
        return _compute_signals(data_dir, enrolments, course_day)


def _compute_signals(
    data_dir: str, enrolments: list[tuple[str, str, str]], course_day: int
) -> dict[tuple[str, str, str], Signals]:
    """Signals for (code_module, code_presentation, student_key) enrolments.

    Returns nothing when the dataset is not configured or unreadable: the board then
    works from model flags and follow-ups only.
    """
    if not data_dir:
        return {}
    root = Path(data_dir)
    try:
        stamp = _stamp(root)
        submissions = _submissions(root, stamp).by_assessment
        grouped: dict[tuple[str, str], list[str]] = {}
        for module, presentation, student_key in enrolments:
            grouped.setdefault((module, presentation), []).append(student_key)
        result: dict[tuple[str, str, str], Signals] = {}
        for (module, presentation), keys in grouped.items():
            data = _presentation(root, module, presentation, stamp)
            due = [identifier for day, identifier in data.assessments if day <= course_day]
            for key in keys:
                student = data.key_to_id.get(key)
                if student is None:
                    continue
                active = data.active_days.get(student, array("i"))
                position = bisect_right(active, course_day)
                idle = position == 0 or course_day - active[position - 1] >= IDLE_DAYS
                missed = False
                for identifier in due:
                    submitted = submissions.get(identifier, {}).get(student)
                    if submitted is None or submitted[0] is None or submitted[0] > course_day:
                        missed = True
                        break
                low = False
                for _day, identifier in data.assessments:
                    submitted = submissions.get(identifier, {}).get(student)
                    if submitted is None or submitted[0] is None or submitted[1] is None:
                        continue
                    if course_day - RECENT_SUBMISSION_DAYS < submitted[0] <= course_day \
                            and submitted[1] < LOW_SCORE_BELOW:
                        low = True
                        break
                result[(module, presentation, key)] = Signals(idle, missed, low)
        return result
    except (OSError, ValueError, csv.Error):
        logger.exception("OULAD signals unavailable")
        return {}
