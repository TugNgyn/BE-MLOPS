"""Raw OULAD activity statistics for one student (Student Profile cards).

Reads the raw OULAD CSV dataset (studentInfo / studentVle / assessments /
studentAssessment / vle) directly with the csv stdlib — the backend
deliberately has no pandas dependency.

``studentVle.csv`` is ~450MB / 10.6M rows (one row per student–site–day
use), so a full ``csv.DictReader`` pass per request takes ~35s. Instead the
file is memory-mapped, the (code_module, code_presentation) byte block is
located by binary search (the archive ships rows grouped by module +
presentation), and the student's line prefix
``"module","presentation","id_student",`` is matched with ``bytes.find``
(memchr speed) — only the few matching rows are CSV-parsed: well under a
second per request. A full-file fallback scan keeps the result correct if
the block layout ever changes.

The day window matches the ml-data pipeline feature window: the cutoff is
day 27 (end of week 4, inclusive — ``ml-data/src/learnguard/settings.py``
``CUTOFF_DAY``). Weeks buckets:

    - pre-start:   day -14 .. -1   (label "Trước khóa")
    - week 1..4:   day 0-6 / 7-13 / 14-20 / 21-27
"""

import csv
import mmap
import threading
from bisect import bisect_left
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, cast

from learnguard_backend.services.live_activity import LiveDays, live_days, live_rows
from learnguard_backend.services.student_keys import pseudonymous_key

# End of week 4, inclusive — MUST match ml-data settings.CUTOFF_DAY
# (ml-data/src/learnguard/settings.py) so this view shows exactly the
# window the model features were built on. The weekly data stream moves it forward.
STUDENT_ACTIVITY_CUTOFF_DAY = 27

# (label, from_day, to_day) — pre-start only counts day >= -14.
_ACTIVITY_WEEK_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("Trước khóa", -14, -1),
    ("Tuần 1", 0, 6),
    ("Tuần 2", 7, 13),
    ("Tuần 3", 14, 20),
    ("Tuần 4", 21, STUDENT_ACTIVITY_CUTOFF_DAY),
)

_ACTIVITY_BREAKDOWN_TOP = 6


def _week_buckets(cutoff: int) -> list[tuple[str, int, int]]:
    """Weeks 1-4, plus every later week that has streamed days (the last one may be partial)."""
    return [*_ACTIVITY_WEEK_BUCKETS, *(
        (f"Tuần {start // 7 + 1}", start, min(start + 6, cutoff))
        for start in range(STUDENT_ACTIVITY_CUTOFF_DAY + 1, cutoff + 1, 7)
    )]


def activity_cutoff_day(data_dir: Path, code_presentation: str) -> int:
    """Last day activity is shown for: day 27, or the last streamed day."""
    return STUDENT_ACTIVITY_CUTOFF_DAY + len(live_days(data_dir, code_presentation))
_PRE_START_MIN_DAY = -14
_LOCK_GUARD = threading.Lock()
_KEY_LOCKS: dict[tuple[Any, ...], threading.Lock] = {}


def _lock_for(key: tuple[Any, ...]) -> threading.Lock:
    with _LOCK_GUARD:
        lock = _KEY_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[key] = lock
        return lock


def _file_stamp(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


@lru_cache(maxsize=64)
def _cached_assessment_days(
    folder: str, code_module: str, code_presentation: str, stamp: tuple[int, int]
) -> tuple[int, ...]:
    with _iter_csv(Path(folder) / "assessments.csv") as reader:
        days = {
            _parse_int(row.get("date")) for row in reader
            if row.get("code_module") == code_module
            and row.get("code_presentation") == code_presentation
        }
    return tuple(sorted(day for day in days if day is not None))


def assessment_days(data_dir: str, code_module: str, code_presentation: str) -> list[int]:
    """Return scheduled assessment days for a presentation when OULAD is available."""
    if not data_dir:
        return []
    path = Path(data_dir) / "assessments.csv"
    try:
        folder = str(Path(data_dir).resolve())
        stamp = _file_stamp(path)
        if stamp == (0, 0):
            return []
        with _lock_for(("assessment_days", folder, code_module, code_presentation, stamp)):
            return list(_cached_assessment_days(folder, code_module, code_presentation, stamp))
    except OSError:
        return []


def _parse_int(raw: str | None) -> int | None:
    """Parse an int CSV cell; blank/garbage -> ``None`` (never raises)."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


@contextmanager
def _iter_csv(path: Path):
    """Yield a ``csv.DictReader`` for ``path`` (file closed on exit)."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        yield csv.DictReader(handle)


def _line_at(view: "mmap.mmap", offset: int) -> tuple[int, int]:
    """Byte range [start, end) of the CSV line containing ``offset``."""
    if offset <= 0:
        line_start = 0
    else:
        newline = view.rfind(b"\n", 0, offset)
        line_start = 0 if newline == -1 else newline + 1
    line_end = view.find(b"\n", line_start)
    return line_start, len(view) if line_end == -1 else line_end


def _first_line_offset(
    view: "mmap.mmap", predicate, lo: int = 0
) -> int:
    """Smallest line-start offset >= lo whose line satisfies ``predicate``."""
    hi = len(view)
    while lo < hi:
        mid = (lo + hi) // 2
        line_start, line_end = _line_at(view, mid)
        if predicate(view[line_start:line_end]):
            hi = line_start
        else:
            lo = line_end + 1
    return lo


def _presentation_block(
    view: "mmap.mmap", code_module: str, code_presentation: str
) -> tuple[int, int] | None:
    """Byte range [start, end) of one presentation's rows in studentVle.csv.

    The OULAD archive ships studentVle.csv grouped (contiguous) by
    code_module, code_presentation — verified over the full dataset — so a
    binary search finds the block and only ~20MB instead of the whole ~450MB
    needs scanning. Returns ``None`` (-> full-file fallback scan) when the
    layout does not hold for this file.
    """
    prefix = f'"{code_module}","{code_presentation}",'.encode()
    # Skip the header line: it starts with lowercase "code_module" and thus
    # sorts AFTER the uppercase data lines, breaking the binary search's
    # monotonicity if included.
    header_newline = view.find(b"\n")
    lo = 0 if header_newline == -1 else header_newline + 1
    start = _first_line_offset(view, lambda line: line >= prefix, lo=lo)
    if start >= len(view) or view[start : start + len(prefix)] != prefix:
        return None
    end = _first_line_offset(
        view, lambda line: not line.startswith(prefix), lo=start
    )
    return start, end


def _scan_prefix_rows(
    view: "mmap.mmap", prefix: bytes, lo: int, hi: int
) -> Iterator[list[str]]:
    """Yield CSV rows of lines starting with ``prefix`` within [lo, hi)."""
    start = lo
    while start < hi:
        pos = view.find(prefix, start, hi)
        if pos == -1:
            return
        if pos == 0 or view[pos - 1] == 10:  # 10 == b"\n" (line-start guard)
            end = view.find(b"\n", pos, hi)
            stop = end if end != -1 else hi
            line = view[pos:stop].rstrip(b"\r")  # CRLF archives
            yield next(csv.reader([line.decode("utf-8")]))
            start = stop + 1 if end != -1 else hi
        else:
            start = pos + 1


def _iter_vle_rows_for_student(
    path: Path, code_module: str, code_presentation: str, id_student: int
) -> Iterator[list[str]]:
    """Yield the CSV rows of one student from the huge ``studentVle.csv``.

    Memory-maps the file, binary-searches the (code_module,
    code_presentation) byte block, and matches the line prefix
    ``'"module","presentation","id_student",'`` with ``bytes.find`` (the
    line prefix uniquely identifies the student's rows; a line-start guard
    rejects any mid-line coincidence). Only matching lines are copied and
    CSV-parsed. Falls back to a full-file scan when the presentation block
    cannot be located.
    """
    prefix = f'"{code_module}","{code_presentation}","{id_student}",'.encode()
    with path.open("rb") as handle:
        if path.stat().st_size == 0:
            return
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            block = _presentation_block(view, code_module, code_presentation)
            ranges = [block] if block is not None else [(0, len(view))]
            for lo, hi in ranges:
                yield from _scan_prefix_rows(view, prefix, lo, hi)


@lru_cache(maxsize=64)
def _cached_student_map(
    folder: str,
    code_module: str,
    code_presentation: str,
    stamp: tuple[int, int],
) -> dict[str, int]:
    path = Path(folder) / "studentInfo.csv"
    mapping: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None) or []
        try:
            i_module = header.index("code_module")
            i_presentation = header.index("code_presentation")
            i_student = header.index("id_student")
        except ValueError:
            return mapping
        widest = max(i_module, i_presentation, i_student)
        for row in reader:
            if len(row) <= widest:
                continue
            if (
                row[i_module] != code_module
                or row[i_presentation] != code_presentation
            ):
                continue
            id_student = _parse_int(row[i_student])
            if id_student is None:
                continue
            key = pseudonymous_key(code_module, code_presentation, id_student)
            mapping.setdefault(key, id_student)
    return mapping


def resolve_student_id(
    data_dir: Path,
    code_module: str,
    code_presentation: str,
    student_key: str,
) -> int | None:
    """Reverse-map a pseudonymous student_key to the raw ``id_student``.

    student_key is one-way sha256 (see ``student_keys.py``), so the only
    mapping is brute-force: hash every id_student enrolled in this
    (code_module, code_presentation) and compare. Returns ``None`` when no
    student in the presentation matches (-> 404 student_not_found).
    """
    folder = str(data_dir.resolve())
    stamp = _file_stamp(data_dir / "studentInfo.csv")
    with _lock_for(("student_map", folder, code_module, code_presentation, stamp)):
        mapping = _cached_student_map(folder, code_module, code_presentation, stamp)
    return mapping.get(student_key)


_CLASS_STATS_FILES = (
    "studentInfo.csv",
    "vle.csv",
    "studentVle.csv",
    "assessments.csv",
    "studentAssessment.csv",
)


@lru_cache(maxsize=32)
def _cached_class_statistics(
    folder: str,
    module: str,
    presentation: str,
    stamp: tuple[tuple[int, int], ...],
    live: LiveDays = (),
) -> dict:
    """Aggregate enrolled students once per presentation, including inactive students."""
    data_dir = Path(folder)
    cutoff = STUDENT_ACTIVITY_CUTOFF_DAY + len(live)
    with _iter_csv(data_dir / "studentInfo.csv") as reader:
        students = {
            student for row in reader
            if row.get("code_module") == module and row.get("code_presentation") == presentation
            if (student := _parse_int(row.get("id_student"))) is not None
        }
    activity: dict[int, dict[int, int]] = {student: {} for student in students}
    categories: dict[int, dict[str, int]] = {student: {} for student in students}
    site_types: dict[str, str] = {}
    with _iter_csv(data_dir / "vle.csv") as reader:
        for row in reader:
            if row.get("code_module") != module or row.get("code_presentation") != presentation:
                continue
            id_site = (row.get("id_site") or "").strip()
            activity_type = (row.get("activity_type") or "").strip()
            if id_site and activity_type:
                site_types[id_site] = activity_type
    path = data_dir / "studentVle.csv"
    with path.open("rb") as handle:
        if path.stat().st_size:
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
                block = _presentation_block(view, module, presentation)
                lo, hi = block if block is not None else (0, len(view))
                prefix = f'"{module}","{presentation}",'.encode()
                for row in _scan_prefix_rows(view, prefix, lo, hi):
                    if len(row) < 6:
                        continue
                    student, day, clicks = (_parse_int(row[i]) for i in (2, 4, 5))
                    if (
                        student in activity
                        and day is not None
                        and clicks is not None
                        and clicks > 0
                        and _PRE_START_MIN_DAY <= day <= STUDENT_ACTIVITY_CUTOFF_DAY
                    ):
                        daily = activity[student]
                        daily[day] = daily.get(day, 0) + clicks
                        category = site_types.get(row[3].strip())
                        if category:
                            by_type = categories[student]
                            by_type[category] = by_type.get(category, 0) + clicks
    # Days after the cutoff come from the stream only, never from the recorded file.
    for student, site, day, clicks in live_rows(live, module, presentation):
        if student in activity:
            activity[student][day] = activity[student].get(day, 0) + clicks
            category = site_types.get(site)
            if category:
                categories[student][category] = categories[student].get(category, 0) + clicks

    assessments_meta: list[dict[str, object]] = []
    with _iter_csv(data_dir / "assessments.csv") as reader:
        for row in reader:
            if row.get("code_module") != module or row.get("code_presentation") != presentation:
                continue
            assessment_day = _parse_int(row.get("date"))
            if assessment_day is None or assessment_day > cutoff:
                continue
            assessments_meta.append(
                {
                    "id_assessment": (row.get("id_assessment") or "").strip(),
                    "assessment_type": (row.get("assessment_type") or "").strip(),
                    "assessment_day": assessment_day,
                    "weight": _parse_int(row.get("weight")),
                }
            )
    assessments_meta.sort(key=lambda item: cast(int, item["assessment_day"]))
    assessments_by_id: dict[str, int] = {
        cast(str, item["id_assessment"]): cast(int, item["assessment_day"])
        for item in assessments_meta
        if 0 <= cast(int, item["assessment_day"]) <= cutoff
    }
    all_assessment_ids = {cast(str, item["id_assessment"]) for item in assessments_meta}

    all_student_submissions: dict[int, dict[str, tuple[int | None, int | None]]] = {
        student: {} for student in students
    }
    scores: dict[str, list[int]] = {key: [] for key in assessments_by_id}
    student_scores: dict[int, list[int]] = {student: [] for student in students}
    student_submissions: dict[int, set[str]] = {student: set() for student in students}
    with (data_dir / "studentAssessment.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None) or []
        try:
            i_assessment = header.index("id_assessment")
            i_student = header.index("id_student")
            i_submitted = header.index("date_submitted")
            i_score = header.index("score")
        except ValueError:
            i_assessment = i_student = i_submitted = i_score = -1
        if i_assessment >= 0 and i_student >= 0:
            widest = max(i_assessment, i_student, i_submitted, i_score)
            for row in reader:
                if len(row) <= widest:
                    continue
                student = _parse_int(row[i_student])
                if student not in students:
                    continue
                assessment = row[i_assessment].strip()
                if assessment not in all_assessment_ids:
                    continue
                day = _parse_int(row[i_submitted]) if i_submitted >= 0 else None
                score = _parse_int(row[i_score]) if i_score >= 0 else None
                all_student_submissions[student][assessment] = (day, score)
                if assessment in assessments_by_id and day is not None and 0 <= day <= cutoff:
                    student_submissions[student].add(assessment)
                    if score is not None:
                        scores[assessment].append(score)
                        student_scores[student].append(score)

    class_size = len(activity)
    week_stats: list[dict[str, float]] | None = None
    day_stats: dict[int, tuple[float, float, float]] | None = None
    category_medians: dict[str, float] | None = None
    assessment_medians: dict[str, float] | None = None
    class_clicks_sorted: list[int] | None = None
    class_averages_sorted: list[float] | None = None
    summary_medians: dict[str, float | None] | None = None

    if class_size >= 10:
        week_stats = []
        for _, from_day, to_day in _week_buckets(cutoff):
            totals = [
                sum(value for day, value in daily.items() if from_day <= day <= to_day)
                for daily in activity.values()
            ]
            active = [
                sum(from_day <= day <= to_day for day in daily)
                for daily in activity.values()
            ]
            week_stats.append(
                {
                    "class_p25": _percentile(totals, 0.25),
                    "class_median": median(totals),
                    "class_p75": _percentile(totals, 0.75),
                    "class_median_days_active": median(active),
                }
            )
        day_stats = {}
        for day in range(_PRE_START_MIN_DAY, cutoff + 1):
            values = [daily.get(day, 0) for daily in activity.values()]
            day_stats[day] = (
                _percentile(values, 0.25),
                median(values),
                _percentile(values, 0.75),
            )
        all_categories = set(site_types.values())
        category_medians = {
            category: median([values.get(category, 0) for values in categories.values()])
            for category in all_categories
        }
        assessment_medians = {
            key: median(vals)
            for key, vals in scores.items()
            if vals
        }
        class_clicks = [
            sum(value for day, value in daily.items() if 0 <= day <= cutoff)
            for daily in activity.values()
        ]
        class_days = [
            sum(0 <= day <= cutoff for day in daily)
            for daily in activity.values()
        ]
        class_recency = [
            cutoff - max(day for day in daily if 0 <= day <= cutoff)
            for daily in activity.values()
            if any(0 <= day <= cutoff for day in daily)
        ]
        class_submitted = [len(values) for values in student_submissions.values()]
        class_averages = [sum(values) / len(values) for values in student_scores.values() if values]
        w12 = [sum(daily.get(day, 0) for day in range(14)) for daily in activity.values()]
        w34 = [sum(daily.get(day, 0) for day in range(14, 28)) for daily in activity.values()]

        class_clicks_sorted = sorted(class_clicks)
        class_averages_sorted = sorted(class_averages)
        summary_medians = {
            "class_median_clicks_w12": median(w12),
            "class_median_clicks_w34": median(w34),
            "class_median_clicks": median(class_clicks),
            "class_median_days_active": median(class_days),
            "class_median_days_since_active": median(class_recency) if class_recency else None,
            "class_median_submitted": median(class_submitted),
            "class_median_avg_score": median(class_averages) if class_averages else None,
        }

    return {
        "activity": activity,
        "categories": categories,
        "site_types": site_types,
        "assessments_meta": assessments_meta,
        "all_student_submissions": all_student_submissions,
        "week_stats": week_stats,
        "day_stats": day_stats,
        "category_medians": category_medians,
        "assessment_medians": assessment_medians,
        "class_clicks_sorted": class_clicks_sorted,
        "class_averages_sorted": class_averages_sorted,
        "summary_medians": summary_medians,
    }


def _class_statistics(data_dir: Path, module: str, presentation: str, live: LiveDays = ()) -> dict:
    """Return cached presentation-level statistics, keyed by file stamps."""
    resolved = data_dir.resolve()
    folder = str(resolved)
    stamp = tuple(_file_stamp(resolved / name) for name in _CLASS_STATS_FILES)
    with _lock_for(("class_stats", folder, module, presentation, stamp, live)):
        return _cached_class_statistics(folder, module, presentation, stamp, live)


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def build_student_activity(
    data_dir: Path,
    code_module: str,
    code_presentation: str,
    id_student: int,
) -> dict[str, object]:
    """Build the /activity payload for one student from the raw CSVs."""
    live = live_days(data_dir, code_presentation)
    cutoff = STUDENT_ACTIVITY_CUTOFF_DAY + len(live)
    class_data = _class_statistics(data_dir, code_module, code_presentation, live)
    class_activity = class_data["activity"]
    class_size = len(class_activity)

    if id_student in class_activity:
        clicks_by_day: dict[int, int] = class_activity[id_student]
        clicks_by_type: dict[str, int] = class_data["categories"][id_student]
    else:
        site_types = class_data["site_types"]
        clicks_by_day = {}
        clicks_by_type = {}
        vle_path = data_dir / "studentVle.csv"
        for row in _iter_vle_rows_for_student(
            vle_path, code_module, code_presentation, id_student
        ):
            # Row: [code_module, code_presentation, id_student, id_site, date,
            # sum_click] — module/presentation/id_student already matched by the
            # line prefix.
            if len(row) < 6:
                continue
            day = _parse_int(row[4])
            clicks = _parse_int(row[5])
            if day is None or clicks is None or clicks <= 0:
                continue
            if day < _PRE_START_MIN_DAY or day > STUDENT_ACTIVITY_CUTOFF_DAY:
                continue
            clicks_by_day[day] = clicks_by_day.get(day, 0) + clicks
            category = site_types.get(row[3].strip())
            if category:
                clicks_by_type[category] = clicks_by_type.get(category, 0) + clicks

    week_stats = class_data["week_stats"]
    weeks: list[dict[str, object]] = []
    for idx, (label, from_day, to_day) in enumerate(_week_buckets(cutoff)):
        bucket = {
            day: clicks
            for day, clicks in clicks_by_day.items()
            if from_day <= day <= to_day
        }
        w_stat = week_stats[idx] if week_stats is not None else None
        weeks.append(
            {
                "label": label,
                "from_day": from_day,
                "to_day": to_day,
                "clicks": sum(bucket.values()),
                # days_active = DISTINCT days with sum_click > 0 in bucket.
                "days_active": sum(1 for clicks in bucket.values() if clicks > 0),
                "class_p25": w_stat["class_p25"] if w_stat is not None else None,
                "class_median": w_stat["class_median"] if w_stat is not None else None,
                "class_p75": w_stat["class_p75"] if w_stat is not None else None,
                "class_median_days_active": w_stat["class_median_days_active"] if w_stat is not None else None,
            }
        )

    submissions_by_assessment = class_data["all_student_submissions"].get(id_student, {})
    assessment_medians = class_data["assessment_medians"]
    submission_rows: list[dict[str, object]] = []
    for meta in class_data["assessments_meta"]:
        id_assessment = cast(str, meta["id_assessment"])
        submitted = submissions_by_assessment.get(id_assessment)
        submitted_day, score = submitted if submitted is not None else (None, None)
        submission_rows.append(
            {
                "assessment_type": meta["assessment_type"],
                "assessment_day": meta["assessment_day"],
                "submitted_day": submitted_day,
                "score": score,
                "weight": meta["weight"],
                "status": "submitted" if submitted is not None else "not_submitted",
                "class_median_score": (
                    assessment_medians.get(id_assessment)
                    if assessment_medians is not None
                    else None
                ),
            }
        )

    category_medians = class_data["category_medians"]
    breakdown = [
        {
            "category": category,
            "clicks": clicks,
            "class_median_clicks": (
                category_medians.get(category)
                if category_medians is not None
                else None
            ),
        }
        for category, clicks in sorted(
            (item for item in clicks_by_type.items() if item[1] > 0),
            key=lambda item: item[1],
            reverse=True,
        )[:_ACTIVITY_BREAKDOWN_TOP]
    ]

    day_stats = class_data["day_stats"]
    days = []
    for day in range(_PRE_START_MIN_DAY, cutoff + 1):
        d_stat = day_stats[day] if day_stats is not None else None
        days.append(
            {
                "day": day,
                "clicks": clicks_by_day.get(day, 0),
                "class_p25": d_stat[0] if d_stat is not None else None,
                "class_median": d_stat[1] if d_stat is not None else None,
                "class_p75": d_stat[2] if d_stat is not None else None,
            }
        )

    eligible = [row for row in submission_rows if 0 <= cast(int, row["assessment_day"]) <= cutoff]
    submitted_rows = [row for row in eligible if row["submitted_day"] is not None and 0 <= cast(int, row["submitted_day"]) <= cutoff]
    own_scores = [cast(int, row["score"]) for row in submitted_rows if row["score"] is not None]
    own_clicks = sum(clicks_by_day.get(day, 0) for day in range(cutoff + 1))
    own_average = sum(own_scores) / len(own_scores) if own_scores else None
    class_clicks_sorted = class_data["class_clicks_sorted"]
    class_averages_sorted = class_data["class_averages_sorted"]
    summary_medians = class_data["summary_medians"]
    return {
        "cutoff_day": cutoff,
        "class_size": class_size,
        "days": days,
        "summary": {
            "clicks": own_clicks,
            "clicks_percentile": (
                100 * bisect_left(class_clicks_sorted, own_clicks) / class_size
                if class_clicks_sorted is not None
                else None
            ),
            "avg_score_percentile": (
                100 * bisect_left(class_averages_sorted, own_average) / len(class_averages_sorted)
                if class_averages_sorted is not None and own_average is not None and class_averages_sorted
                else None
            ),
            "clicks_w12": sum(clicks_by_day.get(day, 0) for day in range(14)),
            "clicks_w34": sum(clicks_by_day.get(day, 0) for day in range(14, 28)),
            "class_median_clicks_w12": summary_medians["class_median_clicks_w12"] if summary_medians is not None else None,
            "class_median_clicks_w34": summary_medians["class_median_clicks_w34"] if summary_medians is not None else None,
            "class_median_clicks": summary_medians["class_median_clicks"] if summary_medians is not None else None,
            "days_active": sum(clicks_by_day.get(day, 0) > 0 for day in range(cutoff + 1)),
            "class_median_days_active": summary_medians["class_median_days_active"] if summary_medians is not None else None,
            "class_median_days_since_active": summary_medians["class_median_days_since_active"] if summary_medians is not None else None,
            "class_median_submitted": summary_medians["class_median_submitted"] if summary_medians is not None else None,
            "avg_score": own_average,
            "class_median_avg_score": summary_medians["class_median_avg_score"] if summary_medians is not None else None,
            "submitted": len(submitted_rows),
            "due": len(eligible),
        },
        "daily": [
            {"day": day, "clicks": clicks_by_day.get(day, 0)}
            for day in range(_PRE_START_MIN_DAY, cutoff + 1)
        ],
        "weeks": weeks,
        "submissions": submission_rows,
        "activity_breakdown": breakdown,
    }
