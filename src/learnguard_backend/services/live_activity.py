"""Clicks replayed by the weekly data stream (presentation 2014B, days 28..55).

The stream service keeps one ``day-<n>.csv`` per streamed day (studentVle columns)
under the artifacts directory, and deletes them on restore. Without those files
every activity view stays at the day it was before.
"""

import csv
import os
from collections.abc import Iterator
from pathlib import Path

LIVE_PRESENTATION = "2014B"
FIRST_DAY, LAST_DAY = 28, 55

# (path, mtime_ns, size) of each streamed day, in order: usable as a cache key.
LiveDays = tuple[tuple[str, int, int], ...]


def live_dir(data_dir: Path) -> Path:
    """LIVE_STREAM_DIR, else ``artifacts/live-stream/days`` beside the OULAD directory."""
    configured = os.getenv("LIVE_STREAM_DIR", "")
    return Path(configured) if configured else data_dir.resolve().parent / "artifacts/live-stream/days"


def live_days(data_dir: Path, presentation: str) -> LiveDays:
    """The streamed days without a gap, starting at day 28."""
    if presentation != LIVE_PRESENTATION:
        return ()
    folder = live_dir(data_dir)
    days = []
    for day in range(FIRST_DAY, LAST_DAY + 1):
        path = folder / f"day-{day}.csv"
        try:
            st = path.stat()
        except OSError:
            break
        days.append((str(path), st.st_mtime_ns, st.st_size))
    return tuple(days)


def live_rows(days: LiveDays, module: str, presentation: str) -> Iterator[tuple[int, str, int, int]]:
    """Yield (id_student, id_site, day, clicks) of one class from the streamed days."""
    for offset, (path, _, _) in enumerate(days):
        day = FIRST_DAY + offset
        with open(path, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("code_module") != module or row.get("code_presentation") != presentation:
                    continue
                try:
                    student, clicks, row_day = (int(row[name]) for name in ("id_student", "sum_click", "date"))
                except (KeyError, TypeError, ValueError):
                    continue  # a file still being copied can end mid-line
                if row_day == day and clicks > 0:
                    yield student, (row.get("id_site") or "").strip(), day, clicks
