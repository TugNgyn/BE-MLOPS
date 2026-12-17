"""CSV rendering with a spreadsheet formula-injection guard."""
import csv
import io
from collections.abc import Iterable, Sequence
from typing import Any

MISSING = "Không có dữ liệu"
# A spreadsheet may treat these leading characters (also full-width) as a formula.
_FORMULA_STARTS = ("=", "+", "-", "@", "＝", "＋", "－", "＠")
_CONTROL_STARTS = ("\t", "\r", "\n")


def safe_cell(value: Any) -> Any:
    """Prefix an apostrophe to text a spreadsheet could evaluate. Numbers pass through."""
    if isinstance(value, str) and (
        value.startswith(_CONTROL_STARTS) or value.lstrip().startswith(_FORMULA_STARTS)
    ):
        return "'" + value
    return value


def render_csv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> bytes:
    """UTF-8 with BOM so Excel reads Vietnamese correctly; ``None`` is never 0."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    for row in rows:
        writer.writerow([MISSING if value is None else safe_cell(value) for value in row])
    return buffer.getvalue().encode("utf-8-sig")
