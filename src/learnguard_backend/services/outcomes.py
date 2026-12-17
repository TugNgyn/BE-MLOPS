"""Final course results replayed from the OULAD ``studentInfo.csv`` (simulation)."""
import csv
from pathlib import Path

from learnguard_backend.db.entities import FINAL_RESULTS
from learnguard_backend.services.student_keys import pseudonymous_key

_COLUMNS = ("code_module", "code_presentation", "id_student", "final_result")


def replayed_results(data_dir: Path, code_module: str, code_presentation: str) -> dict[str, str]:
    """``student_key`` -> final result for one presentation; raw ids are not kept.

    Raises ``OSError`` or ``ValueError`` when the file cannot be used. Rows with a
    blank or unknown result or student id are left out.
    """
    results: dict[str, str] = {}
    with (data_dir / "studentInfo.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError("studentInfo.csv is missing a required column")
        for row in reader:
            if (row["code_module"], row["code_presentation"]) != (code_module, code_presentation):
                continue
            student_id, result = (row["id_student"] or "").strip(), row["final_result"]
            if result in FINAL_RESULTS and student_id.isdigit():
                key = pseudonymous_key(code_module, code_presentation, int(student_id))
                results[key] = result
    return results
