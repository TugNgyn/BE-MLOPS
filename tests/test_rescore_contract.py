"""Backend side of the versioned rescore worker contract (shared with ml-data).

``contracts/rescore-output.v1.*`` are byte-for-byte copies of the files in the
ML repository; change them in both places together.
"""
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from dev_settings import dev_settings
from jsonschema import Draft202012Validator

from learnguard_backend.db.entities import MLPrediction
from learnguard_backend.services.rescoring import RescoringService

CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
SCHEMA = json.loads((CONTRACTS / "rescore-output.v1.schema.json").read_text(encoding="utf-8"))
EXAMPLE = json.loads((CONTRACTS / "rescore-output.v1.example.json").read_text(encoding="utf-8"))


def test_example_matches_schema():
    Draft202012Validator.check_schema(SCHEMA)
    Draft202012Validator(SCHEMA).validate(EXAMPLE)


def test_contract_covers_every_column_the_worker_must_supply():
    columns = {column.name for column in MLPrediction.__table__.columns} - {"run_id", "scored_at"}
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"]) == columns


def test_backend_accepts_the_contract_example():
    service = RescoringService(None, dev_settings(ml_repo_dir="/tmp"))
    before = {name: EXAMPLE[name] for name in SCHEMA["required"]}
    completed = subprocess.CompletedProcess([], 0, stdout=json.dumps(EXAMPLE), stderr="")
    with patch("subprocess.run", return_value=completed):
        assert service.infer(before) == EXAMPLE
