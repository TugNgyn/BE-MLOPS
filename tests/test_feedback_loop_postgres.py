"""The feedback-loop, workflow and authorization suites on a migrated PostgreSQL.

Opt in with a disposable local database whose name ends in ``_test``; every
table in it is truncated:

    FEEDBACK_TEST_PG_DSN=postgresql+psycopg://user:password@127.0.0.1:5432/feedback_test
"""
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import test_advisor_workflow
import test_feedback_loop
import test_insights
import test_student_authorization
import test_work_board
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import close_all_sessions, sessionmaker

from learnguard_backend.db.entities import AdvisorAssignment, Base, MLPrediction

DSN = os.getenv("FEEDBACK_TEST_PG_DSN", "")
_factory: sessionmaker | None = None


def _migrated_factory():
    """An emptied copy of the migrated schema for one test."""
    global _factory
    if _factory is None:
        url = make_url(DSN)
        if url.host not in ("127.0.0.1", "localhost") or not str(url.database).endswith("_test"):
            raise RuntimeError("Only a disposable local *_test database is allowed")
        engine = create_engine(DSN)
        # The ML pipeline owns this table; Alembic owns the others.
        Base.metadata.tables["ml_predictions"].create(engine, checkfirst=True)
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=Path(__file__).resolve().parents[1], env={**os.environ, "DATABASE_URL": DSN},
            check=True, capture_output=True, timeout=60,
        )
        _factory = sessionmaker(bind=engine, expire_on_commit=False)
    # A session left open by an earlier test would block TRUNCATE.
    close_all_sessions()
    with _factory.begin() as session:
        session.execute(text(f"TRUNCATE {', '.join(Base.metadata.tables)} RESTART IDENTITY CASCADE"))
    return _factory


def _on_postgres(name, case):
    def setUp(self):
        patcher = patch("test_advisor_workflow._sqlite_factory", _migrated_factory)
        patcher.start()
        self.addCleanup(patcher.stop)
        case.setUp(self)

    return type(f"Postgres{name}", (case,), {"setUp": setUp, "__module__": __name__})


# Without a database nothing is defined, so nothing is collected.
if DSN:
    for _module in (test_feedback_loop, test_advisor_workflow, test_student_authorization,
                    test_insights, test_work_board):
        for _name, _case in list(vars(_module).items()):
            if (isinstance(_case, type) and issubclass(_case, test_advisor_workflow.WorkflowCase)
                    and _case.__module__ == _module.__name__):
                globals()[f"Postgres{_name}"] = _on_postgres(_name, _case)
    del _module, _name, _case  # or the last class would be collected twice

    class PostgresLargePriorityList(_on_postgres("LargePriorityList", test_advisor_workflow.WorkflowCase)):
        def test_thousands_of_assigned_students(self):
            now = datetime.now(timezone.utc)
            with self.factory.begin() as session:
                for n in range(10000):
                    key = f"{n:016x}"
                    session.add(MLPrediction(
                        code_module="BBB", code_presentation="2014B", student_key=key,
                        split="validation", risk_score=0.8, threshold=0.5, status="scored",
                        model_version="m1", snapshot_version="s1", cutoff_day=27,
                        run_id="run-1", scored_at=now,
                    ))
                    session.add(AdvisorAssignment(
                        code_module="BBB", code_presentation="2014B", student_key=key,
                        advisor_id=2, assigned_by=1, assigned_at=now,
                    ))
            response = self.advisor.get("/priority-list")
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(response.json()["items"]), 10000)
            response = self.advisor.get("/priority-list/export.csv", params={"limit": 100})
            self.assertEqual(response.status_code, 200, response.text)
