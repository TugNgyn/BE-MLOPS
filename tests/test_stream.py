"""Admin live-stream endpoints and their migration."""
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from test_advisor_workflow import ADMIN, WorkflowCase

from learnguard_backend.db.entities import (
    StreamCommand,
    StreamDailyStats,
    StreamStatus,
    StreamWeeklyRun,
)


class StreamApiTests(WorkflowCase):
    def queue(self, action):
        return self.admin.post("/admin/stream/commands", json={"action": action})

    def test_empty_stream(self):
        response = self.admin.get("/admin/stream")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "service_online": False, "current_day": None, "days": [], "runs": [], "commands": []})

    def test_rows_are_returned_and_heartbeat_decides_online(self):
        now = datetime.now(timezone.utc)
        with self.factory.begin() as session:
            session.add(StreamStatus(id=1, current_day=34, heartbeat_at=now))
            for day in (29, 28):
                session.add(StreamDailyStats(
                    sim_day=day, sim_week=5, events=2, clicks=9, active_students=1))
            session.add(StreamWeeklyRun(
                cutoff_day=34, sim_week=5, status="ok", scored=3, risk_up=1, risk_down=0))
        body = self.admin.get("/admin/stream").json()
        self.assertTrue(body["service_online"])
        self.assertEqual(body["current_day"], 34)
        self.assertEqual([day["sim_day"] for day in body["days"]], [28, 29])
        self.assertEqual((body["runs"][0]["cutoff_day"], body["runs"][0]["max_psi"]), (34, None))
        with self.factory.begin() as session:
            session.get(StreamStatus, 1).heartbeat_at = now - timedelta(seconds=31)
        self.assertFalse(self.admin.get("/admin/stream").json()["service_online"])

    def test_offline_service_open_command_is_superseded(self):
        for status in ("pending", "running"):
            with self.subTest(status=status):
                old = self.queue("next_week").json()["id"]
                with self.factory.begin() as session:
                    session.get(StreamCommand, old).status = status
                    session.merge(StreamStatus(
                        id=1, current_day=28,
                        heartbeat_at=datetime.now(timezone.utc) - timedelta(seconds=31)))
                response = self.queue("rescore")
                self.assertEqual(response.status_code, 202, response.text)
                with self.factory() as session:
                    stale = session.get(StreamCommand, old)
                    self.assertEqual(stale.status, "failed")
                    self.assertIsNotNone(stale.finished_at)
                    self.assertIn("ngừng hoạt động", stale.message)

    def test_one_open_command_at_a_time_and_audit(self):
        with self.factory.begin() as session:
            session.add(StreamStatus(
                id=1, current_day=28, heartbeat_at=datetime.now(timezone.utc)))
        first = self.queue("next_week")
        self.assertEqual(first.status_code, 202, first.text)
        self.assertEqual((first.json()["status"], first.json()["requested_by"]), ("pending", ADMIN))
        for status in ("pending", "running"):
            with self.factory.begin() as session:
                session.get(StreamCommand, first.json()["id"]).status = status
            refused = self.queue("rescore")
            self.assertEqual(refused.status_code, 409, refused.text)
            self.assertEqual(refused.json()["detail"]["code"], "stream_command_in_progress")
        self.assertEqual(self.audits("stream_command"), 1)
        with self.factory.begin() as session:
            session.get(StreamCommand, first.json()["id"]).status = "done"
        self.assertEqual(self.queue("restore").status_code, 202)
        commands = self.admin.get("/admin/stream").json()["commands"]
        self.assertEqual([item["action"] for item in commands], ["restore", "next_week"])
        # The database refuses a second open command, even if the API check is raced.
        with self.assertRaises(IntegrityError), self.factory.begin() as session:
            session.add(StreamCommand(action="rescore", status="running", requested_by=ADMIN))

    def test_unknown_action_and_non_admins_are_refused(self):
        self.assertEqual(self.queue("drop").status_code, 422)
        for client in (self.advisor, self.manager):
            self.assertEqual(client.get("/admin/stream").status_code, 403)
            self.assertEqual(client.post(
                "/admin/stream/commands", json={"action": "rescore"}).status_code, 403)
        self.assertEqual(self.audits("stream_command"), 0)


class StreamMigrationTests(unittest.TestCase):
    def test_upgrade_and_downgrade_on_sqlite(self):
        root = Path(__file__).resolve().parents[1]
        config = Config()
        config.set_main_option("script_location", str(root / "migrations"))
        scripts = ScriptDirectory.from_config(config)
        self.assertEqual(scripts.get_heads(), ["0a1b2c3d4e5f"])
        module = scripts.get_revision("0a1b2c3d4e5f").module
        with TemporaryDirectory() as directory:
            engine = create_engine(f"sqlite:///{Path(directory, 'stream.db')}")
            with engine.begin() as connection, Operations.context(MigrationContext.configure(connection)):
                module.upgrade()
                self.assertEqual(
                    {name for name in inspect(connection).get_table_names()},
                    {"stream_daily_stats", "stream_weekly_runs", "stream_commands", "stream_status"})
                insert = text("INSERT INTO stream_commands (action, status, requested_by) "
                              "VALUES ('rescore', 'pending', 1)")
                connection.execute(insert)
                with self.assertRaises(IntegrityError):
                    connection.execute(insert)
                module.downgrade()
                self.assertEqual(inspect(connection).get_table_names(), [])
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
