"""The work board migration runs on SQLite as well as PostgreSQL (its tables only)."""
import importlib.util
import unittest
from datetime import date
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

PATH = Path(__file__).resolve().parents[1] / "migrations" / "versions" / "ef5678901234_work_board.py"


def _load():
    spec = importlib.util.spec_from_file_location("work_board_migration", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WorkBoardMigrationTests(unittest.TestCase):
    def test_upgrade_and_downgrade_on_sqlite(self):
        migration = _load()
        self.assertEqual((migration.revision, migration.down_revision), ("ef5678901234", "de4567890123"))
        engine = create_engine("sqlite://")
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE users (user_id INTEGER PRIMARY KEY)"))
            connection.execute(text("INSERT INTO users VALUES (1)"))
            with Operations.context(MigrationContext.configure(connection)):
                migration.upgrade()
            tables = set(inspect(connection).get_table_names())
            self.assertTrue({"work_item", "work_item_event", "work_board_state", "demo_clock"} <= tables)
            insert = text(
                "INSERT INTO work_item (person_key, advisor_id, board_column, source, reasons, labels,"
                " signal_modules, pinned, position, touched, done_kind, created_day, column_since_day,"
                " created_at, updated_at) VALUES ('p', 1, 'week', 'system', '[]', '[]', 1, 0, 0, 0,"
                " :done, :day, :day, '2026-01-01', '2026-01-01')")
            connection.execute(insert, {"done": None, "day": date(2026, 1, 1)})
            connection.execute(insert, {"done": "closed", "day": date(2026, 1, 1)})  # history is allowed
            with self.assertRaises(IntegrityError), connection.begin_nested():
                connection.execute(insert, {"done": None, "day": date(2026, 1, 1)})
            with self.assertRaises(IntegrityError), connection.begin_nested():
                connection.execute(text("UPDATE work_item SET board_column = 'bogus'"))
            with Operations.context(MigrationContext.configure(connection)):
                migration.downgrade()
            self.assertNotIn("work_item", inspect(connection).get_table_names())


if __name__ == "__main__":
    unittest.main()
