"""Live data stream: daily stats, weekly scoring runs, admin commands and heartbeat."""
import sqlalchemy as sa
from alembic import op

revision = "0a1b2c3d4e5f"
down_revision = "f0123456789a"
branch_labels = None
depends_on = None

_TABLES = "stream_daily_stats, stream_weekly_runs, stream_commands, stream_status"
_SEQUENCES = "stream_weekly_runs_id_seq, stream_commands_id_seq"


def _int(name, **extra):
    return sa.Column(name, sa.Integer(), nullable=False, **extra)


def _time(name, **extra):
    extra.setdefault("server_default", sa.func.now())
    return sa.Column(name, sa.DateTime(timezone=True), **extra)


def upgrade() -> None:
    op.create_table(
        "stream_daily_stats",
        _int("sim_day", primary_key=True, autoincrement=False),
        _int("sim_week"), _int("events"), _int("clicks"), _int("active_students"),
        _time("updated_at", nullable=False),
    )
    op.create_table(
        "stream_weekly_runs",
        _int("id", primary_key=True),
        _int("cutoff_day"), _int("sim_week"),
        sa.Column("status", sa.String(16), nullable=False),
        _int("scored", server_default="0"), _int("risk_up", server_default="0"),
        _int("risk_down", server_default="0"),
        sa.Column("drift_decision", sa.Text()),
        sa.Column("max_psi", sa.Float()),
        _time("finished_at", nullable=False),
        sa.CheckConstraint("status IN ('ok', 'quarantined', 'failed')", name="ck_stream_run_status"),
    )
    op.create_table(
        "stream_commands",
        _int("id", primary_key=True),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("status", sa.String(8), nullable=False),
        _int("requested_by"),
        _time("requested_at", nullable=False),
        _time("finished_at", server_default=None),
        sa.Column("message", sa.Text()),
        sa.CheckConstraint("action IN ('next_week', 'rescore', 'restore')", name="ck_stream_command_action"),
        sa.CheckConstraint("status IN ('pending', 'running', 'done', 'failed')",
                           name="ck_stream_command_status"),
    )
    # At most one open command, also when two admins click at the same time.
    open_only = sa.text("status IN ('pending', 'running')")
    op.create_index("uq_stream_command_open", "stream_commands", [sa.text("(status IS NOT NULL)")],
                    unique=True, postgresql_where=open_only, sqlite_where=open_only)
    op.create_table(
        "stream_status",
        _int("id", primary_key=True, autoincrement=False),
        _int("current_day"),
        _time("heartbeat_at", nullable=False),
        sa.CheckConstraint("id = 1", name="ck_stream_status_single"),
    )
    if op.get_bind().dialect.name == "postgresql":
        # The application role gets the same table privileges as on advisor_assignments;
        # the stream service (lg_ml_writer) publishes results and picks up commands.
        op.execute(f"""DO $$ DECLARE grant_row record; target text; BEGIN
          FOR grant_row IN SELECT grantee, privilege_type FROM information_schema.role_table_grants
            WHERE table_schema = current_schema() AND table_name = 'advisor_assignments'
              AND privilege_type IN ('SELECT', 'INSERT', 'UPDATE', 'DELETE')
          LOOP
            target := CASE WHEN grant_row.grantee = 'PUBLIC' THEN 'PUBLIC'
                           ELSE quote_ident(grant_row.grantee) END;
            EXECUTE format('GRANT %s ON {_TABLES} TO %s', grant_row.privilege_type, target);
            IF grant_row.privilege_type = 'INSERT' THEN
              EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE {_SEQUENCES} TO %s', target);
            END IF;
          END LOOP;
          IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'lg_ml_writer') THEN
            GRANT SELECT, INSERT, UPDATE, DELETE
              ON stream_daily_stats, stream_weekly_runs, stream_status TO lg_ml_writer;
            GRANT SELECT, UPDATE ON stream_commands TO lg_ml_writer;
            GRANT USAGE, SELECT ON SEQUENCE stream_weekly_runs_id_seq TO lg_ml_writer;
          END IF;
        END $$""")


def downgrade() -> None:
    for table in ("stream_status", "stream_commands", "stream_weekly_runs", "stream_daily_stats"):
        op.drop_table(table)
