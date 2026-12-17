"""Advisor work board: work items, their audit events, board state and the demo clock."""
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "ef5678901234"
down_revision = "de4567890123"
branch_labels = None
depends_on = None

_COLUMNS = "'today', 'week', 'backlog', 'snoozed', 'done'"
_DONE = "'contacted', 'closed', 'dismissed', 'recovered'"
_DISMISS = "'already_contacted', 'not_enrolled', 'not_a_concern', 'other'"
_TABLES = "work_item, work_item_event, work_board_state, demo_clock"
_SEQUENCES = "work_item_id_seq, work_item_event_id_seq"


def _id():
    return sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                     primary_key=True, autoincrement=True)


def upgrade() -> None:
    op.create_table(
        "work_item", _id(),
        sa.Column("person_key", sa.String(16), nullable=False),
        sa.Column("advisor_id", sa.BigInteger(), sa.ForeignKey("users.user_id"), nullable=False),
        sa.Column("board_column", sa.String(8), nullable=False),
        sa.Column("priority", sa.String(2)),
        sa.Column("source", sa.String(8), nullable=False),
        sa.Column("reasons", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
                  nullable=False),
        sa.Column("labels", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
                  nullable=False),
        sa.Column("signal_modules", sa.Integer(), nullable=False),
        sa.Column("pinned", sa.Boolean(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("snoozed_until", sa.Date()),
        sa.Column("dismiss_reason", sa.String(24)),
        sa.Column("dismiss_note", sa.Text()),
        sa.Column("note", sa.Text()),
        sa.Column("touched", sa.Boolean(), nullable=False),
        sa.Column("done_kind", sa.String(12)),
        sa.Column("created_day", sa.Date(), nullable=False),
        sa.Column("column_since_day", sa.Date(), nullable=False),
        sa.Column("done_day", sa.Date()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(f"board_column IN ({_COLUMNS})", name="ck_work_item_column"),
        sa.CheckConstraint("priority IS NULL OR priority IN ('P1', 'P2')", name="ck_work_item_priority"),
        sa.CheckConstraint("source IN ('system', 'advisor')", name="ck_work_item_source"),
        sa.CheckConstraint(f"done_kind IS NULL OR done_kind IN ({_DONE})", name="ck_work_item_done_kind"),
        sa.CheckConstraint(f"dismiss_reason IS NULL OR dismiss_reason IN ({_DISMISS})",
                           name="ck_work_item_dismiss_reason"),
    )
    where = sa.text("done_kind IS NULL")
    op.create_index("uq_work_item_open_person", "work_item", ["person_key"], unique=True,
                    postgresql_where=where, sqlite_where=where)
    op.create_index("ix_work_item_advisor", "work_item", ["advisor_id", "board_column"])

    op.create_table(
        "work_item_event", _id(),
        sa.Column("work_item_id", sa.BigInteger(),
                  sa.ForeignKey("work_item.id", ondelete="CASCADE"), nullable=False),
        sa.Column("actor_id", sa.BigInteger(), sa.ForeignKey("users.user_id")),
        sa.Column("action", sa.String(24), nullable=False),
        sa.Column("from_column", sa.String(8)),
        sa.Column("to_column", sa.String(8)),
        sa.Column("detail", sa.JSON().with_variant(postgresql.JSONB(), "postgresql"),
                  nullable=False),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_work_item_event_item", "work_item_event", ["work_item_id", "at"])

    op.create_table(
        "work_board_state",
        sa.Column("advisor_id", sa.BigInteger(), sa.ForeignKey("users.user_id"), primary_key=True),
        sa.Column("board_day", sa.Date(), nullable=False),
        sa.Column("roster_hash", sa.String(64), nullable=False),
    )
    op.create_table(
        "demo_clock",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("offset_days", sa.Integer(), nullable=False),
        sa.CheckConstraint("id = 1"),
        sa.CheckConstraint("offset_days >= 0"),
    )
    if op.get_bind().dialect.name == "postgresql":
        # The application role gets the same table privileges as on advisor_assignments.
        op.execute(f"""DO $$ DECLARE grant_row record; BEGIN
          FOR grant_row IN SELECT grantee, privilege_type FROM information_schema.role_table_grants
            WHERE table_schema = current_schema() AND table_name = 'advisor_assignments'
              AND privilege_type IN ('SELECT', 'INSERT', 'UPDATE', 'DELETE')
          LOOP
            EXECUTE format('GRANT %s ON {_TABLES} TO %s',
                           grant_row.privilege_type,
                           CASE WHEN grant_row.grantee = 'PUBLIC' THEN 'PUBLIC'
                                ELSE quote_ident(grant_row.grantee) END);
            IF grant_row.privilege_type = 'INSERT' THEN
              EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE {_SEQUENCES} TO %s',
                             CASE WHEN grant_row.grantee = 'PUBLIC' THEN 'PUBLIC'
                                  ELSE quote_ident(grant_row.grantee) END);
            END IF;
          END LOOP;
        END $$""")


def downgrade() -> None:
    op.drop_table("demo_clock")
    op.drop_table("work_board_state")
    op.drop_index("ix_work_item_event_item", table_name="work_item_event")
    op.drop_table("work_item_event")
    op.drop_index("ix_work_item_advisor", table_name="work_item")
    op.drop_index("uq_work_item_open_person", table_name="work_item")
    op.drop_table("work_item")
