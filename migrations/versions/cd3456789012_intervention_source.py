"""Persist the origin of intervention cases."""
import sqlalchemy as sa
from alembic import op

revision = "cd3456789012"
down_revision = "bc2345678901"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "interventions",
        sa.Column("source", sa.String(6), nullable=False, server_default="list"),
    )
    op.create_check_constraint(
        "interventions_source_check", "interventions", "source IN ('list', 'manual')"
    )


def downgrade() -> None:
    op.drop_constraint("interventions_source_check", "interventions", type_="check")
    op.drop_column("interventions", "source")
