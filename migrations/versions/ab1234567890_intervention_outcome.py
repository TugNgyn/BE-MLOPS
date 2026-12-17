"""Add a structured outcome for newly closed interventions."""
from alembic import op
import sqlalchemy as sa

revision = "ab1234567890"
down_revision = "9a0123456789"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("interventions", sa.Column("owner_id", sa.BigInteger(), sa.ForeignKey("users.user_id")))
    op.execute("UPDATE interventions SET owner_id = advisor_id")
    op.add_column("interventions", sa.Column("outcome_code", sa.String(16)))
    op.create_check_constraint(
        "ck_interventions_outcome_code", "interventions",
        "outcome_code IN ('resolved', 'referred', 'declined', 'withdrawn', 'other')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_interventions_outcome_code", "interventions", type_="check")
    op.drop_column("interventions", "outcome_code")
    op.drop_column("interventions", "owner_id")
