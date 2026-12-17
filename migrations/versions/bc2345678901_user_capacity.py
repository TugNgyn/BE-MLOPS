"""Persist each user's weekly advisor capacity."""
import sqlalchemy as sa
from alembic import op

revision = "bc2345678901"
down_revision = "ab1234567890"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("advisor_capacity", sa.Column("user_id", sa.BigInteger(), sa.ForeignKey("users.user_id"), primary_key=True), sa.Column("capacity", sa.Integer(), sa.CheckConstraint("capacity BETWEEN 1 AND 100", name="advisor_capacity_check"), nullable=False))


def downgrade() -> None:
    op.drop_table("advisor_capacity")
