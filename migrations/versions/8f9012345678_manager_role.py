"""Allow manager accounts and enforce the backend role set."""

from alembic import op

revision = "8f9012345678"
down_revision = "7e8f90123456"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The baseline migration has no role check. A schema created from ORM metadata
    # can already have the PostgreSQL-generated constraint name.
    op.execute("ALTER TABLE users DROP CONSTRAINT IF EXISTS users_role_check")
    op.create_check_constraint(
        "users_role_check", "users", "role IN ('advisor', 'admin', 'manager')"
    )


def downgrade() -> None:
    # Adding the old check fails transactionally while manager accounts exist.
    # Account owners must resolve those accounts before rolling back.
    op.drop_constraint("users_role_check", "users", type_="check")
    op.create_check_constraint("users_role_check", "users", "role IN ('advisor', 'admin')")
