"""Per-cutoff risk trajectory published by the ML batch job."""
import sqlalchemy as sa
from alembic import op

revision = '7e8f90123456'
down_revision = '6f7a8b9c0d1e'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('ml_risk_trajectory',
        sa.Column('code_module', sa.String(8), primary_key=True, nullable=False),
        sa.Column('code_presentation', sa.String(8), primary_key=True, nullable=False),
        sa.Column('student_key', sa.String(16), primary_key=True, nullable=False),
        sa.Column('cutoff_day', sa.Integer(), primary_key=True, autoincrement=False, nullable=False),
        sa.Column('risk_score', sa.Float()),
        sa.Column('threshold', sa.Float()),
        sa.Column('status', sa.String(24), nullable=False),
        sa.Column('model_version', sa.String(128), nullable=False),
        sa.Column('scored_at', sa.DateTime(timezone=True), nullable=False),
    )


def downgrade():
    op.drop_table('ml_risk_trajectory')
