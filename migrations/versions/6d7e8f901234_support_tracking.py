"""Advisor support cases and immutable support notes; no changes to ML-owned tables."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = '6d7e8f901234'
down_revision = '5c6d7e8f9012'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table('support_cases',
        sa.Column('code_module', sa.String(8), primary_key=True),
        sa.Column('code_presentation', sa.String(8), primary_key=True),
        sa.Column('student_key', sa.String(16), primary_key=True),
        sa.Column('status', sa.String(24), nullable=False),
        sa.Column('actions', JSONB(), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('updated_by', sa.BigInteger(), sa.ForeignKey('users.user_id'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("status IN ('not_contacted','contacted','following_up','closed')", name='ck_support_case_status'),
    )
    op.create_table('support_entries',
        sa.Column('entry_id', sa.String(36), primary_key=True),
        sa.Column('code_module', sa.String(8), nullable=False),
        sa.Column('code_presentation', sa.String(8), nullable=False),
        sa.Column('student_key', sa.String(16), nullable=False),
        sa.Column('version', sa.Integer(), nullable=False),
        sa.Column('previous_status', sa.String(24), nullable=False),
        sa.Column('status', sa.String(24), nullable=False),
        sa.Column('actions', JSONB(), nullable=False),
        sa.Column('note', sa.Text(), nullable=False),
        sa.Column('actor_id', sa.BigInteger(), sa.ForeignKey('users.user_id'), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
        sa.Column('payload_sha256', sa.String(64), nullable=False),
        sa.ForeignKeyConstraint(['code_module','code_presentation','student_key'], ['support_cases.code_module','support_cases.code_presentation','support_cases.student_key']),
        sa.UniqueConstraint('code_module','code_presentation','student_key','version',name='uq_support_entry_version'),
        sa.CheckConstraint("status IN ('not_contacted','contacted','following_up','closed')", name='ck_support_entry_status'),
    )
    op.create_index('ix_support_entries_profile', 'support_entries', ['code_module','code_presentation','student_key','created_at'])


def downgrade():
    op.drop_table('support_entries')
    op.drop_table('support_cases')
