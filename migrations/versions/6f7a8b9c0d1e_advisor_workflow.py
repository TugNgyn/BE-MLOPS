"""Advisor assignments, interventions and prediction assessments."""
import sqlalchemy as sa
from alembic import op

revision = '6f7a8b9c0d1e'
down_revision = '6d7e8f901234'
branch_labels = None
depends_on = None


def _profile(primary_key=False):
    return [
        sa.Column('code_module', sa.String(8), primary_key=primary_key, nullable=False),
        sa.Column('code_presentation', sa.String(8), primary_key=primary_key, nullable=False),
        sa.Column('student_key', sa.String(16), primary_key=primary_key, nullable=False),
    ]


def _user(name):
    return sa.Column(name, sa.BigInteger(), sa.ForeignKey('users.user_id'), nullable=False)


def _time(name):
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False)


def upgrade():
    op.create_table('advisor_assignments', *_profile(primary_key=True),
        _user('advisor_id'), _user('assigned_by'), _time('assigned_at'))
    op.create_index('ix_assignments_advisor', 'advisor_assignments', ['advisor_id'])

    op.create_table('interventions',
        sa.Column('intervention_id', sa.BigInteger(), primary_key=True, autoincrement=True),
        *_profile(), _user('advisor_id'),
        sa.Column('channel', sa.String(16), nullable=False),
        sa.Column('note', sa.Text()),
        sa.Column('status', sa.String(16), nullable=False),
        sa.Column('outcome', sa.Text()),
        sa.Column('follow_up_date', sa.Date()),
        sa.Column('contacted_at', sa.DateTime(timezone=True)),
        _time('status_changed_at'),
        _time('created_at'), _time('updated_at'),
        sa.CheckConstraint("channel IN ('email', 'phone', 'in_person', 'online_meeting', 'other')"),
        sa.CheckConstraint("status IN ('planned', 'contacted', 'no_response', 'closed')"),
    )
    op.create_index('ix_interventions_profile', 'interventions',
                    ['code_module', 'code_presentation', 'student_key', 'created_at'])
    op.create_index('ix_interventions_follow_up', 'interventions', ['advisor_id', 'follow_up_date'])

    op.create_table('prediction_assessments',
        sa.Column('assessment_id', sa.BigInteger(), primary_key=True, autoincrement=True),
        *_profile(), _user('advisor_id'),
        sa.Column('verdict', sa.String(8), nullable=False),
        sa.Column('reason', sa.Text()),
        sa.Column('prediction_run_id', sa.String(128), nullable=False),
        sa.Column('model_version', sa.String(128), nullable=False),
        sa.Column('risk_score', sa.Float()),
        sa.Column('threshold', sa.Float()),
        _time('created_at'),
        sa.CheckConstraint("verdict IN ('agree', 'disagree')"),
    )
    op.create_index('ix_assessments_profile', 'prediction_assessments',
                    ['code_module', 'code_presentation', 'student_key', 'created_at'])


def downgrade():
    op.drop_table('prediction_assessments')
    op.drop_table('interventions')
    op.drop_table('advisor_assignments')
