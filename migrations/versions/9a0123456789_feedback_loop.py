"""Feedback loop: reason codes, advisor observations, deferrals, manual flags, outcomes."""
import sqlalchemy as sa
from alembic import op

revision = "9a0123456789"
down_revision = "8f9012345678"
branch_labels = None
depends_on = None

_DISAGREE = "'not_at_risk', 'valid_circumstance', 'data_incomplete', 'already_supported', 'other'"
_OBSERVATIONS = (
    ("needs_support", 8, "'yes', 'no', 'unclear'"),
    ("main_barrier", 24,
     "'work', 'course_difficulty', 'technical', 'motivation', 'health_family', 'other'"),
    ("support_given", 16, "'reminder', 'study_guidance', 'extension', 'referral'"),
)


def _profile(primary_key=False):
    return [
        sa.Column("code_module", sa.String(8), primary_key=primary_key, nullable=False),
        sa.Column("code_presentation", sa.String(8), primary_key=primary_key, nullable=False),
        sa.Column("student_key", sa.String(16), primary_key=primary_key, nullable=False),
    ]


def _prediction():
    return [
        sa.Column("prediction_run_id", sa.String(128), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("risk_score", sa.Float()),
        sa.Column("threshold", sa.Float()),
        sa.Column("prediction_status", sa.String(24), nullable=False),
    ]


def _user(name):
    return sa.Column(name, sa.BigInteger(), sa.ForeignKey("users.user_id"), nullable=False)


def _time(name):
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False)


def upgrade() -> None:
    op.add_column("prediction_assessments", sa.Column("reason_code", sa.String(24)))
    op.create_check_constraint(
        "ck_assessments_reason_code", "prediction_assessments", f"reason_code IN ({_DISAGREE})"
    )
    op.create_check_constraint(
        "ck_assessments_reason_code_verdict", "prediction_assessments",
        "verdict = 'disagree' OR reason_code IS NULL",
    )
    for name, length, values in _OBSERVATIONS:
        op.add_column("interventions", sa.Column(name, sa.String(length)))
        op.create_check_constraint(f"ck_interventions_{name}", "interventions", f"{name} IN ({values})")

    op.create_table("student_deferrals",
        sa.Column("deferral_id", sa.BigInteger(), primary_key=True, autoincrement=True),
        *_profile(), _user("advisor_id"),
        sa.Column("reason_code", sa.String(24), nullable=False),
        *_prediction(), _time("created_at"),
        sa.CheckConstraint("reason_code IN ('overloaded', 'already_supported', 'not_needed')"),
    )
    op.create_index("ix_deferrals_profile", "student_deferrals",
                    ["code_module", "code_presentation", "student_key", "created_at"])

    op.create_table("manual_flags",
        sa.Column("flag_id", sa.BigInteger(), primary_key=True, autoincrement=True),
        *_profile(), _user("advisor_id"), *_prediction(), _time("created_at"),
    )
    op.create_index("uq_manual_flags_run", "manual_flags",
                    ["code_module", "code_presentation", "student_key",
                     "advisor_id", "prediction_run_id"], unique=True)

    op.create_table("student_outcomes",
        *_profile(primary_key=True),
        sa.Column("final_result", sa.String(16), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("simulated", sa.Boolean(), nullable=False),
        *_prediction(), _user("imported_by"), _time("imported_at"),
        sa.CheckConstraint("final_result IN ('Distinction', 'Pass', 'Fail', 'Withdrawn')"),
        sa.CheckConstraint("source IN ('oulad_replay')"),
    )


def downgrade() -> None:
    op.drop_table("student_outcomes")
    op.drop_table("manual_flags")
    op.drop_table("student_deferrals")
    # Dropping a column also drops its check constraints.
    for name, _, _ in _OBSERVATIONS:
        op.drop_column("interventions", name)
    op.drop_column("prediction_assessments", "reason_code")
