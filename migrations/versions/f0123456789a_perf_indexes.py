"""Add performance indexes for high-concurrency advisor and admin queries."""
from alembic import op

revision = "f0123456789a"
down_revision = "ef5678901234"
branch_labels = None
depends_on = None

_INDEXES = (
    ("ix_assignments_student", "advisor_assignments", ["student_key"]),
    ("ix_ml_predictions_student", "ml_predictions", ["student_key"]),
    ("ix_ml_predictions_pres_status", "ml_predictions", ["code_presentation", "status", "risk_score"]),
    ("ix_ml_risk_trajectory_student_cutoff", "ml_risk_trajectory", ["student_key", "cutoff_day"]),
    ("ix_interventions_student_key", "interventions", ["student_key"]),
    ("ix_interventions_owner_status_followup", "interventions", ["owner_id", "status", "follow_up_date"]),
    ("ix_work_item_advisor_done", "work_item", ["advisor_id", "done_kind", "done_day"]),
    ("ix_audit_logs_at", "audit_logs", ["at"]),
)


def upgrade() -> None:
    for name, table, columns in _INDEXES:
        op.create_index(name, table, columns)


def downgrade() -> None:
    for name, table, _ in reversed(_INDEXES):
        op.drop_index(name, table_name=table)
