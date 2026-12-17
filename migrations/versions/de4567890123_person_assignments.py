"""Store person pseudonyms and the assignment limit."""
import sqlalchemy as sa
from alembic import op

revision = "de4567890123"
down_revision = "cd3456789012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("student_person", sa.Column("student_key", sa.String(16), primary_key=True),
                    sa.Column("person_key", sa.String(16), nullable=False))
    op.create_index("ix_student_person_person_key", "student_person", ["person_key"])
    op.create_table("assignment_settings", sa.Column("id", sa.Integer, primary_key=True),
                    sa.Column("max_students_per_advisor", sa.Integer, nullable=False),
                    sa.CheckConstraint("id = 1"),
                    sa.CheckConstraint("max_students_per_advisor BETWEEN 1 AND 1000"))
    op.execute("INSERT INTO assignment_settings (id, max_students_per_advisor) VALUES (1, 300)")
    if op.get_bind().dialect.name == "postgresql":
        # Mirror explicit application grants from the existing assignment table.
        op.execute("""DO $$ DECLARE grant_row record; BEGIN
          FOR grant_row IN SELECT grantee, privilege_type FROM information_schema.role_table_grants
            WHERE table_schema = current_schema() AND table_name = 'advisor_assignments'
              AND privilege_type IN ('SELECT', 'INSERT', 'UPDATE', 'DELETE')
          LOOP
            EXECUTE format('GRANT %s ON student_person, assignment_settings TO %s',
                           grant_row.privilege_type,
                           CASE WHEN grant_row.grantee = 'PUBLIC' THEN 'PUBLIC'
                                ELSE quote_ident(grant_row.grantee) END);
          END LOOP;
        END $$""")


def downgrade() -> None:
    op.drop_table("assignment_settings")
    op.drop_index("ix_student_person_person_key", table_name="student_person")
    op.drop_table("student_person")
