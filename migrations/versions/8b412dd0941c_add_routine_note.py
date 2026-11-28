"""Add routine notes to saved check-ins."""

from alembic import op
import sqlalchemy as sa

revision = "8b412dd0941c"
down_revision = "552623e98e95"
branch_labels = None
depends_on = None


def upgrade():
    # The development server may already have created this table.
    if not sa.inspect(op.get_bind()).has_table("routine_note"):
        op.create_table(
            "routine_note",
            sa.Column("analysis_id", sa.String(36), nullable=False),
            sa.Column("text", sa.String(500), nullable=False),
            sa.ForeignKeyConstraint(["analysis_id"], ["analysis.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("analysis_id"),
        )


def downgrade():
    op.drop_table("routine_note")
