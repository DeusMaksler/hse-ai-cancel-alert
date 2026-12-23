"""Create users and prediction history."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None


def upgrade():
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("username", sa.String(64), nullable=False, unique=True),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("is_active", sa.Boolean, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id"), nullable=False),
        sa.Column(
            "input_data", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False
        ),
        sa.Column("cancel_probability", sa.Float, nullable=False),
        sa.Column("risk_level", sa.String(6), nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        sa.Column("thresholds", sa.JSON, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "cancel_probability BETWEEN 0 AND 1", name="valid_probability"
        ),
        sa.CheckConstraint("risk_level IN ('low','medium','high')", name="valid_risk"),
    )
    op.create_index("ix_predictions_owner_id", "predictions", ["user_id", "id"])


def downgrade():
    op.drop_table("predictions")
    op.drop_table("users")
