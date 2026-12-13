"""Add token usage to execution metrics

Revision ID: 20261212_1310
Revises: 20261212_1300
Create Date: 2026-12-12

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "20261212_1310"
down_revision: Union[str, None] = "20261212_1300"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "execution_metrics",
        sa.Column("input_tokens", sa.Integer(), nullable=True),
    )
    op.add_column(
        "execution_metrics",
        sa.Column("output_tokens", sa.Integer(), nullable=True),
    )
    op.add_column(
        "execution_metrics",
        sa.Column("total_tokens", sa.Integer(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("execution_metrics", "total_tokens")
    op.drop_column("execution_metrics", "output_tokens")
    op.drop_column("execution_metrics", "input_tokens")
