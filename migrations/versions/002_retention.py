"""Start the retention window at migration for existing vault entries."""

import time

import sqlalchemy as sa
from alembic import op

revision = "002"
down_revision = "001"


def upgrade():
    with op.batch_alter_table("entries") as batch:
        batch.add_column(
            sa.Column(
                "saved_at",
                sa.BigInteger(),
                nullable=False,
                server_default=str(int(time.time())),
            )
        )


def downgrade():
    with op.batch_alter_table("entries") as batch:
        batch.drop_column("saved_at")
