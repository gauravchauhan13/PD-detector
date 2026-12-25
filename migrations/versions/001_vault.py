import sqlalchemy as sa
from alembic import op

revision = "001"
down_revision = None


def upgrade():
    op.create_table("vaults", sa.Column("owner", sa.String(64), primary_key=True))
    op.create_table(
        "entries",
        sa.Column("owner", sa.String(64), primary_key=True),
        sa.Column("key", sa.String(36), primary_key=True),
        sa.Column("payload", sa.JSON(), nullable=False),
    )


def downgrade():
    op.drop_table("entries")
    op.drop_table("vaults")
