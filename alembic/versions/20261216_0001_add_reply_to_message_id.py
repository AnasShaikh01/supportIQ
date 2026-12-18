"""Add reply_to_message_id and unique constraint on messages

Revision ID: 20261216_0001
Revises:
Create Date: 2026-12-16 21:50:00.000000
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# Initial Alembic revision for SupportIQ schema evolution
revision: str = "20261216_0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "messages" not in inspector.get_table_names():
        raise RuntimeError(
            "Required table 'messages' does not exist. Initialize base schema before running this migration."
        )

    existing_columns = {col["name"] for col in inspector.get_columns("messages")}
    if "reply_to_message_id" not in existing_columns:
        op.add_column(
            "messages",
            sa.Column("reply_to_message_id", sa.Integer(), nullable=True),
        )

    existing_fks = {fk["name"] for fk in inspector.get_foreign_keys("messages")}
    if "fk_messages_reply_to_message_id" not in existing_fks:
        op.create_foreign_key(
            "fk_messages_reply_to_message_id",
            "messages",
            "messages",
            ["reply_to_message_id"],
            ["id"],
            ondelete="SET NULL",
        )

    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("messages")}
    if "uq_messages_reply_to_message_id" not in existing_uqs:
        op.create_unique_constraint(
            "uq_messages_reply_to_message_id",
            "messages",
            ["reply_to_message_id"],
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "messages" not in inspector.get_table_names():
        return

    existing_uqs = {uq["name"] for uq in inspector.get_unique_constraints("messages")}
    if "uq_messages_reply_to_message_id" in existing_uqs:
        op.drop_constraint("uq_messages_reply_to_message_id", "messages", type_="unique")

    existing_fks = {fk["name"] for fk in inspector.get_foreign_keys("messages")}
    if "fk_messages_reply_to_message_id" in existing_fks:
        op.drop_constraint("fk_messages_reply_to_message_id", "messages", type_="foreignkey")

    existing_columns = {col["name"] for col in inspector.get_columns("messages")}
    if "reply_to_message_id" in existing_columns:
        op.drop_column("messages", "reply_to_message_id")