import logging
from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import settings

logger = logging.getLogger(__name__)


class PostgresCheckpointManager:
    def __init__(self) -> None:
        self._pool: Optional[ConnectionPool] = None
        self._saver: Optional[PostgresSaver] = None

    @property
    def saver(self) -> Optional[BaseCheckpointSaver]:
        return self._saver

    @property
    def is_initialized(self) -> bool:
        return (
            self._saver is not None
            and self._pool is not None
            and not self._pool.closed
        )

    def startup(
        self,
        db_url: Optional[str] = None,
    ) -> Optional[PostgresSaver]:

        if not settings.GRAPH_CHECKPOINT_ENABLED:
            logger.info(
                "LangGraph PostgreSQL checkpointing is disabled."
            )
            return None

        if self.is_initialized:
            return self._saver

        conn_str = db_url or settings.resolved_checkpoint_db_url

        try:
            self._pool = ConnectionPool(
                conninfo=conn_str,
                min_size=1,
                max_size=3,
                timeout=30,
                max_idle=300,
                max_lifetime=1800,
                check=ConnectionPool.check_connection,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": None,
                    "row_factory": dict_row,
                },
                open=False,
            )

            self._pool.open(wait=True)

            saver = PostgresSaver(self._pool)
            saver.setup()

            self._saver = saver

            logger.info(
                "Initialized LangGraph PostgresSaver "
                "with PostgreSQL connection pool."
            )

            return saver

        except Exception:
            self.shutdown()
            logger.exception(
                "Failed to initialize LangGraph PostgresSaver."
            )
            raise

    def shutdown(self) -> None:
        self._saver = None

        if self._pool is not None:
            try:
                self._pool.close()
                logger.info(
                    "Closed LangGraph checkpoint connection pool."
                )
            except Exception:
                logger.warning(
                    "Error closing checkpoint connection pool.",
                    exc_info=True,
                )
            finally:
                self._pool = None


checkpoint_manager = PostgresCheckpointManager()