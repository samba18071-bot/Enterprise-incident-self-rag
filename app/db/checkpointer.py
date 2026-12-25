"""Pluggable LangGraph checkpointer context manager (SQLite default, opt-in Postgres).

Local single-instance deployments use `AsyncSqliteSaver` with zero external services.
Multi-replica deployments set `CHECKPOINT_BACKEND=postgres` and `POSTGRES_URL=...`
(install optional extra: `pip install ".[scale]"`).
"""

import importlib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import Settings


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[Any]:
    """Yield the active LangGraph async checkpointer matching `settings`."""
    backend = settings.active_checkpointer()
    if backend == "postgres":
        if not settings.postgres_url.strip():
            raise ValueError(
                "CHECKPOINT_BACKEND=postgres requires POSTGRES_URL to be set."
            )
        try:
            pg_mod = importlib.import_module("langgraph.checkpoint.postgres.aio")
            postgres_saver_cls = pg_mod.AsyncPostgresSaver
        except ImportError as exc:
            raise RuntimeError(
                "Postgres checkpointer requires optional dependencies. "
                "Install with: pip install '.[scale]'"
            ) from exc

        async with postgres_saver_cls.from_conn_string(settings.postgres_url) as saver:
            await saver.setup()
            yield saver
        return

    settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.sqlite_db_path)) as saver:
        yield saver
