"""Runs already-validated SQL on the read-only role (PostgreSQL or embedded SQLite mirror).
Nothing here validates: callers must have passed the SQL through `backend.validator.validate_and_prepare` first."""
from __future__ import annotations

from pathlib import Path

import psycopg
from psycopg.rows import dict_row

from backend.config import Settings
from db.sqlite_warehouse import DEFAULT_SQLITE_PATH, execute_sqlite_readonly, explain_sqlite

ROOT = Path(__file__).resolve().parent.parent


def resolve_db_backend(settings: Settings) -> str:
    if settings.db_backend in ("postgres", "sqlite"):
        return settings.db_backend
    # auto: use Postgres only if credentials exist and port responds quickly
    if settings.postgres_readonly_password:
        try:
            with psycopg.connect(settings.readonly_dsn, connect_timeout=1) as conn:
                conn.execute("SELECT 1")
            return "postgres"
        except psycopg.Error:
            pass
    return "sqlite"


def _sqlite_path(settings: Settings) -> Path:
    p = Path(settings.sqlite_path)
    return p if p.is_absolute() else (ROOT / p if (ROOT / p).parent.exists() else DEFAULT_SQLITE_PATH)


def run_sql(sql: str, settings: Settings) -> list[dict]:
    backend = resolve_db_backend(settings)
    if backend == "postgres":
        with psycopg.connect(settings.readonly_dsn, autocommit=True, row_factory=dict_row) as conn:
            rows = conn.execute(sql).fetchall()
        return rows[: settings.max_rows]
    return execute_sqlite_readonly(sql, db_path=_sqlite_path(settings), max_rows=settings.max_rows)


def dry_run_explain(sql: str, settings: Settings) -> tuple[bool, str]:
    backend = resolve_db_backend(settings)
    if backend == "postgres":
        try:
            with psycopg.connect(settings.readonly_dsn, autocommit=True) as conn:
                plan = conn.execute(f"EXPLAIN {sql}").fetchall()
            return True, "; ".join(r[0] for r in plan[:3])
        except psycopg.Error as e:
            return False, str(e)
    return explain_sqlite(sql, db_path=_sqlite_path(settings))
