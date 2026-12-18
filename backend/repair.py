"""Phase 6: bounded self-repair.

propose SQL -> validate (Phase 4) -> execute (read-only role). If that fails with a *mechanical*
error (hallucinated column/table, syntax error, a DB data/type error, a timeout), feed the exact
error back to the model and try again, at most `settings.max_repairs` times. Every repaired query
goes through the full validator again -- repair never weakens a check.
"""
from __future__ import annotations

import sqlite3

import psycopg
from psycopg import errors as pgerr

from backend.config import Settings
from backend.execution import run_sql
from backend.llm.provider import LLMProvider
from backend.prompts import sql_generation_system_prompt, sql_repair_system_prompt
from backend.schemas import RepairAttempt, SQLGeneration
from backend.validator import SUSPICIOUS_COLUMN_SUBSTRINGS, ValidationError, validate_and_prepare

_REPAIRABLE_VALIDATION_PREFIXES = (
    "SQL failed to parse",
    "unknown or unresolvable column",
    "unknown table",
)
_MAX_ERROR_CHARS = 600


class RepairFailed(RuntimeError):
    """Every repair attempt failed. `attempts` holds each failed query and its error."""

    def __init__(self, attempts: list[RepairAttempt]):
        self.attempts = attempts
        last = attempts[-1].error if attempts else "unknown error"
        super().__init__(f"Could not produce a working query after {len(attempts)} attempt(s): {last}")


class RepairOutcome:
    """A query that ran: the final (validated) generation, its rows, and the failures on the way."""

    def __init__(self, generation: SQLGeneration, rows: list[dict], repairs: list[RepairAttempt]):
        self.generation = generation
        self.rows = rows
        self.repairs = repairs


def is_repairable_validation_error(exc: ValidationError, sql: str = "") -> bool:
    if not str(exc).startswith(_REPAIRABLE_VALIDATION_PREFIXES):
        return False
    lowered = sql.lower()
    return not any(bad in lowered for bad in SUSPICIOUS_COLUMN_SUBSTRINGS)


def is_repairable_db_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.Error):
        msg = str(exc).lower()
        if "not authorized" in msg or "readonly" in msg:
            return False
        return isinstance(exc, (sqlite3.OperationalError, sqlite3.DataError))
    if isinstance(exc, pgerr.InsufficientPrivilege):
        return False
    if isinstance(exc, pgerr.QueryCanceled):
        return True
    if isinstance(exc, psycopg.OperationalError):
        return False
    return isinstance(exc, (psycopg.ProgrammingError, psycopg.DataError))


def describe_db_error(exc: Exception) -> str:
    diag = getattr(exc, "diag", None)
    primary = getattr(diag, "message_primary", None) or str(exc)
    hint = getattr(diag, "message_hint", None)
    text = f"{type(exc).__name__}: {primary}" + (f" (hint: {hint})" if hint else "")
    return text[:_MAX_ERROR_CHARS]


def propose_sql(question: str, provider: LLMProvider, schema_context: str | None = None) -> SQLGeneration:
    """First-shot generation. Returns the model's SQL UNVALIDATED -- callers must validate it."""
    return provider.generate_structured(
        sql_generation_system_prompt(schema_context), f"Question: {question}", SQLGeneration
    )


def repair_sql(
    question: str,
    attempts: list[RepairAttempt],
    provider: LLMProvider,
    schema_context: str | None = None,
) -> SQLGeneration:
    history = "\n\n".join(
        f"Attempt {i} ({a.stage} error)\nSQL:\n{a.sql}\nError:\n{a.error}"
        for i, a in enumerate(attempts, 1)
    )
    user = f"Question: {question}\n\nFailed attempts, oldest first:\n{history}\n\nReturn a corrected query."
    return provider.generate_structured(sql_repair_system_prompt(schema_context), user, SQLGeneration)


def execute_with_repair(
    question: str,
    first: SQLGeneration,
    provider: LLMProvider,
    settings: Settings,
    schema_context: str | None = None,
) -> RepairOutcome:
    """Validate + run `first`; on a repairable failure ask the model to fix it."""
    candidate = first
    attempts: list[RepairAttempt] = []

    while True:
        try:
            safe_sql = validate_and_prepare(candidate.sql, max_rows=settings.max_rows)
        except ValidationError as e:
            if not is_repairable_validation_error(e, candidate.sql):
                raise
            attempt = RepairAttempt(sql=candidate.sql, error=str(e)[:_MAX_ERROR_CHARS], stage="validation")
        else:
            try:
                rows = run_sql(safe_sql, settings)
            except (psycopg.Error, sqlite3.Error) as e:
                if not is_repairable_db_error(e):
                    raise
                attempt = RepairAttempt(sql=safe_sql, error=describe_db_error(e), stage="execution")
            else:
                return RepairOutcome(candidate.model_copy(update={"sql": safe_sql}), rows, attempts)

        attempts.append(attempt)
        if len(attempts) > settings.max_repairs:
            raise RepairFailed(attempts)

        candidate = repair_sql(question, attempts, provider, schema_context=schema_context)
        if any(_same_sql(candidate.sql, a.sql) for a in attempts):
            raise RepairFailed(attempts)


def _same_sql(a: str, b: str) -> bool:
    return " ".join(a.split()).rstrip(";").lower() == " ".join(b.split()).rstrip(";").lower()


__all__ = [
    "RepairAttempt", "RepairFailed", "RepairOutcome", "describe_db_error",
    "execute_with_repair", "is_repairable_db_error", "is_repairable_validation_error",
    "propose_sql", "repair_sql",
]
