"""VeriSQL 5-Stage Pipeline:
  1. ML Intent & Security Gate + Clarification Decision Gate
  2. Semantic Schema Linking (Schema RAG + Snowflake FK closure)
  3. SQL Generation + Bounded Self-Repair
  4. AST + Business-Rule + Query-Plan + Result Semantic Verification
  5. Plain-English Answer Synthesis
"""
from __future__ import annotations

import json
import sqlite3
import time

import psycopg
from pydantic import BaseModel

from backend.clarification import ClarificationRequest, Decision, SessionMemory, decide
from backend.config import Settings, get_settings
from backend.execution import dry_run_explain, resolve_db_backend, run_sql  # noqa: F401
from backend.llm.factory import get_provider
from backend.llm.provider import LLMError, LLMProvider
from backend.prompts import answer_synthesis_system_prompt
from backend.repair import RepairFailed, RepairOutcome, execute_with_repair, propose_sql
from backend.schemas import FinalAnswer, PipelineTrace, SQLGeneration, TraceStep
from backend.validator import ValidationError, validate_and_prepare
from ml.schema_linker import get_schema_linker
from ml.verifier import verify_query

NotSelectError = ValidationError

PREVIEW_ROWS = 20


def generate_sql(question: str, provider: LLMProvider, settings: Settings | None = None) -> SQLGeneration:
    """Generate + validate, with no execution and no repair. Raises ValidationError if unsafe."""
    settings = settings or get_settings()
    result = propose_sql(question, provider)
    safe_sql = validate_and_prepare(result.sql, max_rows=settings.max_rows)
    return result.model_copy(update={"sql": safe_sql})


def synthesize_answer(
    question: str,
    sql: str,
    rows: list[dict],
    provider: LLMProvider,
    max_rows: int | None = None,
) -> str:
    system = answer_synthesis_system_prompt()
    preview = json.dumps(rows[:PREVIEW_ROWS], default=str)
    lines = [f"Question: {question}", f"Row count: {len(rows)}"]
    if max_rows is not None and len(rows) >= max_rows:
        lines.append(f"The result was truncated at the {max_rows}-row cap; more rows may exist.")
    if len(rows) > PREVIEW_ROWS:
        lines.append(f"Showing the first {PREVIEW_ROWS} of {len(rows)} rows.")
    lines.append(f"Rows (JSON): {preview}")
    return provider.generate_text(system, "\n".join(lines)).strip()


def fallback_answer(rows: list[dict]) -> str:
    if not rows:
        return "The query ran successfully but returned no rows."
    if len(rows) == 1 and len(rows[0]) == 1:
        return f"The result is {next(iter(rows[0].values()))}."
    return f"The query returned {len(rows)} row(s); see the table below."


def _build_final(
    question: str,
    outcome: RepairOutcome,
    provider: LLMProvider,
    settings: Settings,
    assumptions: list[str],
    clarification_involved: bool,
    verification: dict | None = None,
) -> FinalAnswer:
    rows = outcome.rows
    try:
        text = synthesize_answer(question, outcome.generation.sql, rows, provider, settings.max_rows)
    except LLMError:
        text = fallback_answer(rows)
    return FinalAnswer(
        answer=text or fallback_answer(rows),
        sql=outcome.generation.sql,
        rows_preview=rows[:PREVIEW_ROWS],
        assumptions=assumptions,
        clarification_involved=clarification_involved,
        row_count=len(rows),
        truncated=len(rows) >= settings.max_rows,
        repairs=outcome.repairs,
        verification=verification,
    )


def _generate_and_run(
    question: str,
    provider: LLMProvider,
    settings: Settings,
    schema_context: str | None = None,
) -> RepairOutcome:
    first = propose_sql(question, provider, schema_context=schema_context)
    return execute_with_repair(question, first, provider, settings, schema_context=schema_context)


def answer_question(
    question: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
) -> FinalAnswer:
    """Baseline path with no clarification gate. Raises on failure."""
    settings = settings or get_settings()
    provider = provider or get_provider(settings)
    outcome = _generate_and_run(question, provider, settings)
    dry_ok, dry_detail = dry_run_explain(outcome.generation.sql, settings)
    report = verify_query(
        question,
        outcome.generation.sql,
        max_rows=settings.max_rows,
        rows=outcome.rows,
        truncated=len(outcome.rows) >= settings.max_rows,
        repairs_used=len(outcome.repairs),
        dry_run_ok=dry_ok,
        dry_run_detail=dry_detail,
    )
    return _build_final(
        question,
        outcome,
        provider,
        settings,
        list(outcome.generation.assumptions),
        clarification_involved=False,
        verification=report.model_dump(),
    )


class AskResult(BaseModel):
    kind: str  # "answer" | "clarify" | "refuse" | "error"
    answer: FinalAnswer | None = None
    clarification: ClarificationRequest | None = None
    refusal_reason: str = ""
    error_message: str = ""
    trace: PipelineTrace | None = None


BLOCKED_REASON = "The query that was generated for this request was blocked by the safety checks, so nothing was run."


def _failure_result(exc: Exception, trace: PipelineTrace | None = None) -> AskResult:
    if isinstance(exc, ValidationError):
        if trace:
            trace.steps.append(TraceStep(stage="AST Safety Validator", status="refuse", detail=str(exc)))
        return AskResult(kind="refuse", refusal_reason=BLOCKED_REASON, trace=trace)
    if isinstance(exc, RepairFailed):
        if trace:
            trace.steps.append(TraceStep(stage="Self-Repair Engine", status="error", detail=str(exc)))
        return AskResult(
            kind="error",
            error_message=(
                "I couldn't produce a query that runs against this data, even after retrying. "
                "Try rephrasing the question."
            ),
            trace=trace,
        )
    if isinstance(exc, LLMError):
        if trace:
            trace.steps.append(TraceStep(stage="LLM Provider", status="error", detail=str(exc)))
        return AskResult(kind="error", error_message=f"The language model is unavailable right now: {exc}", trace=trace)
    if isinstance(exc, (psycopg.Error, sqlite3.Error)):
        if trace:
            trace.steps.append(TraceStep(stage="Read-Only DB Execution", status="error", detail=str(exc)))
        return AskResult(kind="error", error_message="The database rejected the query.", trace=trace)
    raise exc


_EXPECTED_FAILURES = (ValidationError, RepairFailed, LLMError, psycopg.Error, sqlite3.Error)


def ask(
    question: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
    memory: SessionMemory | None = None,
) -> AskResult:
    t_start = time.monotonic()
    settings = settings or get_settings()
    provider = provider or get_provider(settings)
    memory = memory or SessionMemory()
    trace = PipelineTrace(
        db_backend=resolve_db_backend(settings),
        llm_provider=getattr(provider, "name", "custom"),
    )

    try:
        t0 = time.monotonic()
        decision = decide(question, provider, memory)
        trace.intent = decision.ml_prediction
        intent_cat = (decision.ml_prediction or {}).get("category", decision.kind)
        intent_conf = (decision.ml_prediction or {}).get("confidence", 1.0)
        trace.steps.append(
            TraceStep(
                stage="ML Intent & Clarification Gate",
                status="refuse" if decision.kind == "refuse" else ("clarify" if decision.kind == "clarify" else "pass"),
                duration_ms=round((time.monotonic() - t0) * 1000, 1),
                detail=f"ML predicted '{intent_cat}' ({intent_conf:.0%}); gate decided '{decision.kind}'.",
            )
        )
        res = _act_on_decision(question, decision, provider, settings, trace=trace)
        if res.trace:
            res.trace.total_duration_ms = round((time.monotonic() - t_start) * 1000, 1)
        return res
    except _EXPECTED_FAILURES as e:
        trace.total_duration_ms = round((time.monotonic() - t_start) * 1000, 1)
        return _failure_result(e, trace)


def continue_after_clarification(
    original_question: str,
    ambiguity_type: str,
    user_choice: str,
    provider: LLMProvider | None = None,
    settings: Settings | None = None,
    memory: SessionMemory | None = None,
) -> AskResult:
    from backend.clarification import resolve_with_answer

    t_start = time.monotonic()
    settings = settings or get_settings()
    provider = provider or get_provider(settings)
    memory = memory or SessionMemory()
    memory.rounds_this_question += 1

    resolved = resolve_with_answer(original_question, ambiguity_type, user_choice, memory)
    trace = PipelineTrace(
        db_backend=resolve_db_backend(settings),
        llm_provider=getattr(provider, "name", "custom"),
        steps=[
            TraceStep(
                stage="Clarification Resolved",
                status="pass",
                duration_ms=0.5,
                detail=f"Merged user choice: {ambiguity_type} = '{user_choice}'.",
            )
        ],
    )
    decision = Decision(kind="proceed", resolved_question=resolved)
    try:
        res = _act_on_decision(resolved, decision, provider, settings, clarification_involved=True, trace=trace)
        if res.trace:
            res.trace.total_duration_ms = round((time.monotonic() - t_start) * 1000, 1)
        return res
    except _EXPECTED_FAILURES as e:
        trace.total_duration_ms = round((time.monotonic() - t_start) * 1000, 1)
        return _failure_result(e, trace)


def _act_on_decision(
    question: str,
    decision: Decision,
    provider: LLMProvider,
    settings: Settings,
    clarification_involved: bool = False,
    trace: PipelineTrace | None = None,
) -> AskResult:
    if decision.kind == "refuse":
        return AskResult(kind="refuse", refusal_reason=decision.refusal_reason, trace=trace)
    if decision.kind == "clarify":
        return AskResult(kind="clarify", clarification=decision.clarification, trace=trace)

    # Stage 2: Semantic Schema Linking
    t_link = time.monotonic()
    linked = get_schema_linker().link(decision.resolved_question)
    if trace:
        trace.linked_schema = {
            "selected_tables": linked.selected_tables,
            "bridge_tables": linked.bridge_tables,
            "table_scores": [m.model_dump() for m in linked.table_scores],
            "total_tables": linked.total_tables,
            "token_savings_pct": linked.token_savings_pct,
        }
        trace.steps.append(
            TraceStep(
                stage="Semantic Schema Linker",
                status="pass",
                duration_ms=round((time.monotonic() - t_link) * 1000, 1),
                detail=f"Linked {len(linked.selected_tables)}/{linked.total_tables} tables ({linked.token_savings_pct}% prompt token reduction).",
            )
        )

    # Stage 3: SQL Generation + Bounded Self-Repair
    t_gen = time.monotonic()
    schema_ctx = linked.compact_context if linked.selected_tables else None
    outcome = _generate_and_run(decision.resolved_question, provider, settings, schema_context=schema_ctx)
    if trace:
        trace.steps.append(
            TraceStep(
                stage="SQL Generation & Self-Repair",
                status="repaired" if outcome.repairs else "pass",
                duration_ms=round((time.monotonic() - t_gen) * 1000, 1),
                detail=(
                    f"Recovered after {len(outcome.repairs)} repair attempt(s)."
                    if outcome.repairs
                    else f"Generated & executed {len(outcome.rows)} row(s) on first shot."
                ),
            )
        )

    # Stage 4: 5-Layer Semantic Verification & Dry-Run EXPLAIN
    t_ver = time.monotonic()
    dry_ok, dry_detail = dry_run_explain(outcome.generation.sql, settings)
    report = verify_query(
        decision.resolved_question,
        outcome.generation.sql,
        max_rows=settings.max_rows,
        rows=outcome.rows,
        truncated=len(outcome.rows) >= settings.max_rows,
        repairs_used=len(outcome.repairs),
        dry_run_ok=dry_ok,
        dry_run_detail=dry_detail,
    )
    if trace:
        trace.steps.append(
            TraceStep(
                stage="Semantic SQL Verifier",
                status="warn" if report.warnings else "pass",
                duration_ms=round((time.monotonic() - t_ver) * 1000, 1),
                detail=f"Trust Score {report.trust_score}/100 ({report.verdict}).",
            )
        )

    assumptions = list(outcome.generation.assumptions)
    if decision.kind == "assume" and decision.labeled_assumption:
        assumptions.append(decision.labeled_assumption)

    # Stage 5: Answer Synthesis
    t_syn = time.monotonic()
    final = _build_final(
        question,
        outcome,
        provider,
        settings,
        assumptions,
        clarification_involved=clarification_involved or decision.kind == "assume",
        verification=report.model_dump(),
    )
    if trace:
        trace.steps.append(
            TraceStep(
                stage="Answer Synthesis",
                status="pass",
                duration_ms=round((time.monotonic() - t_syn) * 1000, 1),
                detail=f"Synthesized plain-English answer ({final.row_count} row(s)).",
            )
        )
    return AskResult(kind="answer", answer=final, trace=trace)
