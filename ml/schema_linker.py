"""Semantic Schema Linker (Schema RAG + Star/Snowflake FK Graph Closure).

Instead of dumping all 18 warehouse tables into every prompt (which wastes ~4k tokens and
caused TPM rate-limit failures in earlier eval runs), this module retrieves the top-k most
relevant tables using TF-IDF cosine similarity + domain keyword matching, then expands
along the warehouse's foreign-key graph so snowflake join bridges (e.g.
dim_customer -> dim_geography -> dim_region) are never broken.
"""
from __future__ import annotations

import re
from collections import deque
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

# Undirected join edges in the `dw` star/snowflake warehouse
_FK_GRAPH: dict[str, set[str]] = {
    "fact_sales": {"dim_date", "dim_customer", "dim_product", "dim_channel", "dim_order_status", "dim_currency"},
    "fact_payments": {"dim_date", "dim_customer", "dim_payment_method", "dim_currency"},
    "fact_refunds": {"dim_date", "dim_customer", "dim_currency"},
    "fact_subscriptions": {"dim_date", "dim_customer", "dim_plan"},
    "fact_mrr_monthly": {"dim_date", "dim_customer", "dim_plan"},
    "dim_customer": {"dim_geography", "dim_date", "fact_sales", "fact_payments", "fact_refunds", "fact_subscriptions", "fact_mrr_monthly"},
    "dim_geography": {"dim_customer", "dim_region"},
    "dim_region": {"dim_geography"},
    "dim_product": {"dim_subcategory", "dim_brand", "fact_sales"},
    "dim_subcategory": {"dim_product", "dim_category"},
    "dim_category": {"dim_subcategory"},
    "dim_brand": {"dim_product"},
    "dim_date": {"fact_sales", "fact_payments", "fact_refunds", "fact_subscriptions", "fact_mrr_monthly", "dim_customer"},
    "dim_channel": {"fact_sales"},
    "dim_currency": {"fact_sales", "fact_payments", "fact_refunds"},
    "dim_order_status": {"fact_sales"},
    "dim_payment_method": {"fact_payments"},
    "dim_plan": {"fact_subscriptions", "fact_mrr_monthly"},
}

# Explicit snowflake bridge chains: if outer dim is selected, pull its path toward the core dim
_BRIDGE_CHAINS: dict[str, list[str]] = {
    "dim_region": ["dim_geography", "dim_customer"],
    "dim_geography": ["dim_customer"],
    "dim_category": ["dim_subcategory", "dim_product"],
    "dim_subcategory": ["dim_product"],
    "dim_brand": ["dim_product"],
}


class TableMatch(BaseModel):
    table: str
    score: float
    reason: str = "semantic"


class LinkedSchema(BaseModel):
    selected_tables: list[str]
    bridge_tables: list[str] = Field(default_factory=list)
    table_scores: list[TableMatch] = Field(default_factory=list)
    total_tables: int = 18
    token_savings_pct: float = 0.0
    compact_context: str = ""


@lru_cache
def _load_docs() -> dict:
    return yaml.safe_load((CONFIG_DIR / "schema_docs.yaml").read_text(encoding="utf-8"))


def _shortest_path(start: str, target: str) -> list[str]:
    if start == target:
        return [start]
    q: deque[list[str]] = deque([[start]])
    seen = {start}
    while q:
        path = q.popleft()
        cur = path[-1]
        for nxt in _FK_GRAPH.get(cur, ()):
            if nxt == target:
                return path + [nxt]
            if nxt not in seen:
                seen.add(nxt)
                q.append(path + [nxt])
    return []


class SchemaLinker:
    """Retrieves relevant `dw` tables and closes snowflake FK join paths."""

    def __init__(self) -> None:
        docs = _load_docs()
        self._schema = docs["schema"]
        self._tables: dict[str, dict] = docs["tables"]
        self._table_names = list(self._tables.keys())

        corpus = []
        for tname, spec in self._tables.items():
            cols_text = " ".join(
                f"{col} {meta.get('description', '')} {' '.join(map(str, meta.get('sample', [])))}"
                for col, meta in spec["columns"].items()
            )
            gotchas = " ".join(spec.get("gotchas", []))
            doc_str = f"{tname.replace('_', ' ')} {tname} {spec.get('description', '')} {spec.get('grain', '')} {cols_text} {gotchas}"
            corpus.append(doc_str)

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self._matrix = self._vectorizer.fit_transform(corpus)
        self._full_context_chars = len(self._render_tables(self._table_names))

    def _render_tables(self, table_names: list[str]) -> str:
        lines = [f"schema: {self._schema}"]
        for table in table_names:
            spec = self._tables[table]
            cols = ", ".join(spec["columns"].keys())
            lines.append(f"- {table} ({spec.get('kind', 'table')}): {cols}")
            for g in spec.get("gotchas", []):
                lines.append(f"    ! {g}")
        return "\n".join(lines)

    def link(self, question: str, top_k: int = 5) -> LinkedSchema:
        q_vec = self._vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self._matrix)[0]

        ql = question.lower()
        scored: list[tuple[str, float]] = []
        for idx, tname in enumerate(self._table_names):
            score = float(sims[idx])
            # Light lexical boost for direct domain mentions
            stem = tname.replace("dim_", "").replace("fact_", "").replace("_", " ")
            if stem in ql or tname in ql:
                score += 0.35
            if "revenue" in ql or "sales" in ql or "order" in ql or "aov" in ql:
                if tname in {"fact_sales", "dim_order_status", "dim_customer"}:
                    score += 0.18
            if "refund" in ql and tname in {"fact_refunds", "dim_customer"}:
                score += 0.22
            if "payment" in ql or "cash" in ql or "card" in ql:
                if tname in {"fact_payments", "dim_payment_method"}:
                    score += 0.22
            if "mrr" in ql or "subscrib" in ql or "plan" in ql or "churn" in ql:
                if tname in {"fact_subscriptions", "fact_mrr_monthly", "dim_plan"}:
                    score += 0.22
            if re.search(r"\b(last|this|month|week|year|day|date|recent|signed up)\b", ql) and tname == "dim_date":
                score += 0.25
            scored.append((tname, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        primary = [t for t, s in scored[:top_k] if s > 0.05] or [t for t, _ in scored[:3]]
        score_lookup = dict(scored)

        selected_set = set(primary)
        bridges: set[str] = set()

        # Close snowflake outer->inner bridge chains
        for t in list(selected_set):
            for bridge in _BRIDGE_CHAINS.get(t, []):
                if bridge not in selected_set:
                    bridges.add(bridge)
                    selected_set.add(bridge)

        # Connect selected facts to selected dimensions via shortest FK path
        for a in list(selected_set):
            for b in list(selected_set):
                if a != b:
                    path = _shortest_path(a, b)
                    if 2 < len(path) <= 4:
                        for mid in path[1:-1]:
                            if mid not in selected_set:
                                bridges.add(mid)
                                selected_set.add(mid)

        # Always keep dim_customer if any fact is present (exclude_test_accounts rule)
        if any(t.startswith("fact_") for t in selected_set) and "dim_customer" not in selected_set:
            bridges.add("dim_customer")
            selected_set.add("dim_customer")

        ordered = [t for t, _ in scored if t in selected_set]
        matches = [
            TableMatch(
                table=t,
                score=round(min(score_lookup.get(t, 0.0), 1.0), 3),
                reason="fk_bridge" if t in bridges else "semantic",
            )
            for t in ordered
        ]

        ctx = self._render_tables(ordered)
        savings = max(0.0, round((1.0 - len(ctx) / max(self._full_context_chars, 1)) * 100.0, 1))
        return LinkedSchema(
            selected_tables=ordered,
            bridge_tables=sorted(bridges),
            table_scores=matches,
            total_tables=len(self._table_names),
            token_savings_pct=savings,
            compact_context=ctx,
        )


@lru_cache
def get_schema_linker() -> SchemaLinker:
    return SchemaLinker()
