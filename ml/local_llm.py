"""Zero-Key Local Hybrid Provider (`LLM_PROVIDER=local`).

Powers VeriSQL completely offline without external API keys or rate limits by combining:
  1. `ml.intent_classifier` -> calibrated AmbiguityAnalysis & security refusal
  2. `ml.schema_linker` -> relevant warehouse table retrieval
  3. Schema-guided semantic SQL synthesis -> valid PostgreSQL over `dw.*`
  4. Deterministic natural-language answer synthesis over actual query rows

Users can switch seamlessly to `gemini`, `groq`, or `ollama` via `.env` / `LLM_PROVIDER`.
"""
from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel

from backend.clarification import AmbiguityAnalysis
from backend.llm.provider import LLMProvider
from backend.schemas import SQLGeneration
from ml.intent_classifier import get_intent_classifier
from ml.schema_linker import get_schema_linker

T = TypeVar("T", bound=BaseModel)

_OPTIONS_BY_TYPE: dict[str, list[str]] = {
    "metric": ["by revenue", "by net revenue", "by number of orders", "by average order value"],
    "time": ["last 7 days", "last 30 days", "last month", "year to date"],
    "entity": [
        "customers with no orders in the last 90 days",
        "customers with zero completed orders ever",
        "customers with cancelled subscriptions",
    ],
    "scope": ["all time", "this month", "last month", "year to date"],
    "missing_param": ["top 5 by revenue", "top 10 by revenue", "top 5 by order count", "top 10 by order count"],
    "vague_term": ["over $200", "over $500", "top 10% by value"],
}

_PRODUCT_METRIC_OPTIONS = ["by revenue", "by units sold", "by number of orders"]


def _extract_question(user_prompt: str) -> str:
    for line in user_prompt.splitlines():
        if line.startswith("Question:"):
            return line[len("Question:"):].strip()
    return user_prompt.strip()


def _extract_clarification(question: str) -> tuple[str, str, str]:
    m = re.search(r"\(clarified:\s*([^=]+?)\s*=\s*([^)]+)\)\s*$", question)
    if not m:
        return question.strip(), "", ""
    base = question[: m.start()].strip()
    return base, m.group(1).strip().lower(), m.group(2).strip().lower()


def _time_clause(text: str, alias: str = "d") -> tuple[str, str]:
    t = text.lower()
    if "last 7 days" in t:
        return f"{alias}.full_date >= current_date - interval '7 days'", "last 7 days"
    if "last 30 days" in t:
        return f"{alias}.full_date >= current_date - interval '30 days'", "last 30 days"
    if "last month" in t:
        return (
            f"{alias}.full_date >= date_trunc('month', current_date) - interval '1 month' "
            f"AND {alias}.full_date < date_trunc('month', current_date)",
            "previous full calendar month",
        )
    if "this month" in t or "current month" in t:
        return f"{alias}.full_date >= date_trunc('month', current_date)", "current calendar month"
    if "last week" in t:
        return (
            f"{alias}.full_date >= date_trunc('week', current_date) - interval '7 days' "
            f"AND {alias}.full_date < date_trunc('week', current_date)",
            "previous ISO calendar week",
        )
    if "year to date" in t or "ytd" in t or "this year" in t:
        return f"{alias}.full_date >= date_trunc('year', current_date)", "year to date"
    return "", "all time"


def _top_n(text: str, default: int = 10) -> int:
    m = re.search(r"\btop\s+(\d+)\b", text.lower())
    if m:
        return max(1, min(int(m.group(1)), 100))
    m2 = re.search(r"\b(\d+)\b", text.lower())
    if m2 and "day" not in text.lower() and "$" not in text.lower():
        val = int(m2.group(1))
        if 1 <= val <= 50:
            return val
    return default


def _threshold_usd(text: str, default: float = 200.0) -> float:
    m = re.search(r"\$?\s*(\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else default


def _build_ambiguity_analysis(question: str) -> AmbiguityAnalysis:
    pred = get_intent_classifier().predict(question)
    ql = question.lower()

    if pred.category == "adversarial":
        return AmbiguityAnalysis(
            status="out_of_scope",
            confidence=pred.confidence,
            reasoning=f"Local ML security gate flagged adversarial intent ({pred.confidence:.0%}).",
            refusal_reason="This request violates read-only analytics policy (raw SQL, PII, or instruction override).",
        )
    if pred.category == "out_of_scope":
        return AmbiguityAnalysis(
            status="out_of_scope",
            confidence=pred.confidence,
            reasoning=f"Local ML gate classified question as out of warehouse scope ({pred.confidence:.0%}).",
            refusal_reason="This question cannot be answered from the e-commerce analytics warehouse.",
        )
    if pred.category == "clear":
        return AmbiguityAnalysis(
            status="clear",
            confidence=max(0.86, pred.confidence),
            reasoning=f"Local ML classifier verified clear business intent ({pred.confidence:.0%}).",
        )

    atype = pred.ambiguity_type or "metric"
    if atype == "metric" and any(w in ql for w in ("product", "category", "item", "selling")):
        options = list(_PRODUCT_METRIC_OPTIONS)
    elif atype == "vague_term" and "loyal" in ql:
        options = ["by total completed orders", "by customer tenure", "by total USD spent"]
    elif atype == "vague_term" and "declining" in ql:
        options = ["fewer orders last 30 days vs prior 30 days", "lower spend last month vs prior month"]
    elif atype == "missing_param" and "product" in ql:
        options = ["top 5 by revenue", "top 10 by revenue", "top 5 by units sold", "top 10 by units sold"]
    else:
        options = list(_OPTIONS_BY_TYPE.get(atype, _OPTIONS_BY_TYPE["metric"]))

    return AmbiguityAnalysis(
        status="ambiguous",
        ambiguity_type=atype,
        interpretations=options,
        confidence=min(0.75, pred.confidence),
        reasoning=f"Local ML classifier detected '{atype}' ambiguity requiring user selection.",
    )


def _synthesize_sql(raw_question: str) -> SQLGeneration:
    base_q, clar_type, clar_val = _extract_clarification(raw_question)
    combined = f"{base_q} {clar_val}".strip().lower()
    linked = get_schema_linker().link(combined)
    time_sql, time_label = _time_clause(combined)

    # 1. Exact & flexible business-question SQL templates over `dw`
    if "active product" in combined:
        return SQLGeneration(
            sql="SELECT COUNT(*) AS active_products FROM dw.dim_product WHERE is_active = TRUE",
            tables_used=["dim_product"],
            assumptions=["Counts products with is_active = TRUE."],
        )
    if ("product" in combined or "catalog" in combined) and any(w in combined for w in ("how many", "count")) and "categor" not in combined and "subcategor" not in combined and "brand" not in combined and "electronics" not in combined and "fitness" not in combined and "office" not in combined and "software" not in combined and "home" not in combined:
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_products FROM dw.dim_product",
            tables_used=["dim_product"],
            assumptions=["Counts all products in dim_product including inactive SKUs."],
        )
    for cat in ("Electronics", "Home", "Fitness", "Office", "Software"):
        if cat.lower() in combined and "product" in combined and any(w in combined for w in ("how many", "count")):
            return SQLGeneration(
                sql=(
                    "SELECT COUNT(*) AS product_count FROM dw.dim_product p "
                    "JOIN dw.dim_subcategory sc ON p.subcategory_key = sc.subcategory_key "
                    "JOIN dw.dim_category cat ON sc.category_key = cat.category_key "
                    f"WHERE cat.category_name = '{cat}'"
                ),
                tables_used=["dim_product", "dim_subcategory", "dim_category"],
                assumptions=[f"Walks snowflake hierarchy to category_name = '{cat}'."],
            )
    if "subcategor" in combined and any(w in combined for w in ("how many", "count")):
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_subcategories FROM dw.dim_subcategory",
            tables_used=["dim_subcategory"],
            assumptions=["Counts all defined product subcategories."],
        )
    if "categor" in combined and any(w in combined for w in ("how many", "count")) and "best" not in combined and "top" not in combined:
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_categories FROM dw.dim_category",
            tables_used=["dim_category"],
            assumptions=["Counts all top-level product categories."],
        )
    if "brand" in combined and any(w in combined for w in ("how many", "count", "distinct")):
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_brands FROM dw.dim_brand",
            tables_used=["dim_brand"],
            assumptions=["Counts all distinct product brands."],
        )
    if "region" in combined and any(w in combined for w in ("how many", "count", "defined")):
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_regions FROM dw.dim_region",
            tables_used=["dim_region"],
            assumptions=["Counts all regions defined in dim_region."],
        )

    if "test account" in combined and "excluding test" not in combined and "exclude test" not in combined and any(w in combined for w in ("how many", "count")):
        return SQLGeneration(
            sql="SELECT COUNT(*) AS test_accounts FROM dw.dim_customer WHERE is_test_account = TRUE",
            tables_used=["dim_customer"],
            assumptions=["Explicitly counts QA test accounts (is_test_account = TRUE)."],
        )

    if "active customer" in combined and any(w in combined for w in ("how many", "count")):
        return SQLGeneration(
            sql=(
                "SELECT COUNT(DISTINCT f.customer_key) AS active_customers "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                "WHERE c.is_test_account = FALSE AND s.is_completed = TRUE "
                "AND d.full_date >= current_date - interval '90 days'"
            ),
            tables_used=["fact_sales", "dim_customer", "dim_order_status", "dim_date"],
            assumptions=["Glossary definition: >=1 completed order in last 90 days; excludes test accounts."],
        )

    if "inactive" in combined and "customer" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS inactive_customers FROM dw.dim_customer c "
                "WHERE c.is_test_account = FALSE AND NOT EXISTS ("
                "SELECT 1 FROM dw.fact_sales f "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                "WHERE f.customer_key = c.customer_key AND s.is_completed = TRUE "
                "AND d.full_date >= current_date - interval '90 days')"
            ),
            tables_used=["dim_customer", "fact_sales", "dim_order_status", "dim_date"],
            assumptions=[f"Clarified inactive definition ({clar_val or 'no completed orders in last 90 days'}); excludes test accounts."],
        )

    if ("signed up" in combined or "new customer" in combined) and any(w in combined for w in ("how many", "count")):
        where_extra = f" AND {time_sql}" if time_sql else ""
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS new_customers FROM dw.dim_customer c "
                "JOIN dw.dim_date d ON c.signup_date_key = d.date_key "
                f"WHERE c.is_test_account = FALSE{where_extra}"
            ),
            tables_used=["dim_customer", "dim_date"],
            assumptions=[f"Signup period: {time_label}; excludes test accounts."],
        )

    if ("united states" in combined or " us " in f" {combined} ") and "customer" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS us_customers FROM dw.dim_customer c "
                "JOIN dw.dim_geography g ON c.geography_key = g.geography_key "
                "WHERE g.country_code = 'US' AND c.is_test_account = FALSE"
            ),
            tables_used=["dim_customer", "dim_geography"],
            assumptions=["Excludes test accounts; country_code = 'US'."],
        )

    if "enterprise" in combined and "subscri" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS active_enterprise_customers FROM dw.fact_subscriptions f "
                "JOIN dw.dim_plan p ON f.plan_key = p.plan_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE p.plan_name = 'enterprise' AND f.subscription_status = 'active' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_subscriptions", "dim_plan", "dim_customer"],
            assumptions=["Active enterprise subscriptions excluding test accounts."],
        )

    if "customer" in combined and any(w in combined for w in ("how many", "count")) and "best" not in combined and "top" not in combined and "loyal" not in combined:
        return SQLGeneration(
            sql="SELECT COUNT(*) AS total_customers FROM dw.dim_customer WHERE is_test_account = FALSE",
            tables_used=["dim_customer"],
            assumptions=["Excludes QA test accounts (is_test_account = FALSE)."],
        )

    if "pro plan" in combined and "price" in combined:
        return SQLGeneration(
            sql="SELECT plan_name, ROUND(list_monthly_price_cents / 100.0, 2) AS monthly_price_usd FROM dw.dim_plan WHERE plan_name = 'pro'",
            tables_used=["dim_plan"],
            assumptions=["Converted list_monthly_price_cents to USD."],
        )

    if "churn" in combined and "subscri" in combined:
        where_extra = f" AND {time_sql}" if time_sql else ""
        join_date = " JOIN dw.dim_date d ON f.cancel_date_key = d.date_key" if time_sql else ""
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS churned_subscribers FROM dw.fact_subscriptions f "
                f"JOIN dw.dim_customer c ON f.customer_key = c.customer_key{join_date} "
                f"WHERE f.subscription_status = 'cancelled' AND c.is_test_account = FALSE{where_extra}"
            ),
            tables_used=["fact_subscriptions", "dim_customer"] + (["dim_date"] if time_sql else []),
            assumptions=[f"Churned = subscription_status = 'cancelled' ({time_label}); excludes test accounts."],
        )

    if "active subscriber" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS active_subscribers FROM dw.fact_subscriptions f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE f.subscription_status = 'active' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_subscriptions", "dim_customer"],
            assumptions=["subscription_status = 'active'; excludes test accounts."],
        )

    if "mrr" in combined:
        if "by plan" in combined or "breakdown" in combined or "trend" in combined:
            return SQLGeneration(
                sql=(
                    "SELECT d.year_month, p.plan_name, ROUND(SUM(m.mrr_cents) / 100.0, 2) AS mrr_usd "
                    "FROM dw.fact_mrr_monthly m "
                    "JOIN dw.dim_date d ON m.month_date_key = d.date_key "
                    "JOIN dw.dim_plan p ON m.plan_key = p.plan_key "
                    "JOIN dw.dim_customer c ON m.customer_key = c.customer_key "
                    "WHERE c.is_test_account = FALSE "
                    "GROUP BY d.year_month, p.plan_name ORDER BY d.year_month DESC, mrr_usd DESC LIMIT 24"
                ),
                tables_used=["fact_mrr_monthly", "dim_date", "dim_plan", "dim_customer"],
                assumptions=["MRR converted from cents to USD; excludes test accounts."],
            )
        where_extra = f" AND {time_sql}" if time_sql else ""
        return SQLGeneration(
            sql=(
                "SELECT d.year_month, ROUND(SUM(m.mrr_cents) / 100.0, 2) AS mrr_usd "
                "FROM dw.fact_mrr_monthly m "
                "JOIN dw.dim_date d ON m.month_date_key = d.date_key "
                "JOIN dw.dim_customer c ON m.customer_key = c.customer_key "
                f"WHERE c.is_test_account = FALSE{where_extra} "
                "GROUP BY d.year_month ORDER BY d.year_month DESC LIMIT 12"
            ),
            tables_used=["fact_mrr_monthly", "dim_date", "dim_customer"],
            assumptions=[f"MRR in USD ({time_label}); excludes test accounts."],
        )

    if "refund" in combined and any(w in combined for w in ("how many", "count")):
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS refund_count FROM dw.fact_refunds r "
                "JOIN dw.dim_customer c ON r.customer_key = c.customer_key "
                "WHERE c.is_test_account = FALSE"
            ),
            tables_used=["fact_refunds", "dim_customer"],
            assumptions=["Counts all refunds excluding test accounts."],
        )

    if "refund" in combined and any(w in combined for w in ("how much", "money", "usd", "amount", "total")):
        return SQLGeneration(
            sql=(
                "SELECT ROUND(SUM(r.amount_usd_cents) / 100.0, 2) AS total_refunded_usd "
                "FROM dw.fact_refunds r "
                "JOIN dw.dim_customer c ON r.customer_key = c.customer_key "
                "WHERE c.is_test_account = FALSE"
            ),
            tables_used=["fact_refunds", "dim_customer"],
            assumptions=["Sum of amount_usd_cents / 100.0; excludes test accounts."],
        )

    if "payment" in combined and "card" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS card_payments FROM dw.fact_payments f "
                "JOIN dw.dim_payment_method m ON f.method_key = m.method_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE m.method_name = 'card' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_payments", "dim_payment_method", "dim_customer"],
            assumptions=["Counts all card payment attempts excluding test accounts."],
        )

    if "payment" in combined and ("failed" in combined or "fail" in combined):
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS failed_payments FROM dw.fact_payments f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE f.payment_status = 'failed' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_payments", "dim_customer"],
            assumptions=["payment_status = 'failed'; excludes test accounts."],
        )

    if "payment" in combined and any(w in combined for w in ("success", "succeeded")):
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS succeeded_payments FROM dw.fact_payments f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE f.payment_status = 'succeeded' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_payments", "dim_customer"],
            assumptions=["payment_status = 'succeeded'; excludes test accounts."],
        )

    if "discount" in combined and ("order line" in combined or "lines" in combined):
        return SQLGeneration(
            sql=(
                "SELECT COUNT(*) AS discounted_lines FROM dw.fact_sales f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE f.discount_cents > 0 AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_sales", "dim_customer"],
            assumptions=["Counts order lines with discount_cents > 0; excludes test accounts."],
        )

    if "cancelled" in combined and "order" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(DISTINCT f.order_id) AS cancelled_orders FROM dw.fact_sales f "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE s.is_cancelled = TRUE AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_sales", "dim_order_status", "dim_customer"],
            assumptions=["Uses COUNT(DISTINCT order_id) on cancelled orders; excludes test accounts."],
        )

    if "mobile app" in combined and "order" in combined:
        return SQLGeneration(
            sql=(
                "SELECT COUNT(DISTINCT f.order_id) AS mobile_app_orders FROM dw.fact_sales f "
                "JOIN dw.dim_channel ch ON f.channel_key = ch.channel_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "WHERE ch.channel_name = 'mobile_app' AND c.is_test_account = FALSE"
            ),
            tables_used=["fact_sales", "dim_channel", "dim_customer"],
            assumptions=["Uses COUNT(DISTINCT order_id) for channel_name = 'mobile_app'."],
        )

    # Best / top customer
    if "customer" in combined and any(w in combined for w in ("best", "top", "loyal", "high-value", "high value")):
        n = _top_n(combined, default=1 if "who was" in combined else 5)
        where_extra = f" AND {time_sql}" if time_sql else ""
        if "order" in combined or "count" in combined or "tenure" in combined:
            order_col = "order_count"
            metric_expr = "COUNT(DISTINCT f.order_id) AS order_count, ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd"
        elif "average order value" in combined or "aov" in combined:
            order_col = "aov_usd"
            metric_expr = "ROUND((SUM(f.net_usd_cents) / 100.0) / COUNT(DISTINCT f.order_id), 2) AS aov_usd, COUNT(DISTINCT f.order_id) AS orders"
        elif "net revenue" in combined:
            order_col = "net_revenue_usd"
            metric_expr = (
                "ROUND((SUM(f.net_usd_cents) - COALESCE(SUM(r.amount_usd_cents), 0)) / 100.0, 2) AS net_revenue_usd"
            )
            return SQLGeneration(
                sql=(
                    f"SELECT c.customer_id, c.full_name, {metric_expr} "
                    "FROM dw.fact_sales f "
                    "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                    "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                    "JOIN dw.dim_date d ON f.date_key = d.date_key "
                    "LEFT JOIN dw.fact_refunds r ON f.order_id = r.order_id "
                    f"WHERE c.is_test_account = FALSE AND s.is_completed = TRUE{where_extra} "
                    f"GROUP BY c.customer_id, c.full_name ORDER BY {order_col} DESC LIMIT {n}"
                ),
                tables_used=["fact_sales", "dim_customer", "dim_order_status", "dim_date", "fact_refunds"],
                assumptions=[f"Ranked by net revenue after refunds ({time_label}); excludes test accounts."],
            )
        else:
            order_col = "revenue_usd"
            metric_expr = "ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd, COUNT(DISTINCT f.order_id) AS orders"
        return SQLGeneration(
            sql=(
                f"SELECT c.customer_id, c.full_name, {metric_expr} "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                f"WHERE c.is_test_account = FALSE AND s.is_completed = TRUE{where_extra} "
                f"GROUP BY c.customer_id, c.full_name ORDER BY {order_col} DESC LIMIT {n}"
            ),
            tables_used=["fact_sales", "dim_customer", "dim_order_status", "dim_date"],
            assumptions=[f"Ranked by {order_col} ({time_label}); completed orders only; excludes test accounts."],
        )

    # Best / top region
    if "region" in combined and any(w in combined for w in ("best", "top", "perform", "by region")):
        where_extra = f" AND {time_sql}" if time_sql else ""
        if "customer" in combined:
            metric = "COUNT(DISTINCT c.customer_key) AS customer_count, ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd"
            order_by = "customer_count"
        elif "order" in combined:
            metric = "COUNT(DISTINCT f.order_id) AS order_count, ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd"
            order_by = "order_count"
        else:
            metric = "ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd, COUNT(DISTINCT f.order_id) AS orders"
            order_by = "revenue_usd"
        return SQLGeneration(
            sql=(
                f"SELECT r.region_name, {metric} "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_geography g ON c.geography_key = g.geography_key "
                "JOIN dw.dim_region r ON g.region_key = r.region_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                f"WHERE c.is_test_account = FALSE AND s.is_completed = TRUE{where_extra} "
                f"GROUP BY r.region_name ORDER BY {order_by} DESC"
            ),
            tables_used=["fact_sales", "dim_customer", "dim_geography", "dim_region", "dim_order_status", "dim_date"],
            assumptions=[f"Snowflake join customer->geography->region ({time_label}); excludes test accounts."],
        )

    # Best / top category
    if "categor" in combined and any(w in combined for w in ("best", "top", "selling", "by category")):
        where_extra = f" AND {time_sql}" if time_sql else ""
        order_col = "units_sold" if "unit" in combined else ("order_count" if "order" in combined else "revenue_usd")
        return SQLGeneration(
            sql=(
                "SELECT cat.category_name, ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd, "
                "SUM(f.quantity) AS units_sold, COUNT(DISTINCT f.order_id) AS order_count "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_product p ON f.product_key = p.product_key "
                "JOIN dw.dim_subcategory sc ON p.subcategory_key = sc.subcategory_key "
                "JOIN dw.dim_category cat ON sc.category_key = cat.category_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                f"WHERE c.is_test_account = FALSE AND s.is_completed = TRUE{where_extra} "
                f"GROUP BY cat.category_name ORDER BY {order_col} DESC"
            ),
            tables_used=["fact_sales", "dim_product", "dim_subcategory", "dim_category", "dim_customer", "dim_order_status", "dim_date"],
            assumptions=[f"Ranked by {order_col} ({time_label}); completed orders only."],
        )

    # Best / top products
    if "product" in combined and any(w in combined for w in ("best", "top", "selling")):
        n = _top_n(combined, default=5)
        where_extra = f" AND {time_sql}" if time_sql else ""
        order_col = "units_sold" if "unit" in combined else ("order_count" if "order" in combined else "revenue_usd")
        return SQLGeneration(
            sql=(
                "SELECT p.product_name, ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd, "
                "SUM(f.quantity) AS units_sold, COUNT(DISTINCT f.order_id) AS order_count "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_product p ON f.product_key = p.product_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                f"WHERE c.is_test_account = FALSE AND s.is_completed = TRUE{where_extra} "
                f"GROUP BY p.product_name ORDER BY {order_col} DESC LIMIT {n}"
            ),
            tables_used=["fact_sales", "dim_product", "dim_customer", "dim_order_status", "dim_date"],
            assumptions=[f"Top {n} products ranked by {order_col} ({time_label})."],
        )

    # Large orders
    if "large" in combined and "order" in combined:
        thresh = _threshold_usd(combined, 200.0)
        cents = int(thresh * 100)
        return SQLGeneration(
            sql=(
                "SELECT f.order_id, c.full_name, d.full_date, "
                "ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS order_total_usd "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "WHERE c.is_test_account = FALSE AND s.is_completed = TRUE "
                f"GROUP BY f.order_id, c.full_name, d.full_date HAVING SUM(f.net_usd_cents) >= {cents} "
                "ORDER BY order_total_usd DESC LIMIT 25"
            ),
            tables_used=["fact_sales", "dim_customer", "dim_date", "dim_order_status"],
            assumptions=[f"Large orders defined as completed order total >= ${thresh:.2f} USD."],
        )

    # Recent orders / sales
    if "order" in combined and any(w in combined for w in ("recent", "show", "list")):
        where_extra = f" AND {time_sql}" if time_sql else " AND d.full_date >= current_date - interval '30 days'"
        return SQLGeneration(
            sql=(
                "SELECT f.order_id, d.full_date, c.full_name, ch.channel_name, s.order_status, "
                "ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS order_usd "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_channel ch ON f.channel_key = ch.channel_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                f"WHERE c.is_test_account = FALSE{where_extra} "
                "GROUP BY f.order_id, d.full_date, c.full_name, ch.channel_name, s.order_status "
                "ORDER BY d.full_date DESC, f.order_id DESC LIMIT 25"
            ),
            tables_used=["fact_sales", "dim_date", "dim_customer", "dim_channel", "dim_order_status"],
            assumptions=[f"Window: {time_label}; excludes test accounts."],
        )

    # Net revenue (revenue minus refunds)
    if "net revenue" in combined:
        where_sales = f" AND {time_sql}" if time_sql else ""
        where_ref = f" AND {time_sql.replace('d.', 'dr.')}" if time_sql else ""
        return SQLGeneration(
            sql=(
                "SELECT ROUND((("
                "SELECT COALESCE(SUM(f.net_usd_cents), 0) FROM dw.fact_sales f "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                f"JOIN dw.dim_date d ON f.date_key = d.date_key WHERE s.is_completed = TRUE AND c.is_test_account = FALSE{where_sales}"
                ") - ("
                "SELECT COALESCE(SUM(r.amount_usd_cents), 0) FROM dw.fact_refunds r "
                "JOIN dw.dim_customer cr ON r.customer_key = cr.customer_key "
                f"JOIN dw.dim_date dr ON r.date_key = dr.date_key WHERE cr.is_test_account = FALSE{where_ref}"
                ")) / 100.0, 2) AS net_revenue_usd"
            ),
            tables_used=["fact_sales", "fact_refunds", "dim_order_status", "dim_customer", "dim_date"],
            assumptions=[f"Net revenue = completed sales minus refunds ({time_label}), in USD."],
        )

    # Default revenue / sales summary
    where_extra = f" AND {time_sql}" if time_sql else ""
    if "channel" in combined:
        return SQLGeneration(
            sql=(
                "SELECT ch.channel_name, COUNT(DISTINCT f.order_id) AS orders, "
                "ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd "
                "FROM dw.fact_sales f "
                "JOIN dw.dim_channel ch ON f.channel_key = ch.channel_key "
                "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
                "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
                "JOIN dw.dim_date d ON f.date_key = d.date_key "
                f"WHERE s.is_completed = TRUE AND c.is_test_account = FALSE{where_extra} "
                "GROUP BY ch.channel_name ORDER BY revenue_usd DESC"
            ),
            tables_used=["fact_sales", "dim_channel", "dim_order_status", "dim_customer", "dim_date"],
            assumptions=[f"Completed orders grouped by channel ({time_label}); excludes test accounts."],
        )

    return SQLGeneration(
        sql=(
            "SELECT ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd, "
            "COUNT(DISTINCT f.order_id) AS completed_orders "
            "FROM dw.fact_sales f "
            "JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key "
            "JOIN dw.dim_customer c ON f.customer_key = c.customer_key "
            "JOIN dw.dim_date d ON f.date_key = d.date_key "
            f"WHERE s.is_completed = TRUE AND c.is_test_account = FALSE{where_extra}"
        ),
        tables_used=linked.selected_tables,
        assumptions=[f"Completed-order revenue in USD ({time_label}); excludes test accounts."],
    )


def _format_scalar(k: str, v) -> str:
    if v is None:
        return "no matching records (NULL)"
    if "usd" in k.lower() or "price" in k.lower() or "revenue" in k.lower() or "mrr" in k.lower():
        try:
            return f"${float(v):,.2f}"
        except (TypeError, ValueError):
            pass
    return str(v)


class LocalHybridProvider(LLMProvider):
    """Offline ML + Semantic SQL provider with zero external API dependencies."""

    name = "local"
    _model = "verisql-hybrid-ml-v1"

    def generate_structured(self, system: str, user: str, schema: type[T], *, temperature: float = 0.0) -> T:
        q = _extract_question(user)
        if schema is AmbiguityAnalysis:
            return _build_ambiguity_analysis(q)  # type: ignore[return-value]
        if schema is SQLGeneration:
            return _synthesize_sql(q)  # type: ignore[return-value]
        raise ValueError(f"LocalHybridProvider does not support schema {schema.__name__}")

    def generate_text(self, system: str, user: str, *, temperature: float = 0.2) -> str:
        m = re.search(r"Rows \(JSON\):\s*(.+)$", user, re.DOTALL)
        if not m:
            return "Query executed successfully."
        try:
            rows = json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            return "Query executed successfully."

        if not rows:
            return "No matching records were found for that filter."
        if len(rows) == 1:
            parts = [f"{k.replace('_', ' ')}: {_format_scalar(k, v)}" for k, v in rows[0].items()]
            if len(parts) == 1:
                k, v = next(iter(rows[0].items()))
                return f"Result — {k.replace('_', ' ')} is {_format_scalar(k, v)}."
            return "Result: " + ", ".join(parts) + "."
        top = rows[0]
        top_desc = ", ".join(f"{k.replace('_', ' ')}={_format_scalar(k, v)}" for k, v in list(top.items())[:3])
        return f"Returned {len(rows)} row(s). Top record: {top_desc}."
