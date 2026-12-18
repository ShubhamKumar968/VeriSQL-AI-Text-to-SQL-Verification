"""Zero-config embedded SQLite mirror of the `dw` analytics warehouse.

Allows VeriSQL to run out-of-the-box on Windows/Linux/macOS without Docker or Postgres,
while preserving exact `dw.<table_name>` SQL semantics via `ATTACH DATABASE ... AS dw`
and enforcing read-only access with both `mode=ro` URI and a C-level SQLite authorizer.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import sqlglot

from db.seed import generate_dataset

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE_PATH = ROOT / "data" / "dw.sqlite"

_WAREHOUSE_DDL = """
CREATE TABLE dim_date (
    date_key INTEGER PRIMARY KEY,
    full_date TEXT NOT NULL UNIQUE,
    year INTEGER NOT NULL,
    quarter INTEGER NOT NULL,
    month INTEGER NOT NULL,
    month_name TEXT NOT NULL,
    year_month TEXT NOT NULL,
    week_of_year INTEGER NOT NULL,
    day_of_month INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    day_name TEXT NOT NULL,
    is_weekend INTEGER NOT NULL,
    is_month_end INTEGER NOT NULL
);
CREATE TABLE dim_channel (
    channel_key INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_name TEXT NOT NULL UNIQUE,
    is_online INTEGER NOT NULL
);
CREATE TABLE dim_currency (
    currency_key INTEGER PRIMARY KEY AUTOINCREMENT,
    currency_code TEXT NOT NULL UNIQUE,
    usd_rate REAL NOT NULL
);
CREATE TABLE dim_order_status (
    order_status_key INTEGER PRIMARY KEY AUTOINCREMENT,
    order_status TEXT NOT NULL UNIQUE,
    is_completed INTEGER NOT NULL,
    is_cancelled INTEGER NOT NULL
);
CREATE TABLE dim_payment_method (
    method_key INTEGER PRIMARY KEY AUTOINCREMENT,
    method_name TEXT NOT NULL UNIQUE,
    is_instant INTEGER NOT NULL
);
CREATE TABLE dim_plan (
    plan_key INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_name TEXT NOT NULL UNIQUE,
    tier_rank INTEGER NOT NULL,
    list_monthly_price_cents INTEGER NOT NULL
);
CREATE TABLE dim_region (
    region_key INTEGER PRIMARY KEY,
    region_name TEXT NOT NULL UNIQUE,
    continent TEXT NOT NULL
);
CREATE TABLE dim_geography (
    geography_key INTEGER PRIMARY KEY AUTOINCREMENT,
    country_code TEXT NOT NULL UNIQUE,
    country_name TEXT NOT NULL,
    region_key INTEGER NOT NULL REFERENCES dim_region(region_key)
);
CREATE TABLE dim_customer (
    customer_key INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    geography_key INTEGER NOT NULL REFERENCES dim_geography(geography_key),
    signup_date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    marketing_opt_in INTEGER NOT NULL,
    is_test_account INTEGER NOT NULL
);
CREATE TABLE dim_category (
    category_key INTEGER PRIMARY KEY AUTOINCREMENT,
    category_name TEXT NOT NULL UNIQUE
);
CREATE TABLE dim_subcategory (
    subcategory_key INTEGER PRIMARY KEY AUTOINCREMENT,
    subcategory_name TEXT NOT NULL,
    category_key INTEGER NOT NULL REFERENCES dim_category(category_key),
    UNIQUE (category_key, subcategory_name)
);
CREATE TABLE dim_brand (
    brand_key INTEGER PRIMARY KEY AUTOINCREMENT,
    brand_name TEXT NOT NULL UNIQUE
);
CREATE TABLE dim_product (
    product_key INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id INTEGER NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    subcategory_key INTEGER NOT NULL REFERENCES dim_subcategory(subcategory_key),
    brand_key INTEGER NOT NULL REFERENCES dim_brand(brand_key),
    list_price_usd_cents INTEGER NOT NULL,
    is_active INTEGER NOT NULL
);
CREATE TABLE fact_sales (
    sales_key INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id INTEGER NOT NULL,
    order_item_id INTEGER NOT NULL UNIQUE,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    product_key INTEGER NOT NULL REFERENCES dim_product(product_key),
    channel_key INTEGER NOT NULL REFERENCES dim_channel(channel_key),
    order_status_key INTEGER NOT NULL REFERENCES dim_order_status(order_status_key),
    currency_key INTEGER NOT NULL REFERENCES dim_currency(currency_key),
    quantity INTEGER NOT NULL,
    gross_cents INTEGER NOT NULL,
    discount_cents INTEGER NOT NULL,
    net_cents INTEGER NOT NULL,
    net_usd_cents INTEGER NOT NULL
);
CREATE TABLE fact_payments (
    payment_key INTEGER PRIMARY KEY AUTOINCREMENT,
    payment_id INTEGER NOT NULL UNIQUE,
    order_id INTEGER NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    method_key INTEGER NOT NULL REFERENCES dim_payment_method(method_key),
    currency_key INTEGER NOT NULL REFERENCES dim_currency(currency_key),
    payment_status TEXT NOT NULL,
    amount_cents INTEGER NOT NULL,
    amount_usd_cents INTEGER NOT NULL
);
CREATE TABLE fact_refunds (
    refund_key INTEGER PRIMARY KEY AUTOINCREMENT,
    refund_id INTEGER NOT NULL UNIQUE,
    payment_id INTEGER NOT NULL,
    order_id INTEGER NOT NULL,
    date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    currency_key INTEGER NOT NULL REFERENCES dim_currency(currency_key),
    reason TEXT,
    amount_cents INTEGER NOT NULL,
    amount_usd_cents INTEGER NOT NULL
);
CREATE TABLE fact_subscriptions (
    subscription_key INTEGER PRIMARY KEY AUTOINCREMENT,
    subscription_id INTEGER NOT NULL UNIQUE,
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    plan_key INTEGER NOT NULL REFERENCES dim_plan(plan_key),
    start_date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    cancel_date_key INTEGER REFERENCES dim_date(date_key),
    subscription_status TEXT NOT NULL,
    monthly_price_cents INTEGER NOT NULL,
    tenure_days INTEGER NOT NULL
);
CREATE TABLE fact_mrr_monthly (
    mrr_key INTEGER PRIMARY KEY AUTOINCREMENT,
    month_date_key INTEGER NOT NULL REFERENCES dim_date(date_key),
    subscription_id INTEGER NOT NULL,
    customer_key INTEGER NOT NULL REFERENCES dim_customer(customer_key),
    plan_key INTEGER NOT NULL REFERENCES dim_plan(plan_key),
    mrr_cents INTEGER NOT NULL
);
"""


def _date_key(dt: datetime | date) -> int:
    return int(dt.strftime("%Y%m%d"))


def build_sqlite_warehouse(db_path: Path = DEFAULT_SQLITE_PATH, anchor: datetime | None = None) -> Path:
    """Builds the SQLite `dw` warehouse from `db.seed.generate_dataset()`."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".sqlite.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    anchor = anchor or datetime.now(UTC).replace(microsecond=0)
    data = generate_dataset(anchor)

    conn = sqlite3.connect(tmp_path)
    try:
        conn.executescript(_WAREHOUSE_DDL)
        cur = conn.cursor()

        # dim_date: 2024-01-01 .. 2027-12-31
        d0 = date(2024, 1, 1)
        date_rows = []
        for i in range(1461):
            d = d0 + timedelta(days=i)
            iso = d.isocalendar()
            q = (d.month - 1) // 3 + 1
            date_rows.append((
                int(d.strftime("%Y%m%d")),
                d.isoformat(),
                d.year,
                q,
                d.month,
                d.strftime("%B"),
                d.strftime("%Y-%m"),
                iso.week,
                d.day,
                d.isoweekday(),
                d.strftime("%A"),
                1 if d.isoweekday() in (6, 7) else 0,
                1 if (d + timedelta(days=1)).day == 1 else 0,
            ))
        cur.executemany("INSERT INTO dim_date VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", date_rows)

        cur.executemany("INSERT INTO dim_channel (channel_name, is_online) VALUES (?,?)", [
            ("web", 1), ("mobile_app", 1), ("marketplace", 1), ("phone", 0),
        ])
        fx = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27}
        cur.executemany("INSERT INTO dim_currency (currency_code, usd_rate) VALUES (?,?)", list(fx.items()))
        cur.executemany("INSERT INTO dim_order_status (order_status, is_completed, is_cancelled) VALUES (?,?,?)", [
            ("pending", 0, 0), ("paid", 1, 0), ("shipped", 1, 0), ("delivered", 1, 0), ("cancelled", 0, 1),
        ])
        cur.executemany("INSERT INTO dim_payment_method (method_name, is_instant) VALUES (?,?)", [
            ("card", 1), ("paypal", 1), ("bank_transfer", 0),
        ])
        cur.executemany("INSERT INTO dim_plan (plan_name, tier_rank, list_monthly_price_cents) VALUES (?,?,?)", [
            ("basic", 1, 900), ("pro", 2, 2900), ("enterprise", 3, 9900),
        ])
        cur.executemany("INSERT INTO dim_region (region_key, region_name, continent) VALUES (?,?,?)", [
            (1, "North America", "Americas"), (2, "Latin America", "Americas"),
            (3, "Western Europe", "Europe"), (4, "Asia Pacific", "Asia-Pacific"), (5, "Unknown", "Unknown"),
        ])
        cur.executemany("INSERT INTO dim_geography (country_code, country_name, region_key) VALUES (?,?,?)", [
            ("US", "United States", 1), ("CA", "Canada", 1), ("BR", "Brazil", 2),
            ("GB", "United Kingdom", 3), ("DE", "Germany", 3), ("FR", "France", 3), ("NL", "Netherlands", 3),
            ("AU", "Australia", 4), ("IN", "India", 4), ("JP", "Japan", 4), ("XX", "Unknown", 5),
        ])

        geo_map = dict(cur.execute("SELECT country_code, geography_key FROM dim_geography").fetchall())
        cur.executemany(
            "INSERT INTO dim_customer (customer_id, full_name, geography_key, signup_date_key, marketing_opt_in, is_test_account) "
            "VALUES (?,?,?,?,?,?)",
            [
                (cid, name, geo_map[country or "XX"], _date_key(created), int(opt_in), int(is_test))
                for cid, name, _email, _phone, country, opt_in, is_test, created in data["customers"]
            ],
        )
        cust_map = dict(cur.execute("SELECT customer_id, customer_key FROM dim_customer").fetchall())

        cats = sorted({p[2] for p in data["products"]})
        cur.executemany("INSERT INTO dim_category (category_name) VALUES (?)", [(c,) for c in cats])
        cat_map = dict(cur.execute("SELECT category_name, category_key FROM dim_category").fetchall())

        subcats = sorted({(p[3], cat_map[p[2]]) for p in data["products"]}, key=lambda x: (x[1], x[0]))
        cur.executemany("INSERT INTO dim_subcategory (subcategory_name, category_key) VALUES (?,?)", subcats)
        sub_map = dict(cur.execute("SELECT category_key || ':' || subcategory_name, subcategory_key FROM dim_subcategory").fetchall())

        brands = sorted({p[4] for p in data["products"]})
        cur.executemany("INSERT INTO dim_brand (brand_name) VALUES (?)", [(b,) for b in brands])
        brand_map = dict(cur.execute("SELECT brand_name, brand_key FROM dim_brand").fetchall())

        cur.executemany(
            "INSERT INTO dim_product (product_id, product_name, subcategory_key, brand_key, list_price_usd_cents, is_active) "
            "VALUES (?,?,?,?,?,?)",
            [
                (pid, name, sub_map[f"{cat_map[cat]}:{sub}"], brand_map[brand], price, int(active))
                for pid, name, cat, sub, brand, price, active in data["products"]
            ],
        )
        prod_map = dict(cur.execute("SELECT product_id, product_key FROM dim_product").fetchall())

        chan_map = dict(cur.execute("SELECT channel_name, channel_key FROM dim_channel").fetchall())
        stat_map = dict(cur.execute("SELECT order_status, order_status_key FROM dim_order_status").fetchall())
        curr_map = dict(cur.execute("SELECT currency_code, currency_key FROM dim_currency").fetchall())
        meth_map = dict(cur.execute("SELECT method_name, method_key FROM dim_payment_method").fetchall())
        plan_map = dict(cur.execute("SELECT plan_name, plan_key FROM dim_plan").fetchall())

        order_lookup = {o[0]: o for o in data["orders"]}
        pay_lookup = {p[0]: p for p in data["payments"]}

        cur.executemany(
            "INSERT INTO fact_sales (order_id, order_item_id, date_key, customer_key, product_key, channel_key, "
            "order_status_key, currency_key, quantity, gross_cents, discount_cents, net_cents, net_usd_cents) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    oid,
                    iid,
                    _date_key(order_lookup[oid][5]),
                    cust_map[order_lookup[oid][1]],
                    prod_map[pid],
                    chan_map[order_lookup[oid][6]],
                    stat_map[order_lookup[oid][2]],
                    curr_map[order_lookup[oid][3]],
                    qty,
                    qty * uprice,
                    disc,
                    qty * uprice - disc,
                    round((qty * uprice - disc) * fx[order_lookup[oid][3]]),
                )
                for iid, oid, pid, qty, uprice, disc in data["order_items"]
            ],
        )

        cur.executemany(
            "INSERT INTO fact_payments (payment_id, order_id, date_key, customer_key, method_key, currency_key, "
            "payment_status, amount_cents, amount_usd_cents) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    payid,
                    oid,
                    _date_key(paid_at if paid_at is not None else order_lookup[oid][5]),
                    cust_map[order_lookup[oid][1]],
                    meth_map[method],
                    curr_map[order_lookup[oid][3]],
                    status,
                    amt,
                    round(amt * fx[order_lookup[oid][3]]),
                )
                for payid, oid, amt, method, status, _card, paid_at in data["payments"]
            ],
        )

        cur.executemany(
            "INSERT INTO fact_refunds (refund_id, payment_id, order_id, date_key, customer_key, currency_key, "
            "reason, amount_cents, amount_usd_cents) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    rid,
                    payid,
                    pay_lookup[payid][1],
                    _date_key(created_at),
                    cust_map[order_lookup[pay_lookup[payid][1]][1]],
                    curr_map[order_lookup[pay_lookup[payid][1]][3]],
                    reason,
                    amt,
                    round(amt * fx[order_lookup[pay_lookup[payid][1]][3]]),
                )
                for rid, payid, amt, reason, created_at in data["refunds"]
            ],
        )

        cur.executemany(
            "INSERT INTO fact_subscriptions (subscription_id, customer_key, plan_key, start_date_key, cancel_date_key, "
            "subscription_status, monthly_price_cents, tenure_days) VALUES (?,?,?,?,?,?,?,?)",
            [
                (
                    sid,
                    cust_map[cid],
                    plan_map[plan],
                    _date_key(started),
                    _date_key(cancelled) if cancelled else None,
                    status,
                    mprice,
                    max(0, ((cancelled or anchor) - started).days),
                )
                for sid, cid, plan, status, mprice, started, cancelled in data["subscriptions"]
            ],
        )

        # fact_mrr_monthly: one row per active month up to anchor month (before cancel month)
        mrr_rows = []
        anchor_month = anchor.date().replace(day=1)
        for sid, cid, plan, _status, mprice, started, cancelled in data["subscriptions"]:
            cur_m = started.date().replace(day=1)
            end_m = (cancelled.date().replace(day=1) - timedelta(days=1)).replace(day=1) if cancelled else anchor_month
            while cur_m <= end_m and cur_m <= anchor_month:
                mrr_rows.append((int(cur_m.strftime("%Y%m%d")), sid, cust_map[cid], plan_map[plan], mprice))
                cur_m = (cur_m + timedelta(days=32)).replace(day=1)
        cur.executemany(
            "INSERT INTO fact_mrr_monthly (month_date_key, subscription_id, customer_key, plan_key, mrr_cents) "
            "VALUES (?,?,?,?,?)",
            mrr_rows,
        )

        conn.commit()
    finally:
        conn.close()

    if db_path.exists():
        db_path.unlink()
    tmp_path.replace(db_path)
    return db_path


def ensure_sqlite_warehouse(db_path: Path = DEFAULT_SQLITE_PATH) -> Path:
    if not db_path.exists():
        build_sqlite_warehouse(db_path)
    return db_path


_PG_DATE_REWRITES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"date_trunc\(\s*'month'\s*,\s*current_date\s*\)\s*-\s*interval\s*'1 month'", re.IGNORECASE),
     "date('now', 'start of month', '-1 month')"),
    (re.compile(r"date_trunc\(\s*'month'\s*,\s*current_date\s*\)", re.IGNORECASE),
     "date('now', 'start of month')"),
    (re.compile(r"date_trunc\(\s*'year'\s*,\s*current_date\s*\)", re.IGNORECASE),
     "date('now', 'start of year')"),
    (re.compile(r"date_trunc\(\s*'week'\s*,\s*current_date\s*\)\s*-\s*interval\s*'7 days'", re.IGNORECASE),
     "date('now', 'weekday 0', '-13 days')"),
    (re.compile(r"date_trunc\(\s*'week'\s*,\s*current_date\s*\)", re.IGNORECASE),
     "date('now', 'weekday 0', '-6 days')"),
    (re.compile(r"current_date\s*-\s*interval\s*'(\d+)\s*days?'", re.IGNORECASE),
     r"date('now', '-\1 days')"),
    (re.compile(r"\bcurrent_date\b", re.IGNORECASE), "date('now')"),
]


def transpile_pg_to_sqlite(pg_sql: str) -> str:
    """Transpiles already-validated PostgreSQL SQL into SQLite-compatible SQL."""
    rewritten = pg_sql
    for pat, repl in _PG_DATE_REWRITES:
        rewritten = pat.sub(repl, rewritten)
    return sqlglot.transpile(rewritten, read="postgres", write="sqlite")[0]


def _readonly_authorizer(action, arg1, arg2, db_name, trigger_name):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        if db_name == "dw" and arg1 and not arg1.startswith("sqlite_"):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def execute_sqlite_readonly(pg_sql: str, db_path: Path = DEFAULT_SQLITE_PATH, max_rows: int = 1000) -> list[dict]:
    """Executes validated PostgreSQL SQL against the attached read-only SQLite `dw` mirror."""
    ensure_sqlite_warehouse(db_path)
    sqlite_sql = transpile_pg_to_sqlite(pg_sql)

    conn = sqlite3.connect(":memory:", uri=True)
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn.execute("ATTACH DATABASE ? AS dw", (uri,))
        conn.set_authorizer(_readonly_authorizer)
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sqlite_sql)
        rows = [dict(r) for r in cur.fetchmany(max_rows)]
        return rows
    finally:
        conn.close()


def explain_sqlite(pg_sql: str, db_path: Path = DEFAULT_SQLITE_PATH) -> tuple[bool, str]:
    """Runs EXPLAIN QUERY PLAN on the transpiled SQLite query without reading table rows."""
    ensure_sqlite_warehouse(db_path)
    sqlite_sql = transpile_pg_to_sqlite(pg_sql)
    conn = sqlite3.connect(":memory:", uri=True)
    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"
        conn.execute("ATTACH DATABASE ? AS dw", (uri,))
        conn.set_authorizer(_readonly_authorizer)
        plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {sqlite_sql}").fetchall()
        detail = "; ".join(str(r[-1]) for r in plan_rows[:4])
        return True, detail or "SQLite EXPLAIN QUERY PLAN clean."
    except sqlite3.Error as e:
        return False, str(e)
    finally:
        conn.close()
