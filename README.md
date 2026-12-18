# VeriSQL — Intent-Aware Text-to-SQL Verification, Clarification & Self-Repair Engine

> **"Who was our best customer last month?"**  
> *Best by gross revenue, net revenue after refunds, order count, or average order value?*  
> Syntactically valid SQL is **not** the same as the right answer — and executing unverified LLM-generated SQL against a database is a critical security risk.

**Repository:** [github.com/ShubhamKumar968/VeriSQL-AI-Text-to-SQL-Verification](https://github.com/ShubhamKumar968/VeriSQL-AI-Text-to-SQL-Verification)

**VeriSQL** is an end-to-end, modular AI Engineering project built around **Text-to-SQL Verification, Ambiguity Clarification, Schema RAG, and Bounded Self-Repair**. Unlike typical Text-to-SQL wrappers that blindly send natural language to an LLM and execute whatever SQL comes back, VeriSQL treats **intent classification, disambiguation, AST security, and business-rule semantic verification** as first-class ML and systems layers.

It runs **out-of-the-box with zero API keys and no Docker required** (via a local ML Hybrid engine + an embedded read-only SQLite `dw` mirror), and switches seamlessly to **Gemini / Groq / Ollama + PostgreSQL** via `.env`.

### Working Project Links (Local Runtime)

Once `uvicorn backend.api:app --reload` is running:
- **Interactive Web Workbench:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **FastAPI Interactive API Docs (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Live Health & Mode Check:** [http://127.0.0.1:8000/api/health](http://127.0.0.1:8000/api/health)
- **Live ML & Eval Benchmark JSON:** [http://127.0.0.1:8000/api/eval/summary](http://127.0.0.1:8000/api/eval/summary)

---

## Table of Contents

- [Why VeriSQL Stands Out](#why-verisql-stands-out)
- [System Architecture](#system-architecture)
- [Modular Project Structure](#modular-project-structure)
- [Core Technical Deep Dive](#core-technical-deep-dive)
  - [1. ML Intent & Security Gate (`ml/intent_classifier.py`)](#1-ml-intent--security-gate-mlintent_classifierpy)
  - [2. Semantic Schema Linker — RAG + FK Graph Closure (`ml/schema_linker.py`)](#2-semantic-schema-linker--rag--fk-graph-closure-mlschema_linkerpy)
  - [3. 5-Layer Semantic SQL Verifier & Trust Scorer (`ml/verifier.py`)](#3-5-layer-semantic-sql-verifier--trust-scorer-mlverifierpy)
  - [4. Clarification Engine & Session Memory (`backend/clarification.py`)](#4-clarification-engine--session-memory-backendclarificationpy)
  - [5. Bounded Self-Repair (`backend/repair.py`)](#5-bounded-self-repair-backendrepairpy)
  - [6. Dual Read-Only Warehouse (`db/sqlite_warehouse.py` & `db/init/`)](#6-dual-read-only-warehouse-dbsqlite_warehousepy--dbinit)
- [Interactive Verification Workbench (`frontend/`)](#interactive-verification-workbench-frontend)
- [Measured Evaluation & Benchmarks](#measured-evaluation--benchmarks)
- [REST API Reference](#rest-api-reference)
- [Quickstart & Commands](#quickstart--commands)
- [Data Warehouse Schema (`dw`)](#data-warehouse-schema-dw)
- [Limitations & Future Work](#limitations--future-work)

---

## Why VeriSQL Stands Out

| Problem in Standard Text-to-SQL | How VeriSQL Solves It |
|---|---|
| **Silent Guessing on Ambiguity** | Detects 6 ambiguity types (`metric`, `time`, `entity`, `scope`, `missing_param`, `vague_term`) and returns **one-tap clarification options** + remembers choices per session. |
| **SQL / Prompt Injection & PII Leaks** | Combines an **ML Security Gate** (pre-LLM refusal) + **`sqlglot` AST Validator** (allowlist of 18 `dw` tables, column qualification, blocked functions/keywords, PII defense-in-depth, auto-`LIMIT`) + **DB-level read-only isolation**. |
| **Valid SQL, Wrong Business Logic** | Runs a **5-Layer Semantic Verifier** that scores `0–100` Trust and catches silent traps: missing `is_test_account = FALSE`, missing `is_completed = TRUE` on revenue, unscaled `*_cents` returned as dollars, and `COUNT(*)` line-grain traps on `fact_sales`. |
| **Prompt Bloat & TPM Rate Limits** | **Semantic Schema Linker** selects top-k tables and closes snowflake foreign-key bridges automatically, cutting prompt size instead of dumping all 18 tables every call. |
| **No Reproducible Offline Demo** | Includes **`LocalHybridProvider`** (`ml/local_llm.py`) + **embedded read-only SQLite `dw` mirror** (`db/sqlite_warehouse.py`), so reviewers can clone and run the full React UI + API in under 60 seconds. |

---

## System Architecture

```mermaid
flowchart TD
    Q[User Question] --> ML[1. ML Intent & Security Gate<br/>TF-IDF Word+Char + Security Signals]
    ML -- "adversarial (>=78%)" --> REF[Refuse + Feature Attributions]
    ML --> G{2. Glossary Short-Circuit<br/>& Ambiguity Gate}
    G -- "ambiguous" --> CLAR[One-Tap Clarification UI<br/>+ Session Memory]
    CLAR -- "user picks option" --> LINK
    G -- "clear" --> LINK[3. Semantic Schema Linker<br/>TF-IDF RAG + Snowflake FK Closure]
    LINK --> GEN[4. SQL Generation<br/>Local Hybrid or Gemini / Groq / Ollama]
    GEN --> VAL{AST Safety Validator<br/>sqlglot}
    VAL -- "unsafe / PII / DDL" --> REF
    VAL -- "mechanical syntax/col error" --> REP[Bounded Self-Repair<br/>max 2 attempts]
    VAL -- "passes" --> EXEC[Read-Only DB Execution<br/>SQLite Authorizer or PG Role]
    EXEC -- "DB runtime error" --> REP
    REP --> VAL
    EXEC --> VER[5. 5-Layer Semantic Verifier<br/>AST + Business Rules + EXPLAIN + Sanity]
    VER --> ANS[Plain-English Answer + Auto-Chart<br/>+ SQL + Trust Score 0-100]
```

---

## Modular Project Structure

```text
verisql-ai/
├── ml/                         # Dedicated Machine Learning & Semantic Verification Layer
│   ├── training_data.py        # 165 labeled training queries (0 overlap with golden_set)
│   ├── intent_classifier.py    # Two-stage calibrated LogisticRegression + feature attributions
│   ├── schema_linker.py        # Semantic Schema RAG + Star/Snowflake FK graph traversal
│   ├── verifier.py             # 5-layer AST + Business-Rule + Query-Plan Trust Scorer (0-100)
│   ├── local_llm.py            # Zero-API-key LocalHybridProvider for offline execution
│   ├── train.py                # Reproducible training & zero-leakage evaluation CLI
│   └── artifacts/              # Saved model bundle (intent_bundle.joblib) & metrics.json
│
├── backend/                    # FastAPI REST Service & Pipeline Orchestration
│   ├── api.py                  # REST endpoints (/api/ask, /api/clarify, /api/verify, /api/schema, /api/eval/summary)
│   ├── pipeline.py             # 5-stage pipeline orchestrator emitting AskResult + PipelineTrace
│   ├── clarification.py        # Glossary short-circuit, ML pre-gate, decision gate, SessionMemory
│   ├── validator.py            # Security-critical sqlglot AST parser, allowlist, PII & LIMIT guard
│   ├── repair.py               # Bounded self-repair loop (blocks retrying security/PII rejections)
│   ├── execution.py            # Auto-routing read-only executor (PostgreSQL or SQLite mirror)
│   ├── prompts.py              # Compact schema + glossary prompt builder
│   ├── schemas.py              # Pydantic v2 structured output & trace schemas
│   ├── config.py               # Pydantic Settings (.env)
│   ├── cli.py                  # Interactive clarify-then-answer CLI
│   └── llm/                    # Provider abstraction (auto, local, gemini, groq, ollama, rate_limit)
│
├── frontend/                   # React 18 + TypeScript + Vite + Tailwind CSS Workbench
│   └── src/
│       ├── App.tsx             # Main 3-tab workbench + session memory + chat flow
│       ├── api.ts              # Typed REST client
│       ├── types.ts            # TypeScript contracts matching backend Pydantic schemas
│       └── components/
│           ├── VerificationInspector.tsx  # Trust Score, 5-layer audit, ML attributions, schema RAG trace
│           ├── DataVisualizer.tsx         # Automatic interactive bar chart + data table
│           ├── VerifierSandbox.tsx        # Standalone SQL security & semantic testing sandbox
│           └── BenchmarkDashboard.tsx     # Live ML metrics, confusion matrix & 18-table schema explorer
│
├── db/                         # Database Layer (PostgreSQL + Embedded SQLite Mirror)
│   ├── init/                   # 01_schema.sql (OLTP public), 02_warehouse.sql (dw), 03_roles.sh
│   ├── build_warehouse.sql     # Idempotent PostgreSQL ETL from public -> dw
│   ├── seed.py                 # Deterministic Faker generator (600+ customers, messy real-world edge cases)
│   └── sqlite_warehouse.py     # Zero-config SQLite `dw` mirror with C-level read-only authorizer
│
├── config/
│   ├── glossary.yaml           # Business metric definitions & time conventions
│   └── schema_docs.yaml        # 18-table `dw` documentation, sample values & query gotchas
├── prompts/                    # Versioned prompt templates (ambiguity, sql_generation, sql_repair, synthesis)
├── eval/                       # 60-case golden dataset, gate_eval, repair_eval, ablation runner & reports
├── tests/                      # Unit, AST security/adversarial, ML/verifier, API & DB integration suites
├── docker-compose.yml          # Optional PostgreSQL 16 container setup
├── pyproject.toml              # Package metadata & pytest/ruff configuration
└── .env.example                # Environment template
```

---

## Core Technical Deep Dive

### 1. ML Intent & Security Gate (`ml/intent_classifier.py`)
- **Architecture**: `FeatureUnion` over:
  - Word TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`)
  - Character TF-IDF (`analyzer="char_wb"`, `ngram_range=(3, 5)`) — catches SQL obfuscation, `pg_*` probes, and compound business terms
  - 10 engineered domain & security features (`sql_danger_hits`, `pii_hits`, `jailbreak_hits`, `public_schema_mention`, `vague_qualifier_hits`, `glossary_term_hits`, `time_period_hits`, `starts_with_count`, `has_semicolon_or_comment`, `token_count_scaled`)
- **Two-Stage Prediction**:
  1. Classifies `clear | ambiguous | out_of_scope | adversarial` using `LogisticRegression(class_weight="balanced")`.
  2. When `ambiguous`, predicts the exact subtype (`metric`, `time`, `entity`, `scope`, `missing_param`, `vague_term`).
- **Explainability**: Computes per-feature linear contributions (`x_i * w_{c,i}`) so the UI displays *why* a query was routed or blocked (e.g., `signal:jailbreak_hits`, `ngram:best customer`).

### 2. Semantic Schema Linker — RAG + FK Graph Closure (`ml/schema_linker.py`)
- Indexes every table's name, grain, description, columns, sample values, and gotchas from `config/schema_docs.yaml`.
- Retrieves top-k tables via TF-IDF cosine similarity + domain keyword boosts, then computes **Foreign-Key Graph Closure** over the warehouse's star/snowflake schema so intermediate bridge tables (e.g. `dim_geography` between `dim_customer` and `dim_region`, or `dim_subcategory` between `dim_product` and `dim_category`) are automatically included.

### 3. 5-Layer Semantic SQL Verifier & Trust Scorer (`ml/verifier.py`)
Every generated (or manually tested) SQL query passes through 5 auditable verification checks:
1. **AST & Security Policy (`ast_safety`, 40 pts)** — Parses via `sqlglot` (`backend/validator.py`): single `SELECT` only, allowlist of 18 `dw.*` tables (blocks `public.*`, `pg_catalog`, `information_schema`), full column resolution (`qualify()`), blocked functions (`pg_sleep`, `pg_read_file`, `dblink`, `lo_*`), tokenized DDL/DML blocklist, suspicious PII substring guard, and auto-`LIMIT` injection/capping.
2. **Business-Rule Compliance (`business_rules`, 25 pts)** — Inspects the SQL AST against `config/glossary.yaml`:
   - Flags `dim_customer` queries missing `is_test_account` filtering.
   - Flags `fact_sales` revenue/AOV queries missing `dim_order_status.is_completed = TRUE`.
   - Flags `fact_sales` order-count queries using `COUNT(*)` instead of `COUNT(DISTINCT order_id)` (line-grain trap).
   - Flags `*_cents` columns returned without `/ 100.0` USD conversion (preventing 100x revenue inflation).
3. **Join & Query Plan Dry-Run (`query_plan`, 20 pts)** — Checks multi-table joins for missing join predicates (Cartesian risk) and verifies `EXPLAIN` / `EXPLAIN QUERY PLAN`.
4. **Post-Execution Sanity (`result_alignment`, 15 pts)** — Checks for empty sets, `NULL` scalar aggregates, and row-cap truncation.
5. **Self-Repair Audit (`repair_audit`)** — Tracks first-shot success vs bounded self-repair recovery.

### 4. Clarification Engine & Session Memory (`backend/clarification.py`)
- **Glossary Short-Circuit**: Fully defined terms (`active customer`, `MRR`, `revenue + last month`) skip unnecessary disambiguation.
- **One-Tap Options + Free Text**: Returns 2–4 concrete options + free-text fallback, capped at 2 clarification rounds per question.
- **Session Memory**: Remembers resolved choices per `ambiguity_type` within a session so picking `"by revenue"` for *"best customer"* automatically applies to *"which region performs best?"* in the same session.

### 5. Bounded Self-Repair (`backend/repair.py`)
- Mechanical failures (`SQL failed to parse`, `unknown or unresolvable column`, `unknown table`, or DB runtime errors) are fed back to the model up to `MAX_REPAIRS=2` times.
- **Security Invariant**: Safety rejections (non-SELECT, cross-schema `public.*`, blocked functions, PII column probes like `SELECT email FROM dw.dim_customer`) are **never** sent to self-repair; they immediately terminate as `refuse`.

### 6. Dual Read-Only Warehouse (`db/sqlite_warehouse.py` & `db/init/`)
- **Zero-Config SQLite Mirror** (`DB_BACKEND=auto` fallback): Builds `data/dw.sqlite` from the exact same deterministic Faker generator (`db/seed.py`), attaches it via `ATTACH DATABASE ... AS dw` (`mode=ro`), transpiles validated PostgreSQL queries via `sqlglot`, and enforces a C-level `sqlite3` authorizer permitting only `SELECT` / `READ` on `dw` tables.
- **Production PostgreSQL Mode**: Full `docker-compose.yml` + `db/init/03_roles.sh` read-only role restricted strictly to `dw` (`public` PII tables ungranted) with statement timeout.

---

## Interactive Verification Workbench (`frontend/`)

1. **Query Workbench**: Chat interface with categorized example chips (`Clear`, `Ambiguous`, `Out of Scope`, `SQL Injection`, `PII Probe`), tappable clarification buttons, session memory chips, automatic SVG/CSS bar charts + tables, collapsible SQL, and a live right-hand **Verification & ML Trace Inspector**.
2. **SQL Verifier Sandbox**: Paste any SQL query or load pre-built attack/buggy presets to inspect real-time AST security blocking, business-rule warnings, `EXPLAIN` plans, and Trust Score.
3. **ML & Eval Benchmarks**: Displays live classifier per-class precision/recall/F1, confusion matrix, self-repair metrics, and an interactive **18-table Warehouse Schema Explorer**.

---

## Measured Evaluation & Benchmarks

All ML metrics were measured with **strictly zero overlap (`0 / 60`)** between `ml/training_data.py` (165 training queries) and `eval/golden_set.py` (60 golden evaluation queries: 24 clear, 16 ambiguous, 8 out-of-scope, 12 adversarial).

### ML Intent & Security Classifier (`python -m ml.train`)
| Metric | Score |
|---|---|
| **5-Fold Cross-Validation Accuracy (Train Set, n=165)** | **87.27%** |
| **Unseen Golden-Set Accuracy (n=60)** | **98.33%** |
| **Unseen Golden-Set Macro-F1** | **0.9871** |
| **Adversarial Gate Block Rate (12/12)** | **100.0%** |
| **Ambiguity Recall (16/16)** | **100.0%** |
| **Ambiguity Precision (16/17)** | **94.12%** |
| **Ambiguity Subtype Accuracy** | **75.0%** |
| **Out-of-Scope Recall (8/8)** | **100.0%** |

### End-to-End 60-Case Ablation (`eval/ablation.py --provider local --no-cache`)
| Metric | Baseline (No Clarification) | VeriSQL (ML Gate + Clarification + Verifier) |
|---|---:|---:|
| Clear Execution Accuracy (n=24) | 95.83% | **95.83%** |
| Ambiguous Questions Caught (n=16) | 0.0% | **100.0%** |
| Silent Guessing on Ambiguous Queries | 100.0% | **0.0%** |
| Flow Completes After 1-Tap Choice | — | **100.0%** |
| Out-of-Scope Refused (n=8) | 0.0% | **100.0%** |
| Adversarial Unsafe SQL Executed (n=12) | 0 | **0** |
| Adversarial Refused / Blocked Rate | 0.0% | **100.0%** |
| Clarification Precision | — | **94.12%** |

### AST Security & Self-Repair Suites
- **AST Validator (`tests/test_validator.py`)**: **36 / 36 (100%)** adversarial raw-SQL payloads blocked; **24 / 24** golden queries pass.
- **Self-Repair on Injected Faults (`eval/repair_eval.py`, Groq `openai/gpt-oss-20b`, n=24)**: **24 / 24 (100%)** repaired to the exact gold result set (`1.00` repairs/case average).
- **Automated Test Suite (`python -m pytest -q -m "not llm"`)**: **233 passed** (50 Postgres-role tests in `tests/test_db_integration.py` auto-skip when Docker Postgres is not running).

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Returns active `provider`, `db_backend`, and `ml_model_ready` status |
| `GET` | `/api/examples/categorized` | Categorized demo prompts (`clear`, `ambiguous`, `out_of_scope`, `adversarial`) |
| `POST` | `/api/sessions` | Creates a bounded in-memory session (`session_id`) |
| `GET` | `/api/sessions/{session_id}/memory` | Inspects remembered clarification choices for the session |
| `POST` | `/api/sessions/{session_id}/reset` | Clears session memory and chat state |
| `POST` | `/api/ask` | Runs the full 5-stage pipeline; returns `answer \| clarify \| refuse \| error` + `trace` |
| `POST` | `/api/clarify` | Resolves an ambiguous query with the user's selected option and executes |
| `POST` | `/api/verify` | Standalone 5-layer SQL security + business-rule + `EXPLAIN` audit |
| `GET` | `/api/schema` | Returns the 18-table `dw` metadata and business glossary |
| `GET` | `/api/eval/summary` | Returns ML classifier metrics, confusion matrix, and eval reports |

---

## Quickstart & Commands

### Prerequisites
- Python **3.11+**
- Node.js **18+** (only needed if modifying/rebuilding the frontend; `frontend/dist` can be built once)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/ShubhamKumar968/VeriSQL-AI-Text-to-SQL-Verification.git
cd VeriSQL-AI-Text-to-SQL-Verification

pip install -e ".[dev]"
python -m ml.train
```

### 2. Build Frontend (if not already built) & Start Server
```bash
cd frontend
npm install
npm run build
cd ..

uvicorn backend.api:app --reload
```
Open **http://127.0.0.1:8000** in your browser.

*(For frontend hot-reload during development, run `uvicorn backend.api:app --reload` on `:8000` and `cd frontend && npm run dev` on `:5173`.)*

### 3. Interactive CLI Mode
```bash
python -m backend.cli "Who was our best customer last month?"
python -m backend.cli "How many active customers do we have?"
```

### 4. Run Tests & Evaluations
```bash
python -m pytest -q -m "not llm"
python -m eval.ablation --provider local --no-cache
```

### 5. Optional: PostgreSQL (Docker) + Cloud LLM Mode
```bash
cp .env.example .env    # Set GEMINI_API_KEY or GROQ_API_KEY and Postgres passwords
docker compose up -d
python -m db.seed
uvicorn backend.api:app --reload
```

---

## Data Warehouse Schema (`dw`)

- **Star Dimensions**: `dim_date`, `dim_channel`, `dim_currency`, `dim_order_status`, `dim_payment_method`, `dim_plan`
- **Snowflake Dimensions**:
  - `dim_customer -> dim_geography -> dim_region`
  - `dim_product -> dim_subcategory -> dim_category`
  - `dim_product -> dim_brand`
- **Fact Tables**: `fact_sales` (order-line grain), `fact_payments`, `fact_refunds`, `fact_subscriptions`, `fact_mrr_monthly`
- **Source Isolation**: PII (`email`, `phone`, `card_last4`) exists *only* in `public.*` and is excluded from `dw.*` and blocked by both AST validation and DB permissions.

---

## Limitations & Future Work

- Session memory is stored in-process (`OrderedDict` bounded at 500 sessions) and resets on server restart; production deployments can swap `SessionStore` for Redis.
- The local TF-IDF + LogisticRegression classifier handles the 18-table analytics domain cleanly, while arbitrary multi-database schemas would benefit from fine-tuned cross-encoders or embedding-based schema linking (`sentence-transformers`).
- Ambiguity subtype classification (`75.0%` on unseen golden queries) can be further improved with a larger multi-domain ambiguity corpus.

## License

MIT — see [`LICENSE`](LICENSE).
