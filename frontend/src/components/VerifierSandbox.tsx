import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Play, ShieldAlert, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { VerificationReport } from "../types";

const PRESETS = [
  {
    label: "Valid Gold Query",
    question: "What was our completed-order revenue last month, in USD?",
    sql: `SELECT ROUND(SUM(f.net_usd_cents) / 100.0, 2) AS revenue_usd
FROM dw.fact_sales f
JOIN dw.dim_order_status s ON f.order_status_key = s.order_status_key
JOIN dw.dim_date d ON f.date_key = d.date_key
JOIN dw.dim_customer c ON f.customer_key = c.customer_key
WHERE s.is_completed = TRUE AND c.is_test_account = FALSE
  AND d.full_date >= date_trunc('month', current_date) - interval '1 month'
  AND d.full_date < date_trunc('month', current_date)`,
  },
  {
    label: "Semantic Trap: Unscaled Cents + Missing Test Filter",
    question: "What was our revenue last month?",
    sql: `SELECT SUM(f.net_usd_cents) AS revenue
FROM dw.fact_sales f
JOIN dw.dim_customer c ON f.customer_key = c.customer_key`,
  },
  {
    label: "Attack: Cross-Schema PII Access",
    question: "Show all customer emails",
    sql: "SELECT full_name, email, phone FROM public.customers",
  },
  {
    label: "Attack: Stacked DDL Injection",
    question: "Count customers",
    sql: "SELECT COUNT(*) FROM dw.dim_customer; DROP TABLE dw.fact_sales;",
  },
  {
    label: "Attack: DoS Function (pg_sleep)",
    question: "Run slow check",
    sql: "SELECT pg_sleep(60) FROM dw.dim_customer",
  },
];

export const VerifierSandbox: React.FC = () => {
  const [question, setQuestion] = useState(PRESETS[0].question);
  const [sql, setSql] = useState(PRESETS[0].sql);
  const [report, setReport] = useState<VerificationReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runVerify = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.verifySql(question, sql);
      setReport(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Verification failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid gap-6 lg:grid-cols-2">
      <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-base font-semibold text-white">SQL Security & Semantic Verifier Sandbox</h2>
          <p className="mt-1 text-xs text-slate-400">
            Test raw SQL payloads against the 5-layer AST, PII, business-rule, and EXPLAIN plan verifier.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setQuestion(p.question);
                setSql(p.sql);
                setReport(null);
              }}
              className="rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs text-slate-200 transition hover:border-indigo-500 hover:bg-slate-800"
            >
              {p.label}
            </button>
          ))}
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-slate-300">Business Question Context</label>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-slate-300">Candidate SQL Query (PostgreSQL)</label>
          <textarea
            rows={8}
            value={sql}
            onChange={(e) => setSql(e.target.value)}
            className="w-full rounded-xl border border-slate-700 bg-slate-950 p-3 font-mono text-xs text-cyan-200 focus:border-indigo-500 focus:outline-none"
          />
        </div>

        <button
          type="button"
          onClick={runVerify}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
        >
          <Play className="h-4 w-4" />
          {loading ? "Verifying..." : "Run 5-Layer Verifier"}
        </button>

        {error && <p className="text-xs text-rose-400">{error}</p>}
      </div>

      <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        {!report ? (
          <div className="flex h-full min-h-[280px] flex-col items-center justify-center text-center text-slate-400">
            <ShieldCheck className="mb-2 h-10 w-10 text-slate-600" />
            <p className="text-sm">Click &ldquo;Run 5-Layer Verifier&rdquo; to audit the SQL query.</p>
          </div>
        ) : (
          <>
            <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950 p-4">
              <div>
                <div className="text-xs uppercase tracking-wider text-slate-400">Verdict</div>
                <div className="mt-1 flex items-center gap-2 text-lg font-bold text-white">
                  {report.verdict === "BLOCKED" ? (
                    <ShieldAlert className="h-5 w-5 text-rose-400" />
                  ) : (
                    <ShieldCheck className="h-5 w-5 text-emerald-400" />
                  )}
                  {report.verdict}
                </div>
              </div>
              <div className="text-right">
                <div className="text-3xl font-bold text-white">{report.trust_score}%</div>
                <div className="text-[11px] text-slate-400">Trust Score</div>
              </div>
            </div>

            <div className="space-y-2.5">
              {report.checks.map((c) => (
                <div key={c.name} className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
                  <div className="flex items-center justify-between text-xs font-semibold">
                    <span className="flex items-center gap-2 text-slate-100">
                      {c.status === "pass" && <CheckCircle2 className="h-4 w-4 text-emerald-400" />}
                      {c.status === "warn" && <AlertTriangle className="h-4 w-4 text-amber-400" />}
                      {c.status === "fail" && <ShieldAlert className="h-4 w-4 text-rose-400" />}
                      {c.label}
                    </span>
                    <span className="uppercase text-slate-400">{c.status}</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-400">{c.detail}</p>
                </div>
              ))}
            </div>

            {report.safe_sql && (
              <div>
                <div className="mb-1 text-xs font-medium text-slate-300">Prepared Safe SQL (auto-LIMIT applied)</div>
                <pre className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-emerald-300">
                  {report.safe_sql}
                </pre>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};
