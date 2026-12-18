import React from "react";
import { AlertTriangle, CheckCircle2, Cpu, Database, GitBranch, ShieldAlert, ShieldCheck, Sparkles } from "lucide-react";
import type { AskResult } from "../types";

interface Props {
  result: AskResult | null;
}

export const VerificationInspector: React.FC<Props> = ({ result }) => {
  if (!result) {
    return (
      <div className="flex h-full flex-col items-center justify-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/30 p-6 text-center">
        <ShieldCheck className="mb-3 h-10 w-10 text-indigo-400/70" />
        <h3 className="text-sm font-semibold text-slate-200">Live Verification Trace</h3>
        <p className="mt-1 max-w-xs text-xs text-slate-400">
          Ask any business question (or test an ambiguous / adversarial prompt) to inspect the ML intent gate,
          schema linker, AST security checks, and Trust Score.
        </p>
      </div>
    );
  }

  const verification = result.answer?.verification;
  const trace = result.trace;
  const intent = trace?.intent;
  const linked = trace?.linked_schema;

  const score = verification?.trust_score ?? (result.kind === "refuse" ? 0 : null);
  const verdict = verification?.verdict ?? (result.kind === "refuse" ? "BLOCKED" : result.kind.toUpperCase());

  const badgeStyles =
    verdict === "VERIFIED"
      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
      : verdict === "REPAIRED" || verdict === "VERIFIED_WITH_WARNINGS"
        ? "border-amber-500/40 bg-amber-500/15 text-amber-300"
        : verdict === "BLOCKED" || result.kind === "refuse" || result.kind === "error"
          ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
          : "border-indigo-500/40 bg-indigo-500/15 text-indigo-300";

  return (
    <div className="space-y-4">
      {/* Trust Score Header */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex items-center justify-between">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">Verification Verdict</p>
            <div className="mt-1 flex items-center gap-2">
              <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold ${badgeStyles}`}>
                {verdict === "BLOCKED" ? <ShieldAlert className="h-3.5 w-3.5" /> : <ShieldCheck className="h-3.5 w-3.5" />}
                {verdict}
              </span>
              {trace && (
                <span className="text-[11px] font-mono text-slate-400">{trace.total_duration_ms} ms</span>
              )}
            </div>
          </div>
          {score !== null && (
            <div className="text-right">
              <div className="text-2xl font-bold tracking-tight text-white">
                {score}
                <span className="text-sm font-normal text-slate-400">/100</span>
              </div>
              <div className="text-[10px] uppercase tracking-wider text-slate-400">Trust Score</div>
            </div>
          )}
        </div>
        {verification?.summary && (
          <p className="mt-2.5 text-xs text-slate-300">{verification.summary}</p>
        )}
      </div>

      {/* 5-Layer Verification Scorecard */}
      {verification && verification.checks.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h4 className="mb-3 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" /> 5-Layer Semantic Audit
          </h4>
          <div className="space-y-2.5">
            {verification.checks.map((chk) => (
              <div key={chk.name} className="rounded-xl border border-slate-800/80 bg-slate-950/60 p-2.5">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                    {chk.status === "pass" && <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />}
                    {chk.status === "warn" && <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />}
                    {chk.status === "fail" && <ShieldAlert className="h-3.5 w-3.5 text-rose-400" />}
                    {chk.label}
                  </div>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                      chk.status === "pass"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : chk.status === "warn"
                          ? "bg-amber-500/15 text-amber-300"
                          : "bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {chk.status}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{chk.detail}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ML Intent & Feature Attribution */}
      {intent && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h4 className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <Cpu className="h-3.5 w-3.5 text-indigo-400" /> ML Intent & Security Gate
          </h4>
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-300">
              Predicted: <strong className="text-white">{intent.category}</strong>
              {intent.ambiguity_type ? ` (${intent.ambiguity_type})` : ""}
            </span>
            <span className="font-mono text-indigo-300">{Math.round(intent.confidence * 100)}% conf</span>
          </div>
          <div className="mt-2.5 space-y-1.5">
            {Object.entries(intent.probabilities).map(([cls, prob]) => (
              <div key={cls} className="grid grid-cols-[90px_1fr_40px] items-center gap-2 text-[11px]">
                <span className="text-slate-400">{cls}</span>
                <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full ${
                      cls === "adversarial" ? "bg-rose-500" : cls === "ambiguous" ? "bg-amber-400" : cls === "clear" ? "bg-emerald-400" : "bg-slate-400"
                    }`}
                    style={{ width: `${Math.round(prob * 100)}%` }}
                  />
                </div>
                <span className="text-right font-mono text-slate-300">{Math.round(prob * 100)}%</span>
              </div>
            ))}
          </div>
          {intent.attributions && intent.attributions.length > 0 && (
            <div className="mt-3">
              <p className="mb-1.5 text-[10px] uppercase tracking-wider text-slate-400">Top Feature Attributions</p>
              <div className="flex flex-wrap gap-1.5">
                {intent.attributions.map((attr, i) => (
                  <span
                    key={`${attr.feature}-${i}`}
                    className="rounded-md border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[10px] text-indigo-200"
                  >
                    {attr.feature} (+{attr.weight})
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Semantic Schema Linker */}
      {linked && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-2 flex items-center justify-between">
            <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
              <Database className="h-3.5 w-3.5 text-cyan-400" /> Schema RAG + FK Closure
            </h4>
            <span className="rounded-full bg-cyan-500/15 px-2 py-0.5 text-[10px] font-semibold text-cyan-300">
              -{linked.token_savings_pct}% prompt tokens
            </span>
          </div>
          <p className="mb-2 text-[11px] text-slate-400">
            Selected {linked.selected_tables.length} of {linked.total_tables} warehouse tables
            {linked.bridge_tables.length > 0 ? ` (${linked.bridge_tables.length} FK bridge)` : ""}.
          </p>
          <div className="flex flex-wrap gap-1.5">
            {linked.table_scores.map((m) => (
              <span
                key={m.table}
                className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                  m.reason === "fk_bridge"
                    ? "border-cyan-500/30 bg-cyan-500/10 text-cyan-200"
                    : "border-slate-700 bg-slate-800 text-slate-200"
                }`}
                title={`Score: ${m.score} (${m.reason})`}
              >
                {m.table}
                {m.reason === "fk_bridge" ? " · FK" : ""}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Pipeline Stage Trace */}
      {trace && trace.steps.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h4 className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <GitBranch className="h-3.5 w-3.5 text-purple-400" /> Execution Pipeline
          </h4>
          <div className="space-y-2">
            {trace.steps.map((step, i) => (
              <div key={`${step.stage}-${i}`} className="flex items-start justify-between gap-2 text-xs">
                <div className="flex items-start gap-2">
                  <Sparkles className="mt-0.5 h-3 w-3 shrink-0 text-indigo-400" />
                  <div>
                    <div className="font-medium text-slate-200">{step.stage}</div>
                    <div className="text-[11px] text-slate-400">{step.detail}</div>
                  </div>
                </div>
                <span className="shrink-0 font-mono text-[10px] text-slate-500">{step.duration_ms}ms</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
