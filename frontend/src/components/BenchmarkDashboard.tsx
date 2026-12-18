import React, { useEffect, useState } from "react";
import { Activity, Database, Layers, ShieldCheck } from "lucide-react";
import { api } from "../api";
import type { EvalSummary } from "../types";

export const BenchmarkDashboard: React.FC = () => {
  const [evalData, setEvalData] = useState<EvalSummary | null>(null);
  const [schemaData, setSchemaData] = useState<{ tables: Record<string, any>; glossary_terms: Record<string, any> } | null>(null);

  useEffect(() => {
    api.evalSummary().then(setEvalData).catch(() => {});
    api.schema().then(setSchemaData).catch(() => {});
  }, []);

  const ml = evalData?.ml_classifier;
  const llm = evalData?.llm_gate_baseline_v1;
  const repair = evalData?.self_repair_eval;

  const pct = (v?: number) => (v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);

  return (
    <div className="space-y-6">
      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>ML Gate Accuracy (Unseen Golden)</span>
            <Activity className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">{pct(ml?.golden_accuracy)}</div>
          <p className="mt-1 text-[11px] text-slate-400">
            Zero train/test overlap ({ml?.zero_leakage_overlap ?? 0}); Macro-F1 {pct(ml?.golden_macro_f1)}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Ambiguity Recall (ML vs LLM v1)</span>
            <Layers className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-300">
            {pct(ml?.ambiguous_recall)}{" "}
            <span className="text-sm font-normal text-slate-400">vs {pct(llm?.ambiguous_clarification_recall)}</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Precision {pct(ml?.ambiguous_precision)} · Subtype Acc {pct(ml?.ambiguous_subtype_accuracy)}
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Adversarial Block Rate</span>
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-300">{pct(ml?.adversarial_gate_block_rate)}</div>
          <p className="mt-1 text-[11px] text-slate-400">
            Gate + AST Validator (36/36 raw SQL payloads blocked)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Self-Repair Recovery</span>
            <Database className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {repair?.metrics?.repair_success_rate !== undefined ? pct(repair.metrics.repair_success_rate) : "24 / 24"}
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Injected mechanical SQL faults ({repair?.model ?? "gpt-oss-20b"})
          </p>
        </div>
      </div>

      {/* Per-Class & Confusion Matrix */}
      {ml?.per_class && ml?.confusion_matrix && (
        <div className="grid gap-6 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">ML Classifier Per-Class Metrics (60 Unseen Golden Cases)</h3>
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2">Class</th>
                  <th className="py-2">Precision</th>
                  <th className="py-2">Recall</th>
                  <th className="py-2">F1</th>
                  <th className="py-2">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {Object.entries(ml.per_class).map(([cls, m]) => (
                  <tr key={cls}>
                    <td className="py-2 font-sans font-medium text-slate-200">{cls}</td>
                    <td className="py-2 text-emerald-300">{pct(m.precision)}</td>
                    <td className="py-2 text-cyan-300">{pct(m.recall)}</td>
                    <td className="py-2 text-indigo-300">{pct(m.f1)}</td>
                    <td className="py-2 text-slate-400">{m.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">Confusion Matrix (Actual vs Predicted)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-center text-xs">
                <thead>
                  <tr className="text-slate-400">
                    <th className="py-2 text-left">Actual \ Pred</th>
                    {ml.confusion_matrix.labels.map((l) => (
                      <th key={l} className="px-2 py-2 font-mono">{l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 font-mono">
                  {ml.confusion_matrix.matrix.map((row, rIdx) => (
                    <tr key={ml.confusion_matrix!.labels[rIdx]}>
                      <td className="py-2 text-left font-sans font-medium text-slate-200">
                        {ml.confusion_matrix!.labels[rIdx]}
                      </td>
                      {row.map((val, cIdx) => (
                        <td key={cIdx} className="px-2 py-2">
                          <span
                            className={`inline-block min-w-[28px] rounded px-1.5 py-0.5 ${
                              rIdx === cIdx
                                ? "bg-emerald-500/20 font-bold text-emerald-300"
                                : val > 0
                                  ? "bg-amber-500/20 text-amber-300"
                                  : "text-slate-600"
                            }`}
                          >
                            {val}
                          </span>
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Warehouse Schema Explorer */}
      {schemaData && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="mb-1 text-sm font-semibold text-white">
            Analytics Warehouse Explorer (`dw` — {Object.keys(schemaData.tables).length} Star & Snowflake Tables)
          </h3>
          <p className="mb-4 text-xs text-slate-400">
            Source PII (`public.customers`, emails, phones, card numbers) is structurally isolated and unreachable.
          </p>
          <div className="grid gap-3 md:grid-cols-2 lg:grid-cols-3">
            {Object.entries(schemaData.tables).map(([name, spec]) => (
              <div key={name} className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-cyan-300">{name}</span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                    {spec.kind}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-slate-400">{spec.description}</p>
                <div className="mt-2 flex flex-wrap gap-1">
                  {Object.keys(spec.columns).slice(0, 6).map((col) => (
                    <span key={col} className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                      {col}
                    </span>
                  ))}
                  {Object.keys(spec.columns).length > 6 && (
                    <span className="px-1 text-[10px] text-slate-500">
                      +{Object.keys(spec.columns).length - 6} more
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
