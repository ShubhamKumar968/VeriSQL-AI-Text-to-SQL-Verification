import React, { useMemo, useState } from "react";
import { BarChart3, Table2 } from "lucide-react";

interface Props {
  rows: Record<string, unknown>[];
  totalCount: number;
  truncated: boolean;
}

export const DataVisualizer: React.FC<Props> = ({ rows, totalCount, truncated }) => {
  const [view, setView] = useState<"both" | "table">("both");

  const columns = useMemo(() => (rows.length > 0 ? Object.keys(rows[0]) : []), [rows]);

  const chartSpec = useMemo(() => {
    if (rows.length < 2 || columns.length < 2) return null;
    const labelCol = columns.find((c) => typeof rows[0][c] === "string") ?? columns[0];
    const numCol = columns.find((c) => c !== labelCol && typeof rows[0][c] === "number" && !c.endsWith("_id"));
    if (!numCol) return null;
    const items = rows.slice(0, 10).map((r) => ({
      label: String(r[labelCol] ?? ""),
      value: Number(r[numCol] ?? 0),
    }));
    const maxVal = Math.max(...items.map((i) => Math.abs(i.value)), 1);
    return { labelCol, numCol, items, maxVal };
  }, [rows, columns]);

  if (rows.length === 0) {
    return (
      <div className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2 text-xs text-slate-400">
        Query executed cleanly with 0 rows returned.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-xs text-slate-400">
        <span>
          Showing {rows.length} of {totalCount} row{totalCount === 1 ? "" : "s"}
          {truncated ? " (safety row cap reached)" : ""}
        </span>
        {chartSpec && (
          <div className="flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900 p-0.5">
            <button
              type="button"
              onClick={() => setView("both")}
              className={`flex items-center gap-1 rounded px-2 py-0.5 text-[11px] transition ${
                view === "both" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-3 w-3" /> Chart + Table
            </button>
            <button
              type="button"
              onClick={() => setView("table")}
              className={`flex items-center gap-1 rounded px-2 py-0.5 text-[11px] transition ${
                view === "table" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Table2 className="h-3 w-3" /> Table Only
            </button>
          </div>
        )}
      </div>

      {chartSpec && view === "both" && (
        <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3">
          <div className="mb-2 flex items-center justify-between text-[11px] uppercase tracking-wider text-slate-400">
            <span>{chartSpec.numCol.replace(/_/g, " ")}</span>
            <span>by {chartSpec.labelCol.replace(/_/g, " ")}</span>
          </div>
          <div className="space-y-2">
            {chartSpec.items.map((item, idx) => {
              const pct = Math.max(2, Math.round((Math.abs(item.value) / chartSpec.maxVal) * 100));
              const isMoney = /usd|revenue|mrr|price/i.test(chartSpec.numCol);
              const formatted = isMoney
                ? `$${item.value.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
                : item.value.toLocaleString();
              return (
                <div key={`${item.label}-${idx}`} className="grid grid-cols-[130px_1fr_80px] items-center gap-2 text-xs">
                  <span className="truncate text-slate-300" title={item.label}>
                    {item.label}
                  </span>
                  <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-emerald-400 transition-all duration-500"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                  <span className="text-right font-mono text-[11px] text-slate-200">{formatted}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/80">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-slate-800 bg-slate-900/90 text-[11px] uppercase tracking-wider text-slate-400">
            <tr>
              {columns.map((c) => (
                <th key={c} className="whitespace-nowrap px-3 py-2 font-medium">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {rows.map((row, i) => (
              <tr key={i} className="hover:bg-slate-900/50">
                {columns.map((c) => {
                  const val = row[c];
                  return (
                    <td key={c} className="whitespace-nowrap px-3 py-1.5 font-mono text-[11px] text-slate-200">
                      {val === null || val === undefined ? <span className="text-slate-500">NULL</span> : String(val)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
