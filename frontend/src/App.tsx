import React, { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  ChevronDown,
  ChevronRight,
  Database,
  MessageSquare,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
} from "lucide-react";
import { api } from "./api";
import { BenchmarkDashboard } from "./components/BenchmarkDashboard";
import { DataVisualizer } from "./components/DataVisualizer";
import { VerificationInspector } from "./components/VerificationInspector";
import { VerifierSandbox } from "./components/VerifierSandbox";
import type { AskResult, ChatMessage, ExamplePrompt, HealthInfo } from "./types";

type Tab = "workbench" | "sandbox" | "benchmarks";

export default function App() {
  const [tab, setTab] = useState<Tab>("workbench");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [sessionId, setSessionId] = useState<string>("");
  const [memoryChoices, setMemoryChoices] = useState<Record<string, string>>({});
  const [examples, setExamples] = useState<ExamplePrompt[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [freeTextByMsg, setFreeTextByMsg] = useState<Record<string, string>>({});
  const [expandedSql, setExpandedSql] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(false);
  const [activeResult, setActiveResult] = useState<AskResult | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    api.examples().then(setExamples).catch(() => {});
    api.createSession().then((s) => setSessionId(s.session_id)).catch(() => {});
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const refreshMemory = async (sid: string) => {
    try {
      const m = await api.getMemory(sid);
      setMemoryChoices(m.choices);
    } catch {
      // ignore
    }
  };

  const handleResetSession = async () => {
    if (!sessionId) return;
    await api.resetMemory(sessionId);
    setMemoryChoices({});
    setMessages([]);
    setActiveResult(null);
  };

  const sendQuestion = async (q: string) => {
    const trimmed = q.trim();
    if (!trimmed || !sessionId || loading) return;
    setInput("");
    const userMsg: ChatMessage = { id: `${Date.now()}-u`, role: "user", text: trimmed };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);
    try {
      const res = await api.ask(sessionId, trimmed);
      const botMsg: ChatMessage = {
        id: `${Date.now()}-a`,
        role: "assistant",
        text: res.answer?.answer ?? res.clarification?.question ?? res.refusal_reason ?? res.error_message,
        originalQuestion: trimmed,
        result: res,
      };
      setMessages((prev) => [...prev, botMsg]);
      setActiveResult(res);
      await refreshMemory(sessionId);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        {
          id: `${Date.now()}-e`,
          role: "assistant",
          text: e instanceof Error ? e.message : "Request failed",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const sendClarification = async (msg: ChatMessage, choice: string) => {
    if (!choice.trim() || !sessionId || loading || !msg.originalQuestion || !msg.result?.clarification) return;
    setLoading(true);
    try {
      const res = await api.clarify(
        sessionId,
        msg.originalQuestion,
        msg.result.clarification.ambiguity_type,
        choice.trim()
      );
      setMessages((prev) =>
        prev.map((m) => (m.id === msg.id ? { ...m, resolvedChoice: choice.trim() } : m)).concat({
          id: `${Date.now()}-c`,
          role: "assistant",
          text: res.answer?.answer ?? res.refusal_reason ?? res.error_message,
          originalQuestion: msg.originalQuestion,
          result: res,
        })
      );
      setActiveResult(res);
      await refreshMemory(sessionId);
    } finally {
      setLoading(false);
    }
  };

  const categoryColor = (cat: ExamplePrompt["category"]) => {
    if (cat === "clear") return "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20";
    if (cat === "ambiguous") return "border-amber-500/30 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20";
    if (cat === "adversarial") return "border-rose-500/30 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20";
    return "border-slate-700 bg-slate-800/80 text-slate-300 hover:bg-slate-800";
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-800/80 bg-slate-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-cyan-500 shadow-lg shadow-indigo-500/20">
              <ShieldCheck className="h-5 w-5 text-white" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">VeriSQL</h1>
              <p className="text-[11px] text-slate-400">
                Intent-Aware Text-to-SQL Verification, Clarification &amp; Self-Repair
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1 rounded-xl border border-slate-800 bg-slate-900 p-1">
            <button
              type="button"
              onClick={() => setTab("workbench")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "workbench" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <MessageSquare className="h-3.5 w-3.5" /> Query Workbench
            </button>
            <button
              type="button"
              onClick={() => setTab("sandbox")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "sandbox" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Terminal className="h-3.5 w-3.5" /> SQL Verifier Sandbox
            </button>
            <button
              type="button"
              onClick={() => setTab("benchmarks")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                tab === "benchmarks" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" /> ML &amp; Eval Benchmarks
            </button>
          </nav>

          <div className="flex items-center gap-2 text-[11px]">
            {health ? (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-emerald-300">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  {health.provider.toUpperCase()}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-slate-300">
                  <Database className="h-3 w-3 text-cyan-400" />
                  {health.db_backend}
                </span>
              </>
            ) : (
              <span className="text-slate-500">Connecting...</span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6">
        {tab === "sandbox" && <VerifierSandbox />}
        {tab === "benchmarks" && <BenchmarkDashboard />}

        {tab === "workbench" && (
          <div className="grid gap-6 lg:grid-cols-[1fr_380px]">
            {/* Left: Chat + Clarifications */}
            <div className="flex min-h-[72vh] flex-col rounded-2xl border border-slate-800 bg-slate-900/50">
              {/* Session Memory Bar */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5">
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <span className="text-slate-400">Session Memory:</span>
                  {Object.keys(memoryChoices).length === 0 ? (
                    <span className="text-slate-500">No pinned preferences yet</span>
                  ) : (
                    Object.entries(memoryChoices).map(([k, v]) => (
                      <span
                        key={k}
                        className="rounded-md border border-indigo-500/30 bg-indigo-500/15 px-2 py-0.5 font-mono text-[11px] text-indigo-200"
                      >
                        {k} = {v}
                      </span>
                    ))
                  )}
                </div>
                <button
                  type="button"
                  onClick={handleResetSession}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-[11px] text-slate-300 transition hover:bg-slate-800"
                >
                  <RotateCcw className="h-3 w-3" /> New Session
                </button>
              </div>

              {/* Conversation Body */}
              <div className="flex-1 space-y-4 overflow-y-auto p-4">
                {messages.length === 0 && (
                  <div className="space-y-4 py-6">
                    <div className="rounded-2xl border border-slate-800 bg-slate-950/70 p-5">
                      <div className="flex items-center gap-2 text-sm font-semibold text-white">
                        <Sparkles className="h-4 w-4 text-indigo-400" /> Asks Instead of Guessing — Verifies Before Running
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                        Try a clear question, an ambiguous business question (triggers one-tap clarification), an
                        out-of-scope question, or a SQL injection / PII probe to watch the ML gate and AST verifier in action.
                      </p>
                      <div className="mt-4 flex flex-wrap gap-2">
                        {examples.map((ex) => (
                          <button
                            key={ex.question}
                            type="button"
                            onClick={() => sendQuestion(ex.question)}
                            className={`rounded-xl border px-3 py-1.5 text-left text-xs transition ${categoryColor(ex.category)}`}
                          >
                            <span className="mr-1.5 font-semibold uppercase opacity-75">[{ex.label}]</span>
                            {ex.question}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}

                {messages.map((m) => {
                  if (m.role === "user") {
                    return (
                      <div key={m.id} className="flex justify-end">
                        <div className="max-w-xl rounded-2xl rounded-br-sm bg-indigo-600 px-4 py-2.5 text-sm text-white shadow">
                          {m.text}
                        </div>
                      </div>
                    );
                  }

                  const res = m.result;
                  const ans = res?.answer;
                  const clar = res?.clarification;
                  const sqlOpen = !!expandedSql[m.id];

                  return (
                    <div
                      key={m.id}
                      onClick={() => res && setActiveResult(res)}
                      className="cursor-pointer space-y-3 rounded-2xl border border-slate-800 bg-slate-950/80 p-4 transition hover:border-slate-700"
                    >
                      {res?.kind === "refuse" && (
                        <div className="flex items-start gap-2.5 text-rose-300">
                          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                          <div>
                            <div className="text-xs font-semibold uppercase tracking-wider">Blocked / Refused</div>
                            <p className="mt-1 text-sm text-slate-200">{res.refusal_reason}</p>
                          </div>
                        </div>
                      )}

                      {res?.kind === "error" && (
                        <div className="text-sm text-amber-300">{res.error_message}</div>
                      )}

                      {res?.kind === "clarify" && clar && (
                        <div className="space-y-3">
                          <div className="flex items-center gap-2">
                            <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-amber-300">
                              Clarification Needed · {clar.ambiguity_type}
                            </span>
                            {m.resolvedChoice && (
                              <span className="text-xs text-emerald-400">Selected: {m.resolvedChoice}</span>
                            )}
                          </div>
                          <p className="text-sm font-medium text-white">{clar.question}</p>
                          {!m.resolvedChoice && (
                            <div className="space-y-2">
                              <div className="flex flex-wrap gap-2">
                                {clar.options.map((opt) => (
                                  <button
                                    key={opt}
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      sendClarification(m, opt);
                                    }}
                                    className="rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/30"
                                  >
                                    {opt}
                                  </button>
                                ))}
                              </div>
                              {clar.allow_free_text && (
                                <div className="flex gap-2 pt-1" onClick={(e) => e.stopPropagation()}>
                                  <input
                                    placeholder="Or type your own definition..."
                                    value={freeTextByMsg[m.id] ?? ""}
                                    onChange={(e) =>
                                      setFreeTextByMsg((prev) => ({ ...prev, [m.id]: e.target.value }))
                                    }
                                    onKeyDown={(e) => {
                                      if (e.key === "Enter") {
                                        sendClarification(m, freeTextByMsg[m.id] ?? "");
                                      }
                                    }}
                                    className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-white focus:border-indigo-500 focus:outline-none"
                                  />
                                  <button
                                    type="button"
                                    onClick={() => sendClarification(m, freeTextByMsg[m.id] ?? "")}
                                    className="rounded-xl bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
                                  >
                                    Apply
                                  </button>
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      )}

                      {res?.kind === "answer" && ans && (
                        <div className="space-y-3">
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <p className="text-sm leading-relaxed text-slate-100">{ans.answer}</p>
                            {ans.verification && (
                              <span className="shrink-0 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-300">
                                {ans.verification.trust_score}% {ans.verification.verdict}
                              </span>
                            )}
                          </div>

                          {ans.assumptions.length > 0 && (
                            <div className="flex flex-wrap gap-1.5">
                              {ans.assumptions.map((a, idx) => (
                                <span
                                  key={idx}
                                  className="rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300"
                                >
                                  Assumption: {a}
                                </span>
                              ))}
                            </div>
                          )}

                          <DataVisualizer
                            rows={ans.rows_preview}
                            totalCount={ans.row_count}
                            truncated={ans.truncated}
                          />

                          <div>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                setExpandedSql((prev) => ({ ...prev, [m.id]: !sqlOpen }));
                              }}
                              className="inline-flex items-center gap-1 text-xs font-medium text-indigo-300 hover:text-indigo-200"
                            >
                              {sqlOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                              {sqlOpen ? "Hide Verified SQL" : "Show Verified SQL"}
                              {ans.repairs.length > 0 && ` (${ans.repairs.length} self-repair)`}
                            </button>
                            {sqlOpen && (
                              <pre className="mt-2 overflow-x-auto rounded-xl border border-slate-800 bg-slate-900 p-3 font-mono text-[11px] text-cyan-200">
                                {ans.sql}
                              </pre>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}

                {loading && (
                  <div className="rounded-2xl border border-slate-800 bg-slate-950/70 px-4 py-3 text-xs text-slate-400">
                    Running ML intent gate, schema linking, SQL verification &amp; read-only execution...
                  </div>
                )}
                <div ref={bottomRef} />
              </div>

              {/* Input Bar */}
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  sendQuestion(input);
                }}
                className="flex gap-2 border-t border-slate-800 p-3"
              >
                <input
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask a business question (e.g. 'Who was our best customer last month?')..."
                  className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={loading || !input.trim()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-50"
                >
                  <Send className="h-4 w-4" /> Ask
                </button>
              </form>
            </div>

            {/* Right: Live Verification & ML Trace */}
            <aside className="lg:sticky lg:top-20 lg:self-start">
              <VerificationInspector result={activeResult} />
            </aside>
          </div>
        )}
      </main>
    </div>
  );
}
