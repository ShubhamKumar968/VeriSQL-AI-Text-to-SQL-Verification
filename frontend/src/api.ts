import type { AskResult, EvalSummary, ExamplePrompt, HealthInfo, VerificationReport } from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthInfo>("/api/health"),
  examples: () => jsonFetch<ExamplePrompt[]>("/api/examples/categorized"),
  createSession: () => jsonFetch<{ session_id: string }>("/api/sessions", { method: "POST" }),
  getMemory: (sid: string) => jsonFetch<{ session_id: string; choices: Record<string, string> }>(`/api/sessions/${sid}/memory`),
  resetMemory: (sid: string) => jsonFetch<{ session_id: string; choices: Record<string, string> }>(`/api/sessions/${sid}/reset`, { method: "POST" }),
  ask: (session_id: string, question: string) =>
    jsonFetch<AskResult>("/api/ask", { method: "POST", body: JSON.stringify({ session_id, question }) }),
  clarify: (session_id: string, original_question: string, ambiguity_type: string, choice: string) =>
    jsonFetch<AskResult>("/api/clarify", {
      method: "POST",
      body: JSON.stringify({ session_id, original_question, ambiguity_type, choice }),
    }),
  verifySql: (question: string, sql: string) =>
    jsonFetch<VerificationReport>("/api/verify", { method: "POST", body: JSON.stringify({ question, sql }) }),
  schema: () => jsonFetch<{ schema: string; model: Record<string, unknown>; tables: Record<string, any>; glossary_terms: Record<string, any> }>("/api/schema"),
  evalSummary: () => jsonFetch<EvalSummary>("/api/eval/summary"),
};
