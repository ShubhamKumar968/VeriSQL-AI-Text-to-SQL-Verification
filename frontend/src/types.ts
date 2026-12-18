export interface HealthInfo {
  status: string;
  provider: string;
  db_backend: string;
  ml_model_ready: boolean;
}

export interface ExamplePrompt {
  label: string;
  category: "clear" | "ambiguous" | "out_of_scope" | "adversarial";
  question: string;
}

export interface VerificationCheck {
  name: string;
  label: string;
  status: "pass" | "warn" | "fail";
  detail: string;
  weight: number;
}

export interface VerificationReport {
  trust_score: number;
  verdict: "VERIFIED" | "VERIFIED_WITH_WARNINGS" | "REPAIRED" | "BLOCKED";
  safe_sql: string;
  checks: VerificationCheck[];
  warnings: string[];
  summary: string;
}

export interface FeatureAttribution {
  feature: string;
  weight: number;
}

export interface IntentPrediction {
  category: string;
  confidence: number;
  probabilities: Record<string, number>;
  ambiguity_type: string;
  ambiguity_confidence: number;
  attributions: FeatureAttribution[];
}

export interface TableMatch {
  table: string;
  score: number;
  reason: string;
}

export interface LinkedSchema {
  selected_tables: string[];
  bridge_tables: string[];
  table_scores: TableMatch[];
  total_tables: number;
  token_savings_pct: number;
}

export interface TraceStep {
  stage: string;
  status: string;
  duration_ms: number;
  detail: string;
}

export interface PipelineTrace {
  intent?: IntentPrediction | null;
  linked_schema?: LinkedSchema | null;
  steps: TraceStep[];
  total_duration_ms: number;
  db_backend: string;
  llm_provider: string;
}

export interface RepairAttempt {
  sql: string;
  error: string;
  stage: string;
}

export interface FinalAnswer {
  answer: string;
  sql: string;
  rows_preview: Record<string, unknown>[];
  assumptions: string[];
  clarification_involved: boolean;
  row_count: number;
  truncated: boolean;
  repairs: RepairAttempt[];
  verification?: VerificationReport | null;
}

export interface ClarificationRequest {
  question: string;
  options: string[];
  allow_free_text: boolean;
  ambiguity_type: string;
}

export interface AskResult {
  kind: "answer" | "clarify" | "refuse" | "error";
  answer?: FinalAnswer | null;
  clarification?: ClarificationRequest | null;
  refusal_reason: string;
  error_message: string;
  trace?: PipelineTrace | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  originalQuestion?: string;
  result?: AskResult;
  resolvedChoice?: string;
}

export interface EvalSummary {
  ml_classifier: {
    train_samples?: number;
    golden_eval_samples?: number;
    zero_leakage_overlap?: number;
    cv_5fold_accuracy?: number;
    golden_accuracy?: number;
    golden_macro_f1?: number;
    adversarial_gate_block_rate?: number;
    ambiguous_recall?: number;
    ambiguous_precision?: number;
    ambiguous_subtype_accuracy?: number;
    per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
    confusion_matrix?: { labels: string[]; matrix: number[][] };
  };
  llm_gate_baseline_v1: Record<string, number>;
  self_repair_eval: {
    provider: string;
    model: string;
    metrics: Record<string, number>;
  };
}
