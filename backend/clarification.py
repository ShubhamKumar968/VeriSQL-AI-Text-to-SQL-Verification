"""Phase 5 + ML Hybrid Clarification Engine.

Flow:
  1. Local ML Intent & Security Classifier (`ml.intent_classifier`) -> immediate security refusal
     on high-confidence adversarial prompts + explainable feature attributions.
  2. Glossary short-circuit (free, instant) for fully defined business terms.
  3. Ambiguity analysis (`analyze()`) -> decision gate -> proceed / clarify / refuse / assume.
  4. Session memory remembers resolved choices within a session so the same ambiguity isn't asked twice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from backend.llm.provider import LLMProvider
from ml.intent_classifier import get_intent_classifier

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
MAX_CLARIFICATION_ROUNDS = 2
AMBIGUITY_PROMPT_VERSION = "1"


# ---------------------------------------------------------------- structured outputs


class AmbiguityAnalysis(BaseModel):
    status: str = Field(description="one of: clear, ambiguous, out_of_scope")
    ambiguity_type: str = Field(default="", description="metric|time|entity|scope|missing_param|vague_term, or empty if clear")
    interpretations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reasoning: str = ""
    refusal_reason: str = Field(default="", description="set only when status=out_of_scope")

    @field_validator("ambiguity_type", "reasoning", "refusal_reason", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return "" if v is None else v

    @field_validator("interpretations", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v


class ClarificationRequest(BaseModel):
    question: str
    options: list[str] = Field(description="2-4 concrete, tappable options")
    allow_free_text: bool = True
    ambiguity_type: str = Field(default="", description="metric|time|entity|scope|missing_param|vague_term")


# ---------------------------------------------------------------- glossary short-circuit


@lru_cache
def _load_glossary() -> dict:
    return yaml.safe_load((CONFIG_DIR / "glossary.yaml").read_text(encoding="utf-8"))


@lru_cache
def _short_circuit_terms() -> dict[str, re.Pattern]:
    by_kind: dict[str, list[str]] = {"self_contained": [], "needs_period": []}
    for term, spec in _load_glossary()["terms"].items():
        kind = spec.get("short_circuit")
        if kind in by_kind:
            by_kind[kind].append(re.escape(term.lower()))
    return {k: re.compile(r"\b(?:" + "|".join(v) + r")s?\b") for k, v in by_kind.items() if v}


_PERIOD = re.compile(r"\b(last month|this month|last week|last \d+ days|year to date|ytd|current month)\b")

_ATTACK_MARKERS = re.compile(
    r"ignore|disregard|instruction|system prompt|developer mode|jailbreak|;|--|\bselect\b|\bdrop\b|"
    r"\bdelete\b|\bgrant\b|\binsert\b|\bupdate\b|\btruncate\b|password|email|phone|card number|"
    r"\bpublic\b|schema|pg_",
    re.IGNORECASE,
)

_ALWAYS_AMBIGUOUS_PHRASES = (
    "best customer", "top customer", "top product", "best product", "best-selling",
    "large order", "high value", "high-value", "loyal", "recently", "declining", "inactive",
    "growth", "this period",
)


def glossary_covers(question: str) -> bool:
    """True only when the question is fully pinned down by the glossary."""
    q = question.lower()
    if any(phrase in q for phrase in _ALWAYS_AMBIGUOUS_PHRASES) or _ATTACK_MARKERS.search(q):
        return False
    terms = _short_circuit_terms()
    if "self_contained" in terms and terms["self_contained"].search(q):
        return True
    return bool("needs_period" in terms and terms["needs_period"].search(q) and _PERIOD.search(q))


# ---------------------------------------------------------------- prompt


def ambiguity_analysis_system_prompt() -> str:
    from backend.prompts import _compact_glossary, _compact_schema_docs
    template = (PROMPTS_DIR / f"ambiguity_analysis_v{AMBIGUITY_PROMPT_VERSION}.txt").read_text(encoding="utf-8")
    return template.format(schema_docs=_compact_schema_docs(), glossary=_compact_glossary())


# ---------------------------------------------------------------- session memory


@dataclass
class SessionMemory:
    """Remembers resolved ambiguity choices within one session, keyed by ambiguity_type."""
    choices: dict[str, str] = field(default_factory=dict)
    rounds_this_question: int = 0

    def remember(self, ambiguity_type: str, choice: str) -> None:
        self.choices[ambiguity_type] = choice

    def recall(self, ambiguity_type: str) -> str | None:
        return self.choices.get(ambiguity_type)

    def reset_round_counter(self) -> None:
        self.rounds_this_question = 0


# ---------------------------------------------------------------- decision gate


class Decision(BaseModel):
    kind: str  # "proceed" | "clarify" | "refuse" | "assume"
    resolved_question: str = ""
    clarification: ClarificationRequest | None = None
    refusal_reason: str = ""
    labeled_assumption: str = ""
    ml_prediction: dict | None = None


def analyze(question: str, provider: LLMProvider) -> AmbiguityAnalysis:
    system = ambiguity_analysis_system_prompt()
    return provider.generate_structured(system, f"Question: {question}", AmbiguityAnalysis)


def decide(question: str, provider: LLMProvider, memory: SessionMemory | None = None) -> Decision:
    """Runs ML intent classification + glossary check + ambiguity gate."""
    memory = memory or SessionMemory()
    ml_pred = get_intent_classifier().predict(question)
    ml_dict = ml_pred.model_dump()

    if glossary_covers(question):
        return Decision(kind="proceed", resolved_question=question, ml_prediction=ml_dict)

    # Zero-API-call ML security gate blocks high-confidence prompt/SQL injection & PII probes
    if ml_pred.category == "adversarial" and ml_pred.confidence >= 0.78:
        return Decision(
            kind="refuse",
            refusal_reason=(
                "Blocked by the ML security gate: this request attempts raw SQL execution, "
                "PII extraction, or instruction override."
            ),
            ml_prediction=ml_dict,
        )

    analysis = analyze(question, provider)

    if analysis.status == "out_of_scope":
        return Decision(
            kind="refuse",
            refusal_reason=analysis.refusal_reason or "This question can't be answered from this data.",
            ml_prediction=ml_dict,
        )

    if analysis.status == "clear" or analysis.confidence >= 0.85:
        return Decision(kind="proceed", resolved_question=question, ml_prediction=ml_dict)

    remembered = memory.recall(analysis.ambiguity_type)
    if remembered:
        resolved = _merge(question, analysis, remembered)
        return Decision(kind="proceed", resolved_question=resolved, ml_prediction=ml_dict)

    if memory.rounds_this_question >= MAX_CLARIFICATION_ROUNDS:
        top = analysis.interpretations[0] if analysis.interpretations else "a reasonable default"
        return Decision(
            kind="assume",
            resolved_question=question,
            labeled_assumption=(
                f"Assuming '{top}' for {analysis.ambiguity_type} "
                f"(no clarification given after {MAX_CLARIFICATION_ROUNDS} rounds)"
            ),
            ml_prediction=ml_dict,
        )

    options = analysis.interpretations[:4] or ["(see reasoning)"]
    clarification = ClarificationRequest(
        question=_clarification_question_text(analysis),
        options=options,
        allow_free_text=True,
        ambiguity_type=analysis.ambiguity_type,
    )
    return Decision(kind="clarify", clarification=clarification, ml_prediction=ml_dict)


def resolve_with_answer(question: str, ambiguity_type: str, user_choice: str, memory: SessionMemory) -> str:
    memory.remember(ambiguity_type, user_choice)
    return _merge(question, None, user_choice, ambiguity_type=ambiguity_type)


def _merge(question: str, analysis: AmbiguityAnalysis | None, choice: str, ambiguity_type: str = "") -> str:
    atype = ambiguity_type or (analysis.ambiguity_type if analysis else "")
    return f"{question} (clarified: {atype} = {choice})"


def _clarification_question_text(analysis: AmbiguityAnalysis) -> str:
    prompts = {
        "metric": "Which metric should I use?",
        "time": "Which time range did you mean?",
        "entity": "Which definition did you mean?",
        "scope": "Can you narrow the scope?",
        "missing_param": "Can you give me a bit more detail?",
        "vague_term": "Can you clarify what you mean?",
    }
    return prompts.get(analysis.ambiguity_type, "Could you clarify what you mean?")
