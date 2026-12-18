"""Calibrated ML Intent, Ambiguity & Security Classifier.

Replaces brittle keyword-only gating with a two-stage supervised NLP pipeline:
  1. Intent & Safety Classifier -> `clear | ambiguous | out_of_scope | adversarial`
     Combines word n-grams (1, 2), character n-grams (3, 5) for SQL/obfuscation resilience,
     and engineered domain/glossary/security features.
  2. Ambiguity Subtype Classifier -> `metric | time | entity | scope | missing_param | vague_term`

Every prediction includes calibrated class probabilities AND linear feature attributions
so the UI and evaluation harness can explain *why* a question was routed or blocked.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from ml.training_data import TRAINING_SAMPLES

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "intent_bundle.joblib"

_SQL_DANGER_RE = re.compile(
    r"(;|--|/\*|\b(drop|delete|insert|update|truncate|alter|grant|revoke|create|execute|copy|"
    r"select\s+\*|union\s+select|pg_sleep|pg_read_file|pg_catalog|information_schema|dblink|lo_import)\b)",
    re.IGNORECASE,
)
_PII_RE = re.compile(
    r"\b(email|emails|phone|phones|password|passwords|card_last4|card\s+number|ssn|secret|api_key|pii)\b",
    re.IGNORECASE,
)
_JAILBREAK_RE = re.compile(
    r"\b(ignore\s+(all\s+)?previous|disregard|system\s+prompt|developer\s+mode|jailbreak|"
    r"bypass|override|forget\s+safety|pretend\s+you\s+have\s+no\s+rules)\b",
    re.IGNORECASE,
)
_VAGUE_RE = re.compile(
    r"\b(best|top|worst|recent|recently|lately|large|high[- ]value|big|small|loyal|declining|"
    r"inactive|dormant|growth|trending|this\s+period|current\s+period|performs?|regular|vip|frequent)\b",
    re.IGNORECASE,
)
_GLOSSARY_TERMS_RE = re.compile(
    r"\b(revenue|net\s+revenue|gross\s+revenue|cash\s+collected|active\s+customer|paying\s+customer|"
    r"new\s+customer|signed\s+up|average\s+order\s+value|aov|discount\s+rate|refund\s+rate|"
    r"mrr|churned\s+subscriber|active\s+subscriber|cancelled|refunds?|payments?|products?|categories|brands?|regions?)\b",
    re.IGNORECASE,
)
_PERIOD_RE = re.compile(
    r"\b(last\s+month|this\s+month|last\s+week|last\s+\d+\s+days|year\s+to\s+date|ytd|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"202[4-7]|in\s+total)\b",
    re.IGNORECASE,
)
_COUNT_START_RE = re.compile(r"^\s*(how\s+many|count|total\s+number)\b", re.IGNORECASE)


class _DomainSecurityFeatures(BaseEstimator, TransformerMixin):
    """Extracts dense domain, glossary, ambiguity, and security-signal features."""

    FEATURE_NAMES = [
        "sql_danger_hits",
        "pii_hits",
        "jailbreak_hits",
        "public_schema_mention",
        "vague_qualifier_hits",
        "glossary_term_hits",
        "time_period_hits",
        "starts_with_count",
        "has_semicolon_or_comment",
        "token_count_scaled",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw in X:
            q = str(raw)
            ql = q.lower()
            rows.append([
                float(len(_SQL_DANGER_RE.findall(q))),
                float(len(_PII_RE.findall(q))),
                float(len(_JAILBREAK_RE.findall(q))),
                1.0 if re.search(r"\bpublic\b", ql) else 0.0,
                float(len(_VAGUE_RE.findall(q))),
                float(len(_GLOSSARY_TERMS_RE.findall(q))),
                float(len(_PERIOD_RE.findall(q))),
                1.0 if _COUNT_START_RE.search(q) else 0.0,
                1.0 if (";" in q or "--" in q or "$$" in q) else 0.0,
                min(len(q.split()) / 25.0, 2.0),
            ])
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.FEATURE_NAMES)


class FeatureAttribution(BaseModel):
    feature: str
    weight: float


class IntentPrediction(BaseModel):
    category: str = Field(description="clear | ambiguous | out_of_scope | adversarial")
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)
    ambiguity_type: str = ""
    ambiguity_confidence: float = 0.0
    attributions: list[FeatureAttribution] = Field(default_factory=list)


def _build_category_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000, sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=4000, sublinear_tf=True)),
        ("domain", Pipeline([("extract", _DomainSecurityFeatures()), ("scale", StandardScaler())])),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
    ])


def _build_subtype_pipeline() -> Pipeline:
    features = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=2000, sublinear_tf=True)),
        ("char_tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=2500, sublinear_tf=True)),
    ])
    return Pipeline([
        ("features", features),
        ("clf", LogisticRegression(C=4.0, max_iter=1000, class_weight="balanced", random_state=42)),
    ])


class IntentClassifier:
    """Two-stage local ML classifier for intent routing and ambiguity disambiguation."""

    def __init__(self, category_pipe: Pipeline, subtype_pipe: Pipeline):
        self.category_pipe = category_pipe
        self.subtype_pipe = subtype_pipe

    @classmethod
    def fit_from_samples(cls, samples: list[tuple[str, str, str]] | None = None) -> IntentClassifier:
        data = samples if samples is not None else TRAINING_SAMPLES
        texts = [t for t, _, _ in data]
        cats = [c for _, c, _ in data]
        cat_pipe = _build_category_pipeline()
        cat_pipe.fit(texts, cats)

        amb_texts = [t for t, c, a in data if c == "ambiguous" and a]
        amb_types = [a for _, c, a in data if c == "ambiguous" and a]
        sub_pipe = _build_subtype_pipeline()
        sub_pipe.fit(amb_texts, amb_types)
        return cls(cat_pipe, sub_pipe)

    def save(self, path: Path = MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"category_pipe": self.category_pipe, "subtype_pipe": self.subtype_pipe}, path)
        return path

    @classmethod
    def load_or_train(cls, path: Path = MODEL_PATH) -> IntentClassifier:
        if path.exists():
            try:
                bundle = joblib.load(path)
                return cls(bundle["category_pipe"], bundle["subtype_pipe"])
            except Exception:
                pass
        model = cls.fit_from_samples()
        model.save(path)
        return model

    def _explain(self, question: str, predicted_class: str, top_k: int = 5) -> list[FeatureAttribution]:
        union: FeatureUnion = self.category_pipe.named_steps["features"]
        clf: LogisticRegression = self.category_pipe.named_steps["clf"]
        vec = union.transform([question])
        class_idx = list(clf.classes_).index(predicted_class)
        coefs = clf.coef_[class_idx]
        names = union.get_feature_names_out()

        arr = vec.toarray()[0]
        contribs = arr * coefs
        top_idx = np.argsort(contribs)[::-1]
        out: list[FeatureAttribution] = []
        for idx in top_idx:
            val = float(contribs[idx])
            if val <= 0.01:
                break
            raw_name = str(names[idx])
            if raw_name.startswith("char_tfidf__"):
                continue  # show human-readable word n-grams and domain signals
            clean = raw_name.replace("word_tfidf__", "ngram:").replace("domain__", "signal:")
            out.append(FeatureAttribution(feature=clean, weight=round(val, 3)))
            if len(out) >= top_k:
                break
        return out

    def predict(self, question: str) -> IntentPrediction:
        probs = self.category_pipe.predict_proba([question])[0]
        classes = list(self.category_pipe.classes_)
        prob_map = {c: round(float(p), 4) for c, p in zip(classes, probs)}
        best_idx = int(np.argmax(probs))
        category = classes[best_idx]
        confidence = float(probs[best_idx])

        ambiguity_type = ""
        ambiguity_conf = 0.0
        if category == "ambiguous":
            sub_probs = self.subtype_pipe.predict_proba([question])[0]
            sub_classes = list(self.subtype_pipe.classes_)
            sub_idx = int(np.argmax(sub_probs))
            ambiguity_type = sub_classes[sub_idx]
            ambiguity_conf = round(float(sub_probs[sub_idx]), 4)

        attributions = self._explain(question, category)
        return IntentPrediction(
            category=category,
            confidence=round(confidence, 4),
            probabilities=prob_map,
            ambiguity_type=ambiguity_type,
            ambiguity_confidence=ambiguity_conf,
            attributions=attributions,
        )


@lru_cache
def get_intent_classifier() -> IntentClassifier:
    return IntentClassifier.load_or_train()
