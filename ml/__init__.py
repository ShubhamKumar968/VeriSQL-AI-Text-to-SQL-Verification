"""VeriSQL Machine Learning & Semantic Verification Engine.

Modules:
  - intent_classifier: Calibrated TF-IDF + engineered-feature classifier for
    clear / ambiguous / out_of_scope / adversarial routing + ambiguity subtype + token attribution.
  - schema_linker: Semantic Schema RAG + Star/Snowflake FK graph closure.
  - verifier: 5-layer AST + Business-Rule + Query-Plan + Post-Execution Trust Scorer.
  - local_llm: Zero-key local hybrid provider for offline/deterministic execution.
"""
from ml.intent_classifier import IntentClassifier, IntentPrediction
from ml.schema_linker import LinkedSchema, SchemaLinker
from ml.verifier import VerificationCheck, VerificationReport, verify_query

__all__ = [
    "IntentClassifier",
    "IntentPrediction",
    "LinkedSchema",
    "SchemaLinker",
    "VerificationCheck",
    "VerificationReport",
    "verify_query",
]
