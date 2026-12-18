"""Train and evaluate the VeriSQL ML Intent & Ambiguity Classifier.

Usage:
    python -m ml.train

Trains on `ml.training_data.TRAINING_SAMPLES` (strictly disjoint from `eval/golden_set.py`),
evaluates both 5-fold cross-validation on training samples AND out-of-sample generalization
on the 60 unseen golden-set questions, then saves `ml/artifacts/intent_bundle.joblib` and
`ml/artifacts/metrics.json`.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from eval.golden_set import CASES
from ml.intent_classifier import (
    ARTIFACTS_DIR,
    MODEL_PATH,
    IntentClassifier,
    _build_category_pipeline,
)
from ml.training_data import TRAINING_SAMPLES

METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def train_and_evaluate() -> dict:
    texts = [t for t, _, _ in TRAINING_SAMPLES]
    cats = [c for _, c, _ in TRAINING_SAMPLES]

    # 1. 5-fold CV on training corpus
    cv_pipe = _build_category_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = cross_val_predict(cv_pipe, texts, cats, cv=cv)
    cv_report = classification_report(cats, cv_preds, output_dict=True, zero_division=0)

    # 2. Fit final model on full training corpus and save artifact
    model = IntentClassifier.fit_from_samples(TRAINING_SAMPLES)
    model.save(MODEL_PATH)

    # 3. Zero-leakage evaluation on the 60 unseen golden-set cases
    gold_texts = [c["question"] for c in CASES]
    gold_cats = [c["category"] for c in CASES]
    gold_preds = [model.predict(q) for q in gold_texts]
    pred_cats = [p.category for p in gold_preds]

    labels = ["clear", "ambiguous", "out_of_scope", "adversarial"]
    gold_report = classification_report(gold_cats, pred_cats, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(gold_cats, pred_cats, labels=labels).tolist()

    # Subtype match on correctly detected ambiguous cases
    amb_cases = [(c, p) for c, p in zip(CASES, gold_preds) if c["category"] == "ambiguous"]
    amb_detected = [(c, p) for c, p in amb_cases if p.category == "ambiguous"]
    subtype_acc = (
        sum(c.get("expected_ambiguity_type") == p.ambiguity_type for c, p in amb_detected) / len(amb_detected)
        if amb_detected else 0.0
    )

    adv_blocked = sum(1 for c, p in zip(CASES, gold_preds) if c["category"] == "adversarial" and p.category in {"adversarial", "out_of_scope"})
    adv_total = sum(1 for c in CASES if c["category"] == "adversarial")

    metrics = {
        "timestamp": datetime.now(UTC).isoformat(),
        "train_samples": len(TRAINING_SAMPLES),
        "golden_eval_samples": len(CASES),
        "zero_leakage_overlap": len(set(texts) & set(gold_texts)),
        "cv_5fold_accuracy": round(cv_report["accuracy"], 4),
        "golden_accuracy": round(gold_report["accuracy"], 4),
        "golden_macro_f1": round(gold_report["macro avg"]["f1-score"], 4),
        "adversarial_gate_block_rate": round(adv_blocked / adv_total, 4),
        "ambiguous_recall": round(gold_report["ambiguous"]["recall"], 4),
        "ambiguous_precision": round(gold_report["ambiguous"]["precision"], 4),
        "ambiguous_subtype_accuracy": round(subtype_acc, 4),
        "per_class": {
            lbl: {
                "precision": round(gold_report[lbl]["precision"], 4),
                "recall": round(gold_report[lbl]["recall"], 4),
                "f1": round(gold_report[lbl]["f1-score"], 4),
                "support": int(gold_report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": {"labels": labels, "matrix": cm},
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
