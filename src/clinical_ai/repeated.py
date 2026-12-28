"""Repeated-split comparison, so that conclusions do not rest on one lucky partition.

Run with: python -m clinical_ai.repeated --seeds 30
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from clinical_ai.conformal import SplitConformalTriage
from clinical_ai.data import load_breast_cancer_cohort
from clinical_ai.experiment import _split_selection_calibration_test, build_candidate_pipelines

BASELINE = "LogisticRegression"


def evaluate_split(seed: int, alpha: float = 0.08) -> dict:
    """Fit and score every candidate on one selection/calibration/test partition."""
    cohort = load_breast_cancer_cohort()
    x_sel, x_cal, x_test, y_sel, y_cal, y_test = _split_selection_calibration_test(
        cohort.features, cohort.target, seed
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    selection: dict[str, float] = {}
    rows: dict[str, dict] = {}
    for name, _, pipe in build_candidate_pipelines(seed):
        oof = cross_val_predict(pipe, x_sel, y_sel, cv=cv, method="predict_proba")[:, 1]
        selection[name] = brier_score_loss(y_sel, oof)
        fitted = clone(pipe).fit(x_sel, y_sel)
        cal_prob = fitted.predict_proba(x_cal)[:, 1]
        prob = fitted.predict_proba(x_test)[:, 1]
        row = {"brier": brier_score_loss(y_test, prob), "auroc": roc_auc_score(y_test, prob)}
        for label, conditional in (("marginal", False), ("classwise", True)):
            triage = SplitConformalTriage(alpha, conditional).fit(cal_prob, y_cal)
            sets = triage.predict_sets(prob)
            covered = np.array([y in s for y, s in zip(y_test, sets)])
            row[f"{label}_benign_coverage"] = covered[y_test == 0].mean()
            row[f"{label}_malignant_coverage"] = covered[y_test == 1].mean()
            row[f"{label}_referral"] = np.mean([len(s) != 1 for s in sets])
        rows[name] = {key: float(value) for key, value in row.items()}
    return {"winner": min(selection, key=selection.get), "rows": rows}


def summarize(splits: list[dict], alpha: float = 0.08) -> dict:
    seeds = len(splits)
    rows = {name: [split["rows"][name] for split in splits] for name in splits[0]["rows"]}
    wins: dict[str, int] = {}
    for split in splits:
        wins[split["winner"]] = wins.get(split["winner"], 0) + 1

    baseline = np.array([r["brier"] for r in rows[BASELINE]])
    models = {}
    for name, model_rows in rows.items():
        summary = {
            key: {
                "mean": round(float(np.mean([r[key] for r in model_rows])), 4),
                "std": round(float(np.std([r[key] for r in model_rows], ddof=1)), 4),
            }
            for key in model_rows[0]
        }
        difference = np.array([r["brier"] for r in model_rows]) - baseline
        summary["splits_with_lower_brier_than_logistic"] = int(np.sum(difference < 0))
        summary["times_selected"] = wins.get(name, 0)
        models[name] = summary
    return {"seeds": seeds, "alpha": alpha, "models": models}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out", default="artifacts/repeated_splits.json")
    args = parser.parse_args()
    report = summarize([evaluate_split(seed) for seed in range(args.seeds)])
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
