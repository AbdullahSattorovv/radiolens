"""Export the logistic-regression demo data used by docs/index.html."""

import json
from pathlib import Path

from clinical_ai.conformal import SplitConformalTriage
from clinical_ai.data import load_breast_cancer_cohort
from clinical_ai.experiment import _split_selection_calibration_test, build_candidate_pipelines

cohort = load_breast_cancer_cohort()
x_sel, x_cal, x_test, y_sel, y_cal, y_test = _split_selection_calibration_test(
    cohort.features, cohort.target, 42
)
pipe = build_candidate_pipelines(42)[0][2].fit(x_sel, y_sel)
triage = SplitConformalTriage(0.08, class_conditional=True)
triage.fit(pipe.predict_proba(x_cal)[:, 1], y_cal)
scaler, model = pipe.named_steps["scaler"], pipe.named_steps["clf"]
prob = pipe.predict_proba(x_test)[:, 1]
data = {
    "names": cohort.feature_names,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "coef": model.coef_[0].tolist(),
    "intercept": float(model.intercept_[0]),
    "q": list(triage.q_by_class_),
    "cases": x_test.to_numpy().tolist(),
    "truth": y_test.tolist(),
    "expected": [[round(float(p), 6), d] for p, d in zip(prob, triage.triage_labels(prob))],
}
out = Path(__file__).parents[1] / "docs" / "demo-data.js"
out.write_text(f"const DEMO = {json.dumps(data, separators=(',', ':'))};\n", encoding="utf-8")
