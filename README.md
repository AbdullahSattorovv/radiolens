# radiolens: Calibrated Risk Modeling and Conformal Triage

[![CI](https://github.com/AbdullahSattorovv/radiolens/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdullahSattorovv/radiolens/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

A reproducible research-engineering demonstration of clinical risk modeling with probability calibration, decision-curve analysis, subgroup auditing, Monte Carlo dropout, and split-conformal referral. The example uses the public Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn.

**[Live demo](https://abdullahsattorovv.github.io/radiolens/)**

## Web app

- Chest X-ray screening (18 findings) that runs fully in the browser with ONNX Runtime Web
- Occlusion heatmaps showing which regions drive a score
- Stability check with a "needs review" flag when small image changes move a score across the threshold
- Robustness test: rotate, blur or add noise, then rescore
- Slots for MRI, CT, ultrasound, fracture, skin and retina weights, with a sample X-ray to try
- Local ONNX loading for the other classifiers (only chest X-ray weights are bundled)
- Input check for colour images, model card and JSON report export

Built with React and Vite. The chest model is a pretrained third-party network, credited in [NOTICE](NOTICE). See [web/](web/) to add models.

The repository also holds a tabular clinical-risk benchmark, described below.

> **Scope:** This project is for research and engineering demonstration. It is not a medical device and must not be used to make clinical decisions. The benchmark is small, retrospective, and has no external validation.

## Experimental design

The default benchmark makes one stratified split with a fixed seed:

1. **60% model selection:** Candidate pipelines are ranked by out-of-fold Brier score from stratified cross-validation. Imputation, scaling, and any probability calibration are fitted within each fold.
2. **20% conformal calibration:** The selected pipeline predicts this reserved split; its labels are used only to set the split-conformal score threshold.
3. **20% final test:** This split is kept out of model selection, threshold selection, and conformal calibration. The selected model's test metrics, decision curve, subgroup audit, coverage, and referral rate are reported here.

The candidate test metrics are included as descriptive comparisons. Treat the selected model's held-out estimates as the primary result; the test set is small, and its bootstrap intervals do not account for model-fitting, model-selection, or dataset-shift uncertainty. This is a single-split evaluation, not nested cross-validation or external validation.

## Methods

- **Reproducible inference:** MC-dropout masks are seeded and shared across a batch, so a patient gets the same probability on every call, whatever else is in the request.
- **Leakage-aware pipelines:** Median imputation and standardization are inside scikit-learn pipelines. Sigmoid and isotonic calibration use cross-validation inside the corresponding candidate pipeline.
- **Candidate models:** Logistic regression, calibrated logistic regression, random forest with isotonic calibration, histogram gradient boosting with sigmoid calibration, and a PyTorch residual MLP with Monte Carlo dropout.
- **Evaluation:** AUROC, AUPRC, Brier score, log loss, expected calibration error, specificity at a target sensitivity, stratified bootstrap intervals, and decision-curve net benefit.
- **Operating threshold:** The 95%-sensitivity threshold is chosen from the selection split's out-of-fold predictions, then applied unchanged to the test set.
- **Subgroup audit:** Metrics are reported across tertiles of the first feature (`mean radius` in this dataset). Small subgroup counts are shown in the JSON report and should guide caution, not claims of stable subgroup effects.
- **Selective prediction:** Split conformal prediction with one threshold per class returns a single label or `refer_clinician`. The finite-sample quantile uses the prescribed order statistic.
- **Inference service:** FastAPI validates 30 finite feature values and returns the positive-class probability, conformal set, triage label, and largest standardized feature deviations.

## Results over 30 stratified splits

| Model | Brier (lower is better) | AUROC | Selected |
|---|---|---|---|
| Logistic regression | 0.0199 ± 0.0082 | 0.9961 ± 0.0042 | 26/30 |
| Logistic regression + Platt | 0.0256 ± 0.0072 | 0.9966 ± 0.0040 | 0/30 |
| Random forest + isotonic | 0.0317 ± 0.0097 | 0.9894 ± 0.0103 | 0/30 |
| Gradient boosting + Platt | 0.0300 ± 0.0078 | 0.9933 ± 0.0056 | 0/30 |
| MC-dropout residual MLP | 0.0232 ± 0.0140 | 0.9944 ± 0.0058 | 4/30 |

**The neural network does not earn its complexity here.** Logistic regression has the lower mean Brier score and is selected on 26 of 30 splits. The MLP beats it on test Brier score on 13 of 30. The splits overlap, so the ± values describe spread and are not independent-sample confidence intervals.

**Marginal conformal coverage hides a class gap.** At a 92% target, logistic regression with one shared threshold covers malignant cases 89.4% of the time and benign cases 93.7%. With a threshold per class it covers 93.0% and 93.2%. The service uses per-class thresholds.

Reproduce with `python -m clinical_ai.repeated --seeds 30` (several minutes on one CPU core).

## Single-split run (`seed=42`)

The split has 341 selection, 114 calibration and 114 test samples. It selects the **MC-dropout residual MLP**, which the table above shows is not the typical outcome. Test AUROC is `0.9812` (bootstrap 95% interval `0.9395` to `1.0000`), Brier score `0.0192` and ECE `0.0222`. Conformal coverage is `0.9123` with `9/114` cases referred. This is why one split is not enough.

## Reproduce the benchmark

```bash
python -m pip install -e ".[dev]"
python -m clinical_ai.cli benchmark --folds 5 --seed 42 --out artifacts/benchmark_report.json
```

The report records split sizes, selection metrics, held-out test metrics, subgroup results, decision-curve values, and conformal evaluation. The checked-in `artifacts/benchmark_report.json` is an example run; rerun the command to regenerate it.

## Train and serve

```bash
python -m clinical_ai.cli train --artifact-dir artifacts
python -m clinical_ai.cli serve --bundle artifacts/clinical_bundle.pkl --port 8000
```

`train` reselects a model and writes a local model bundle plus a benchmark report. It reuses the benchmark's selection and calibration splits; the held-out test rows remain excluded from fitting and conformal calibration. The bundle is a Python pickle: load only artifacts you created and trust. The generated bundle is ignored by Git.

The API exposes `GET /healthz` and `POST /v1/predict`. Send the 30 values in the same order as `load_breast_cancer(as_frame=True).data.columns`; the generated OpenAPI schema is available at `/docs` while the server is running.

## Development checks

```bash
ruff check src tests
pytest -v
docker build -t medical-ai-triage .
```

## Limitations

- The demonstration uses one small public cohort (`n=569`) and one fixed split. High in-distribution scores do not establish transportability or prospective performance.
- The held-out test set has 114 samples; subgroup estimates and bootstrap intervals are correspondingly uncertain.
- Conformal coverage holds per class on average under exchangeability, not for each subgroup or future deployment population.
- The API returns model outputs for engineering demonstration only. It does not provide clinical interpretation, validated decision thresholds, monitoring, authentication, or a production deployment policy.

## Adding weights
Convert with `scripts/to_onnx.py`, check the label order and preprocessing in `src/models.json`, remove `pending`, and record the source and license in `../NOTICE`.
