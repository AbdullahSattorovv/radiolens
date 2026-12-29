# radiolens

Two research demos: a calibrated clinical-risk benchmark and an in-browser chest X-ray viewer.

[![CI](https://github.com/AbdullahSattorovv/radiolens/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdullahSattorovv/radiolens/actions/workflows/ci.yml)

**[Live demo](https://abdullahsattorovv.github.io/radiolens/)**

> Not a medical device. Do not use for clinical decisions.

## Chest X-ray viewer

Scores 18 findings with ONNX Runtime Web and shows occlusion heatmaps. The model is a pretrained third-party network, credited in [NOTICE](NOTICE). See [web/](web/) to add models.

## Risk benchmark

Wisconsin Diagnostic Breast Cancer data (n=569), 30 stratified splits:

| Model | Brier | AUROC | Selected |
|---|---|---|---|
| Logistic regression | 0.0199 | 0.9961 | 26/30 |
| MC-dropout residual MLP | 0.0232 | 0.9944 | 4/30 |

- The neural network does not justify its complexity here.
- One shared conformal threshold covers malignant cases less often than benign (89.4% vs 93.7% at a 92% target). Per-class thresholds give 93.0% and 93.2%.

Also includes calibration, decision-curve analysis, subgroup audit and a FastAPI service.

## Run

```bash
pip install -e ".[dev]"
python -m clinical_ai.repeated --seeds 30
python -m clinical_ai.cli train --artifact-dir artifacts
python -m clinical_ai.cli serve --bundle artifacts/clinical_bundle.pkl
pytest
```

Load only model bundles you trust (Python pickle).

## Limitations

One small public dataset, no external validation, and repeated splits reuse the same patients.
