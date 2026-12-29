# Model card: chest X-ray demo

**Model.** DenseNet121 (`densenet121-res224-all`) from [TorchXRayVision](https://github.com/mlmed/torchxrayvision), converted to ONNX. Trained by its authors, not by this project (see [NOTICE](NOTICE)).

**Intended use.** Research and engineering demonstration. Not for diagnosis, triage or any clinical decision.

**Input.** Frontal chest radiograph, center-cropped, 224×224, one channel, intensity range −1024 to 1024.

**Output.** 18 findings. Each sigmoid output is rescaled so that 0.50 is the operating threshold in `web/src/models.json`. Values are not disease probabilities.

**Not evaluated here.** This project has not measured accuracy, calibration or subgroup performance of the X-ray model or its ONNX conversion.

**Explanations.** 7×7 occlusion sensitivity. It is coarse, normalized per finding, and does not show that a region is clinically meaningful.

**Stress test.** Range of each score over the original and five variants (6% zoom, ±5° rotation, gamma 0.85 and 1.18). It measures input sensitivity, not uncertainty.

**Input warnings.** Colour, low-contrast and low-resolution heuristics. They do not detect out-of-distribution images.
