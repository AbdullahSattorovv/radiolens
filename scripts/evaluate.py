"""Score an ONNX classifier on labelled images: one sub-folder per label.

pip install onnxruntime pillow numpy scikit-learn
python scripts/evaluate.py brain-mri path/to/test_images
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

root = Path(__file__).resolve().parents[1] / "web"
model_id, data = sys.argv[1:]
m = next(x for x in json.loads((root / "src/models.json").read_text()) if x["id"] == model_id)
if m["activation"] != "softmax":
    sys.exit("Only single-label (softmax) models are supported.")
session = ort.InferenceSession(str(root / f"public/models/{model_id}.onnx"))
name = session.get_inputs()[0].name
truth, predicted = [], []
for index, label in enumerate(m["labels"]):
    for path in sorted((Path(data) / label).glob("*")):
        image = Image.open(path).convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((m["size"],) * 2)
        x = (np.asarray(image, np.float32) / 255 - m["mean"]) / m["std"]
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        truth.append(index)
        predicted.append(int(session.run(None, {name: x})[0].argmax()))
if not truth:
    sys.exit("No images found. Folder names must match the labels in models.json.")
ids = list(range(len(m["labels"])))
print(classification_report(truth, predicted, labels=ids, target_names=m["labels"], zero_division=0))
print(confusion_matrix(truth, predicted, labels=ids))
