"""Install an ONNX classifier into a diagnostic task.

python scripts/add_model.py brain-mri model.onnx --arch ResNet-50 --source URL --license CC0
Output classes must follow the order of "labels" in web/src/models.json.
"""
import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
for name in ("task", "file"):
    ap.add_argument(name)
for name in ("--arch", "--source", "--license"):
    ap.add_argument(name, required=True)
ap.add_argument("--activation", choices=["softmax", "sigmoid", "none"], default="softmax")
a = ap.parse_args()

config = Path("web/src/models.json")
models = json.loads(config.read_text())
model = next(m for m in models if m["id"] == a.task)
shutil.copy(a.file, f"web/public/models/{a.task}.onnx")
model.update(arch=a.arch, activation=a.activation, pending=False)
config.write_text(json.dumps(models, indent=1))
with open("NOTICE", "a") as notice:
    notice.write(f"\n{a.task}.onnx: {a.arch}, from {a.source} ({a.license}).\n")
print("Installed. Check that size, mean and std match training, then run: npm run build")
