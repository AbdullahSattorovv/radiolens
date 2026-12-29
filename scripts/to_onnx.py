"""Convert a timm classifier state_dict to ONNX for the web app.

pip install torch timm onnx
python scripts/to_onnx.py efficientnet_b0 weights.pth 4 web/public/models/brain-mri.onnx
"""

import sys

import timm
import torch

arch, weights, classes, out = sys.argv[1:]
model = timm.create_model(arch, num_classes=int(classes))
# weights_only blocks arbitrary code execution from downloaded files.
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
torch.onnx.export(model.eval(), torch.zeros(1, 3, 224, 224), out, opset_version=17, dynamo=False)
