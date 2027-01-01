"""Write a trained network as an ONNX file that carries its own settings."""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch

from whalevoice.config import CLASSES
from whalevoice.network import Recipe, example_input


def export_onnx(model: torch.nn.Module, recipe: Recipe, about: dict, target: Path) -> float:
    """Save the network; return the largest difference to PyTorch on random input."""
    target.parent.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    torch.onnx.export(
        model,
        (example_input(),),
        str(target),
        input_names=["picture"],
        output_names=["logits"],
        dynamic_axes={"picture": {0: "clips"}, "logits": {0: "clips"}},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(target)
    stored = graph.metadata_props.add()
    stored.key = "whalevoice"
    stored.value = json.dumps(
        {"classes": CLASSES, "remove_background": recipe.remove_background, **about}
    )
    onnx.save(graph, target)

    sample = np.random.default_rng(0).normal(0, 0.5, (3, *example_input().shape[1:]))
    sample = sample.astype(np.float32)
    session = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        expected = model(torch.from_numpy(sample)).numpy()
    return float(np.abs(session.run(None, {"picture": sample})[0] - expected).max())
