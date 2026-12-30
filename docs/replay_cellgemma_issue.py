import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from cellgemma_robust import CleanExpressionDecoder

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "cellgemma-e4b") / "decoders/norman"
model = CleanExpressionDecoder.from_pretrained(folder)
sample = Path(__file__).resolve().parents[1] / "examples/rhoxf2_set.npz"
out = {"weights_sha256": hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()}
out.update(bounds=model.bounds, mean_up=model.decoder.mean[2], scale_up=model.decoder.std[2])
with np.load(sample, allow_pickle=False) as z:
    out["sample_sha256"] = hashlib.sha256(sample.read_bytes()).hexdigest()
    for mode in ("official", "first", "dedup", "clean"):
        _, change = model.reconstruct(z["text"].item(), z["genes"], z["ctrl"], z["baseline"], mode)
        out[mode] = float(np.mean((change - z["truth"]) ** 2))

print(json.dumps(out, indent=2, allow_nan=False))
