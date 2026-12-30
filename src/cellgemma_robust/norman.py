"""Replay the frozen Norman split directly from control, truth and generated text."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .decoder import CleanExpressionDecoder, clean_mean_aggregate


class _Archive:
    def __init__(self, root):
        root = Path(root)
        self.batches = root / "phase1/b1v1"
        self.decoder = CleanExpressionDecoder.from_pretrained(
            root / "cellgemma-e4b/decoders/norman"
        )
        with np.load(root / "data/phase1/panel.npz", allow_pickle=False) as panel:
            self.genes = panel["genes"].tolist()
            self.ctrl = panel["ctrl"]
            self.baseline = np.maximum(0, self.ctrl + panel["mean_delta_global"])
            self.ids = panel["ids"].tolist()
            self.truth = (panel["observed"] - self.ctrl).astype(float)
            if (
                panel["dataset"].item() != "norman"
                or len(self.ids) != len(set(self.ids))
                or self.truth.shape != (len(self.ids), len(self.genes))
                or not np.isfinite(self.truth).all()
            ):
                raise ValueError("Invalid Norman evaluation panel")
        self.signature = hashlib.sha256(
            "\n".join(self.genes).encode() + self.ctrl.tobytes() + self.baseline.tobytes()
        ).hexdigest()

    def pair(self, pair_id):
        i = self.ids.index(pair_id)
        path = self.batches / f"benchmark_real_{i:03d}/generations.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if [r["rollout"] for r in rows] != list(range(8)) or any(
            r["dataset"] != "norman"
            or r["id"] != pair_id
            or r["arm"] != "real"
            or r["group"] != "benchmark"
            or r["context_sha256"] != self.signature
            for r in rows
        ):
            raise ValueError(f"Missing draws or incompatible context in {path}")
        return self.decoder, self.genes, self.ctrl, self.baseline, rows, self.truth[i]


def load_pair(root: str | Path, pair_id: str):
    """Return decoder, genes, control, baseline, eight raw rows and measured delta."""
    return _Archive(root).pair(pair_id)


def _metrics(truth, pred):
    error = np.mean((truth - pred) ** 2)
    if truth.var() == 0 or pred.var() == 0:
        raise ValueError("Constant vectors cannot be correlated")
    return {
        "mse": float(error),
        "pearson_delta": float(np.corrcoef(truth, pred)[0, 1]),
        "r2": float(1 - error / truth.var()),
    }


def replay_norman(root: str | Path) -> dict:
    """Score each pair once. No precomputed predictions or metrics are read."""
    archive = _Archive(root)
    if len(archive.ids) != 48:
        raise ValueError("Expected all 48 held-out Norman pairs")
    results, draws = {}, 0
    for pair_id in archive.ids:
        decoder, genes, ctrl, base, rows, truth = archive.pair(pair_id)
        draws += len(rows)
        metrics = {}
        for mode in ("official", "first", "dedup", "clean"):
            selected = rows if mode in ("official", "clean") else rows[:1]
            pred = [decoder.reconstruct(r["text"], genes, ctrl, base, mode)[1] for r in selected]
            metrics[mode + "1"] = _metrics(truth, pred[0])
            if len(pred) > 1:
                metrics[mode + "8"] = _metrics(truth, clean_mean_aggregate(pred))
        results[pair_id] = metrics
    methods = {
        method: {
            key: float(np.mean([row[method][key] for row in results.values()])) for key in fields
        }
        for method, fields in results[archive.ids[0]].items()
    }
    return {
        "n_pairs": len(results),
        "n_draws": draws,
        "n_genes": len(archive.genes),
        "bounds": list(archive.decoder.bounds),
        "methods": methods,
        "per_pair": results,
    }
