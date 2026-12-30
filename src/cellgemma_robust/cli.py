"""Offline command line tools. No network access, sampling or framework imports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import __version__
from .decoder import CleanExpressionDecoder


def _inspect(folder):
    if (folder / "decoders").is_dir():
        folder = folder / "decoders"
    files = sorted(folder.glob("*/model.safetensors"))
    folders = [folder] if (folder / "config.json").is_file() else [p.parent for p in files]
    if not folders:
        raise ValueError("Expected a decoder folder or a directory containing decoders")
    result = {}
    for path in folders:
        up, down = CleanExpressionDecoder.from_pretrained(path).bounds
        result[path.name] = {"up": up, "down": down}
    return result


def _replay(path, folder):
    """Replay one stored condition, averaging LFCs when several texts are given."""
    decoder = CleanExpressionDecoder.from_pretrained(folder)
    with np.load(path, allow_pickle=False) as data:
        genes = data["genes"].tolist()
        ctrl, baseline = data["ctrl"], data["baseline"]
        texts = np.atleast_1d(data["text"])
        truth = data.get("truth")
    if texts.ndim != 1 or texts.dtype.kind != "U" or not len(texts):
        raise ValueError("text must be a Unicode string or a vector of replicate strings")
    if truth is not None and (truth.shape != ctrl.shape or not np.isfinite(truth).all()):
        raise ValueError("truth must contain one finite measured LFC per gene")
    lfc = {}
    for mode in ("official", "first", "dedup", "clean"):
        draws = [decoder.reconstruct(t, genes, ctrl, baseline, mode)[1] for t in texts]
        lfc[mode] = np.mean(draws, axis=0)
    result = {
        "bounds": list(decoder.bounds),
        "n_samples": len(texts),
        "n_genes": len(genes),
        "mean_absolute_lfc": {k: float(np.mean(abs(v))) for k, v in lfc.items()},
        "mse_between_decoders": float(np.mean((lfc["clean"] - lfc["official"]) ** 2)),
    }
    if truth is not None:
        result["mse_vs_truth"] = {k: float(np.mean((v - truth) ** 2)) for k, v in lfc.items()}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cellgemma-robust", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    smi = commands.add_parser(
        "canonicalize", help="Print validated isomeric SMILES (requires chem)"
    )
    smi.add_argument("smiles")
    bounds = commands.add_parser(
        "inspect-decoder-bounds", help="Read model-card decoder length caps"
    )
    bounds.add_argument(
        "directory", type=Path, help="Model root, decoders or one decoder directory"
    )
    replay = commands.add_parser("replay-compare", help="Compare official and clean LFCs from disk")
    inputs = replay.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "sample",
        nargs="?",
        type=Path,
        help="NPZ with text, genes, ctrl, baseline and optional truth",
    )
    inputs.add_argument("--archive", type=Path, help="Root of the full frozen Norman archive")
    replay.add_argument(
        "--decoder-dir", type=Path, help="Directory with config.json and model.safetensors"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "canonicalize":
            from .smiles import canonicalize_smiles

            print(canonicalize_smiles(args.smiles))
            return
        if args.command == "inspect-decoder-bounds":
            result = _inspect(args.directory)
        elif args.archive is not None:
            from .norman import replay_norman

            if args.decoder_dir is not None:
                parser.error("--archive already specifies the decoder location")
            result = replay_norman(args.archive)
        else:
            if args.decoder_dir is None:
                parser.error("a sample requires --decoder-dir")
            result = _replay(args.sample, args.decoder_dir)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
