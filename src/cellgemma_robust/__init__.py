"""Lightweight CellGemma postprocessing and optional generation."""

from importlib import import_module
from importlib.util import find_spec

__version__ = "0.2.0"

# Defer framework imports until the corresponding API is requested. In particular,
# the NumPy path must work in environments with no torch, Transformers or RDKit.
_API = {
    "decoder": (
        "ExpressionDecoder",
        "NumpyExpressionDecoder",
        "CleanExpressionDecoder",
        "clean_parse_genes",
        "reconstruct_clean",
        "clean_mean_aggregate",
        "logprob_consensus_vote",
    ),
    "logits": ("GeneNoRepeatLogitsProcessor",),
    "calibration": ("FEATURES", "extract_rollout_features", "CalibExpressionDecoder"),
    "smiles": (
        "SMILESGuard",
        "canonicalize_smiles",
        "enumerate_equivalent_smiles",
        "compute_rewriting_stability",
        "aggregate_smiles_tta",
    ),
    "pipeline": ("RobustCellGemma",),
}
_EXPORTS = {symbol: module for module, symbols in _API.items() for symbol in symbols}
__all__ = ["__version__"]
__all__.extend(_EXPORTS)
if find_spec("torch") is None:
    __all__.remove("ExpressionDecoder")


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
