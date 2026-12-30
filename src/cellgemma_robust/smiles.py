"""Validate isomeric SMILES and measure sensitivity to equivalent spellings."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral

import numpy as np
from scipy.stats import rankdata


def _chem():
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError("SMILES parsing needs pip install 'cellgemma-robust[chem]'") from exc
    return Chem


def _molecule(smiles):
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles.split()) != 1:
        raise ValueError("Expected one nonempty SMILES string without a trailing name")
    mol = _chem().MolFromSmiles(smiles.strip())
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    return mol


def canonicalize_smiles(smiles: str) -> str:
    """Validate a SMILES string and preserve specified stereochemistry and isotopes."""
    mol = _molecule(smiles)
    return _chem().MolToSmiles(mol, canonical=True, isomericSmiles=True)


def enumerate_equivalent_smiles(smiles: str, n: int = 3, seed: int = 42) -> list[str]:
    """Return n distinct noncanonical rewrites matching both InChIKey and isomer.

    Tiny or symmetric structures may have fewer than n distinct traversals.
    A ValueError reports when the sampler cannot supply enough distinct variants.
    """
    if not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    if not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    chem = _chem()
    canonical = canonicalize_smiles(smiles)
    mol = _molecule(canonical)
    key = chem.MolToInchiKey(mol)
    if not key:
        raise ValueError("RDKit could not determine the InChIKey")
    # Skip the seeding draw as in the Phase 2 panel. RDKit's seed 0 is unseeded.
    samples = chem.MolToRandomSmilesVect(
        mol, 1 + max(128, 8 * int(n)), randomSeed=int(seed) or 1, isomericSmiles=True
    )
    result = []
    for text in dict.fromkeys(samples[1:]):
        if text == canonical:
            continue
        variant = _molecule(text)
        if (
            chem.MolToInchiKey(variant) != key
            or chem.MolToSmiles(variant, isomericSmiles=True) != canonical
        ):
            raise ValueError("SMILES rewrite changed the molecular identity or stereochemistry")
        result.append(text)
        if len(result) == n:
            return result
    raise ValueError(f"Found only {len(result)} distinct noncanonical SMILES, requested {n}")


def _vector(pred, field):
    if isinstance(pred, Mapping):
        if "genes" not in pred or field not in pred:
            raise ValueError(f"Prediction requires genes and {field}")
        genes = tuple(str(g).upper() for g in pred["genes"])
        if "" in genes or len(genes) != len(set(genes)):
            raise ValueError("Expected unique nonempty gene names")
        values = pred[field]
    else:
        genes, values = None, pred
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"Expected a nonempty finite {field} vector")
    if genes is not None and len(genes) != len(array):
        raise ValueError("Gene count and prediction width differ")
    return genes, array


def _ranked_residual(pred):
    genes, residual = _vector(pred, "residual")
    if genes is not None:
        if not isinstance(pred.get("text"), str):
            raise ValueError("Include generated text to compare signed gene ranks")
        allowed = set(genes)
        terms = (t for t in pred["text"].upper().split() if t[0] in "+-" and t[1:] in allowed)
    else:
        ordered = np.argsort(-np.abs(residual), kind="stable")
        terms = ((i, np.sign(residual[i])) for i in ordered if residual[i] != 0)
    # First signed occurrence wins. Opposite signs are distinct in this audit.
    ranks = {term: i for i, term in enumerate(dict.fromkeys(terms))}
    return genes, residual, ranks


def _correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    r = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(r):
        raise ValueError("Nonfinite correlation")
    return float(r)


def compute_rewriting_stability(canonical_pred, rewritten_preds, *, threshold=0.5) -> dict:
    """Average paired scores over rewrites of one molecule.

    Supply prediction dictionaries with aligned 'genes', generated 'text' and
    'residual' (LFC minus mean-shift LFC) for Phase 2 scoring. With bare residual
    vectors, nonzero entries are ranked by absolute value, ties by feature order.
    A missing term ranks last, tied with all other missing terms. A metric is
    None if undefined for any rewrite. A low or undefined mean triggers a warning.
    The threshold is a configurable heuristic for representation sensitivity.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must lie in [0, 1]")
    genes, x, a = _ranked_residual(canonical_pred)
    scores = {"signed_jaccard": [], "rank_spearman": [], "residual_pearson": []}
    for pred in rewritten_preds:
        other, y, b = _ranked_residual(pred)
        if genes != other or x.shape != y.shape:
            raise ValueError("Predictions must use the same ordered gene axis")
        union = sorted(a.keys() | b.keys())
        overlap = len(a.keys() & b.keys()) / len(union) if union else None
        ra, rb = (rankdata([r.get(t, len(r)) for t in union]) for r in (a, b))
        scores["signed_jaccard"].append(overlap)
        scores["rank_spearman"].append(_correlation(ra, rb))
        scores["residual_pearson"].append(_correlation(x, y))
    if not scores["signed_jaccard"]:
        raise ValueError("At least one rewrite is required")
    means = {k: None if None in v else float(np.mean(v)) for k, v in scores.items()}
    return dict(**means, fragility_warning=any(v is None or v < threshold for v in means.values()))


def aggregate_smiles_tta(preds) -> np.ndarray:
    """Average aligned LFC predictions across spellings, one vote per spelling."""
    rows = [_vector(p, "lfc") for p in preds]
    if not rows:
        raise ValueError("At least one prediction is required")
    genes, x = rows[0]
    if any(g != genes or v.shape != x.shape for g, v in rows):
        raise ValueError("Predictions must use the same ordered gene axis")
    return np.mean([v for _, v in rows], axis=0)


class SMILESGuard:
    """Namespace for optional RDKit processing and NumPy/SciPy prediction checks."""

    canonicalize_smiles = staticmethod(canonicalize_smiles)
    enumerate_equivalent_smiles = staticmethod(enumerate_equivalent_smiles)
    compute_rewriting_stability = staticmethod(compute_rewriting_stability)
    aggregate_smiles_tta = staticmethod(aggregate_smiles_tta)
