"""SMILES identity, deterministic rewrites and signed-list agreement."""

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cellgemma_robust.smiles import (
    SMILESGuard,
    aggregate_smiles_tta,
    canonicalize_smiles,
    compute_rewriting_stability,
    enumerate_equivalent_smiles,
)


def test_canonicalization_preserves_specified_stereochemistry():
    pytest.importorskip("rdkit.Chem")
    first, second = (SMILESGuard.canonicalize_smiles(f"N[C{s}H](C)C(=O)O") for s in ("@", "@@"))
    assert first != second
    assert canonicalize_smiles(first) == first
    assert canonicalize_smiles("OCC") == canonicalize_smiles("CCO")


@pytest.mark.parametrize("bad", [None, "", "  ", "CCO water", "C1CC", "C(C)(C)(C)(C)C"])
def test_invalid_smiles_fail_before_generation(bad):
    pytest.importorskip("rdkit.Chem")
    with pytest.raises(ValueError, match="SMILES"):
        canonicalize_smiles(bad)


def test_distinct_rewrites_are_reproducible_and_have_identical_inchikeys():
    chem = pytest.importorskip("rdkit.Chem")
    text = "N[C@@H](C)C(=O)O"
    draws = enumerate_equivalent_smiles(text)
    assert len(set(draws)) == 3
    assert draws == SMILESGuard().enumerate_equivalent_smiles(text)
    assert canonicalize_smiles(text) not in draws
    assert len({chem.MolToInchiKey(chem.MolFromSmiles(t)) for t in [text, *draws]}) == 1


def test_unavailable_variants_raise_instead_of_duplicating():
    pytest.importorskip("rdkit.Chem")
    with pytest.raises(ValueError, match="only"):
        enumerate_equivalent_smiles("O")
    with pytest.raises(ValueError, match="positive"):
        enumerate_equivalent_smiles("O", n=0)


def test_vector_identity_and_sign_flip():
    a = np.array([1.0, -2.0, 0.0, 3.0])
    same = compute_rewriting_stability(a, [a, a * 2])
    assert not same["fragility_warning"]
    for name in ("signed_jaccard", "rank_spearman", "residual_pearson"):
        assert same[name] == pytest.approx(1)
    opposite = compute_rewriting_stability(a, [-a])
    assert opposite["signed_jaccard"] == 0
    assert opposite["residual_pearson"] == pytest.approx(-1)
    assert opposite["fragility_warning"]


def test_text_ranking_preserves_conflicts_and_ties_missing_last():
    a = {"genes": ["X", "Y"], "text": "+x -X -X +y +Z", "residual": [1, 0]}
    b = {**a, "text": "+Y +X"}
    scores = compute_rewriting_stability(a, [b])
    assert scores["signed_jaccard"] == pytest.approx(2 / 3)
    # Union in anchor order: [+X, -X, +Y] vs rewrite ranks [2, 3, 1].
    assert scores["rank_spearman"] == pytest.approx(-0.5)
    assert scores["fragility_warning"]
    with pytest.raises(ValueError, match="axis"):
        compute_rewriting_stability(a, [{**a, "genes": ["Y", "X"]}])


def test_incomplete_stability_triple_remains_undefined():
    x = np.array([1.0, -2.0])
    scores = compute_rewriting_stability(x, [x, np.zeros_like(x), x])
    assert scores["fragility_warning"]
    assert scores["rank_spearman"] is scores["residual_pearson"] is None
    assert scores["signed_jaccard"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="rewrite"):
        compute_rewriting_stability(x, [])


def test_tta_averages_only_aligned_finite_vectors():
    x = np.array([1, -2, 3])
    np.testing.assert_array_equal(aggregate_smiles_tta([x, -x]), np.zeros_like(x))
    a = {"genes": ["X", "Y", "Z"], "lfc": x}
    np.testing.assert_array_equal(aggregate_smiles_tta([a]), x)
    with pytest.raises(ValueError, match="axis"):
        aggregate_smiles_tta([a, {**a, "genes": ["Z", "X", "Y"]}])
    with pytest.raises(ValueError, match="finite"):
        aggregate_smiles_tta([x, x * np.nan])


def test_phase2_smiles_replay():
    """Recalculate all rewrite triples from raw text and the saved decoder vectors."""
    if not os.getenv("CELLGEMMA_ARCHIVE"):
        pytest.skip("Set CELLGEMMA_ARCHIVE to the original Phase 1/2 archive")
    root = Path(os.environ["CELLGEMMA_ARCHIVE"])
    model, phase = root / "cellgemma-e4b", root / "phase2"
    reference = json.loads((phase / "results/phase2_smiles_metrics.json").read_text())
    controls = json.loads((model / "controls_sample.json").read_text())["tahoe"]
    ctrl = np.asarray(controls["cells"][0]["expression"], dtype=np.float32)
    genes = [g.upper() for g in controls["genes"]]
    md = json.loads((model / "decoders/tahoe/mean_delta_global.json").read_text())
    md = {g.upper(): v for g, v in md.items()}
    shift = np.maximum(0, ctrl + np.asarray([md[g] for g in genes], dtype=np.float32)) - ctrl
    predictions = {}
    for batch in (phase / "b2v1").glob("smiles_*"):
        with gzip.open(batch / "generations.jsonl.gz", "rt") as f:
            for line, delta in zip(f, np.load(batch / "delta.npy"), strict=True):
                row = json.loads(line)
                predictions.setdefault(row["id"], {})[row["arm"]] = {
                    "genes": genes,
                    "text": row["text"],
                    "residual": delta.astype(float) - shift,
                }
    assert set(predictions) == set(reference["ids"])
    for compound, rows in predictions.items():
        variants = [rows[f"random{i}"] for i in range(1, 4)]
        scores = compute_rewriting_stability(rows["canonical"], variants)
        for metric, value in reference["per_perturbation"][compound]["equivalent"].items():
            assert scores[metric] == pytest.approx(value, abs=1e-10)


def test_phase2_rewrites_retain_molecular_identity():
    if not os.getenv("CELLGEMMA_ARCHIVE"):
        pytest.skip("Set CELLGEMMA_ARCHIVE to the original Phase 1/2 archive")
    chem = pytest.importorskip("rdkit.Chem")
    rd_base = pytest.importorskip("rdkit.rdBase")
    panel = Path(os.environ["CELLGEMMA_ARCHIVE"]) / "phase2/results/phase2_smiles_panel.json"
    manifest = json.loads(panel.read_text())
    assert manifest["panel"]
    for row in manifest["panel"]:
        variants = enumerate_equivalent_smiles(
            row["canonical"], n=len(row["variants"]), seed=row["seed"]
        )
        assert all(chem.MolToInchiKey(chem.MolFromSmiles(v)) == row["inchikey"] for v in variants)
        if rd_base.rdkitVersion == manifest["rdkit"]:
            assert variants == row["variants"]
