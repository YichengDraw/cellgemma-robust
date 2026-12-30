"""Analytic grouping checks plus CPU parity against the original Norman archive."""

import gzip
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cellgemma_robust.calibration import FEATURES, CalibExpressionDecoder, extract_rollout_features
from cellgemma_robust.decoder import CleanExpressionDecoder


@pytest.fixture
def regression():
    """Pure mathematical regression fixture with unequal row counts per group."""
    rng = np.random.default_rng(23)
    groups = np.repeat(np.arange(10), np.arange(1, 11))
    x = rng.standard_normal((len(groups), 3))
    return x, x[:, 1] - x[:, 2] + x[:, 0] ** 2, groups


def test_outer_fold_cannot_influence_scales_fit_or_inner_selection(regression):
    x, y, groups = regression
    model = CalibExpressionDecoder().fit(x, y, groups=groups)
    blocks = model.cv_results_["blocks"]
    assert sorted(group for block in blocks for group in block) == sorted(set(map(str, groups)))
    for v, block in enumerate(blocks):
        holdout = np.isin(groups.astype(str), block)
        x2, y2 = x.copy(), y.copy()
        x2[holdout, 0] *= 1e5
        y2[holdout] += 100
        refit = CalibExpressionDecoder().fit(x2, y2, groups)
        a, b = (fit.cv_results_["outer"][v] for fit in (model, refit))
        assert a["table"] == b["table"] and a["penalty"] == b["penalty"]
        assert a["coefficients"] == b["coefficients"]
        assert a["mse"] != b["mse"]
        assert all(str(v) not in row["validation_mse"] for row in a["table"])


def test_replicating_rows_inside_a_group_preserves_group_weight(regression):
    x, y, groups = regression
    rows = np.repeat(np.arange(len(y)), np.where(groups == 2, 4, 1))
    a = CalibExpressionDecoder().fit(x, y, groups)
    b = CalibExpressionDecoder().fit(x[rows], y[rows], groups[rows])
    assert a.alpha_ == b.alpha_
    np.testing.assert_allclose(a.coef_, b.coef_, rtol=0, atol=1e-12)


def test_deterministic_json_and_clipped_prediction(tmp_path, regression):
    x, y, groups = regression
    model = CalibExpressionDecoder().fit(x, y, groups)
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    model.save(first)
    restored = CalibExpressionDecoder.load(first)
    restored.save(second)
    assert first.read_bytes() == second.read_bytes()
    assert restored.oof_mse_ == model.oof_mse_
    np.testing.assert_array_equal(model.predict(x), restored.predict(x))
    ctrl, base = np.ones(len(x)), np.zeros(len(x))
    actual = restored.predict(x, ctrl_expr=ctrl, baseline=base)
    np.testing.assert_allclose(actual, np.maximum(0, model.predict(x)) - ctrl)


def test_invalid_fit_and_prediction_inputs(regression):
    x, y, groups = regression
    model = CalibExpressionDecoder()
    with pytest.raises(RuntimeError, match="Fit"):
        model.predict(x)
    with pytest.raises(ValueError, match="three folds"):
        CalibExpressionDecoder(n_splits=2)
    with pytest.raises(ValueError, match="distinct"):
        model.fit(x, y, groups % 2)
    with pytest.raises(ValueError, match="finite"):
        model.fit(x, y * np.nan, groups)
    with pytest.raises(ValueError, match="first-axis"):
        model.fit(x, y, groups[:-1])
    with pytest.raises(ValueError, match="dimensions"):
        model.fit(x, y, groups).predict(x[:, :-1])


def test_absent_channels_and_rank_summary():
    state = np.zeros((3, 5, 2))
    state[:2, :, 0] = [[1, 0, -1, 1, 1], [-1, 2, -2, 3, -1]]
    x = extract_rollout_features(state, np.ones(2), np.ones(2))
    assert x.shape == (2, len(FEATURES)) and x.dtype == np.float32
    assert x[0, FEATURES.index("consensus_freq")] == pytest.approx(2 / 3)
    assert x[0, FEATURES.index("sign_consistency")] == 0
    assert x[0, FEATURES.index("rank")] == x[0, FEATURES.index("std_rank")] == 1
    assert x[0, FEATURES.index("mean_logp")] == -1.5
    assert x[0, FEATURES.index("dedup_len")] == 2
    np.testing.assert_array_equal(x[1, FEATURES.index("consensus") :], 0)
    state[-1, -1, 1] = 1
    with pytest.raises(ValueError, match="Absent"):
        extract_rollout_features(state, np.ones(2), np.ones(2))


@pytest.fixture(scope="module")
def norman():
    if not os.getenv("CELLGEMMA_ARCHIVE"):
        pytest.skip("Set CELLGEMMA_ARCHIVE to the original Phase 1/2 archive")
    root = Path(os.environ["CELLGEMMA_ARCHIVE"])
    decoder_dir = root / "cellgemma-e4b/decoders/norman"
    with np.load(root / "data/phase1/panel.npz") as panel:
        genes, ctrl = panel["genes"], panel["ctrl"]
    md = json.loads((decoder_dir / "mean_delta_global.json").read_text())
    md = {g.upper(): v for g, v in md.items()}
    base = np.maximum(0, ctrl + np.array([md[g] for g in genes], dtype=np.float32))
    return root / "phase2", decoder_dir, genes, ctrl, base


def test_archived_rollouts_reproduce_every_feature_column(norman):
    directory, decoder_dir, genes, ctrl, base = norman
    batch = directory / "b2v1/single_000/generations.jsonl.gz"
    with gzip.open(batch, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    decoder = CleanExpressionDecoder.from_pretrained(decoder_dir)
    state = decoder.rollout_state(rows, genes, base)
    result = extract_rollout_features(state, ctrl, base)
    saved = np.load(directory / "single_features" / (rows[0]["id"] + ".npy"))
    np.testing.assert_allclose(result, saved, rtol=0, atol=1e-6)


@pytest.mark.parametrize("arm", ["single", "single_nr"])
def test_archived_nested_fits_and_predictions(norman, arm):
    directory, _, genes, ctrl, base = norman
    with np.load(directory / "singles.npz") as data:
        ids = data["ids"]
        np.testing.assert_array_equal(data["genes"], genes)
        targets = data["truth"] - (base.astype(float) - ctrl)
    x = np.stack(
        [np.load(directory / (arm + "_features") / f"{pid}.npy", mmap_mode="r") for pid in ids]
    )
    model = CalibExpressionDecoder().fit(x, targets, groups=ids)
    reference = CalibExpressionDecoder.load(
        directory / "results" / f"phase2_calibration_{arm}.json"
    )
    assert list(FEATURES) == reference.cv_results_["features"]
    assert model.cv_results_["blocks"] == reference.cv_results_["blocks"]
    assert model.alpha_ == reference.alpha_
    assert model.oof_mse_ == pytest.approx(reference.oof_mse_, abs=1e-12)
    np.testing.assert_allclose(model.coef_, reference.coef_, rtol=0, atol=1e-10)
    with np.load(directory / "norman_eval.npz") as data:
        pid = data["ids"][0]
        expected = data["calib" if arm == "single" else "nr_calib"][0]
    test_path = "pair_features/0.npy" if arm == "single" else f"pair_nr_features/{pid}.npy"
    prediction = model.predict(np.load(directory / test_path), ctrl_expr=ctrl, baseline=base)
    np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-10)
