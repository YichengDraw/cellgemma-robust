"""CPU integration tests against real captures, weights and frozen Phase 2 scores."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from cellgemma_robust.decoder import (
    CleanExpressionDecoder,
    NumpyExpressionDecoder,
    logprob_consensus_vote,
    reconstruct_clean,
)
from cellgemma_robust.norman import load_pair, replay_norman


@pytest.fixture(scope="module")
def archive_root():
    root = os.getenv("CELLGEMMA_ARCHIVE")
    if not root:
        pytest.skip("Set CELLGEMMA_ARCHIVE for the Norman replay integration tests")
    return Path(root)


@pytest.fixture(scope="module")
def outlier(archive_root):
    return load_pair(archive_root, "RHOXF2+SET")


@pytest.fixture(scope="module")
def frozen(archive_root):
    return json.loads((archive_root / "phase2/results/phase2_norman_metrics.json").read_text())


def test_all_checkpoint_bounds(archive_root):
    paths = sorted((archive_root / "cellgemma-e4b/decoders").glob("*/model.safetensors"))
    assert len(paths) == 13
    for path in paths:
        raw = load_file(str(path))
        mu = raw["bn0.running_mean"].astype(float)
        var = raw["bn0.running_var"].astype(float)
        expected = np.floor(mu[2:4] + 2 * np.sqrt(var[2:4])).astype(int)
        decoder = NumpyExpressionDecoder.from_pretrained(path.parent)
        np.testing.assert_array_equal(decoder.bounds, expected)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_outlier_stages(archive_root, outlier, frozen, backend):
    decoder, genes, ctrl, base, rows, truth = outlier
    sample = Path(__file__).resolve().parents[1] / "examples/rhoxf2_set.npz"
    with np.load(sample, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["genes"], genes)
        np.testing.assert_array_equal(z["ctrl"], ctrl)
        np.testing.assert_array_equal(z["baseline"], base)
        np.testing.assert_array_equal(z["truth"], truth)
        assert z["text"].item() == rows[0]["text"]
    if backend == "torch":
        pytest.importorskip("torch")
        from cellgemma_robust.decoder import ExpressionDecoder

        torch_decoder = ExpressionDecoder.from_pretrained(
            archive_root / "cellgemma-e4b/decoders/norman"
        )
        assert not torch_decoder.training
        assert next(torch_decoder.parameters()).device.type == "cpu"
        assert torch_decoder.bounds == decoder.bounds
        decoder = CleanExpressionDecoder(torch_decoder)
    expected = frozen["per_perturbation"][rows[0]["id"]]
    for mode, key in [
        ("official", "vanilla"),
        ("first", "first1"),
        ("dedup", "dedup1"),
        ("clean", "clean1"),
    ]:
        _, lfc = decoder.reconstruct(rows[0]["text"], genes, ctrl, base, mode)
        mse = np.mean((lfc - truth) ** 2)
        np.testing.assert_allclose(mse, expected[key]["mse"], atol=1e-5, rtol=0)
    expr, delta = reconstruct_clean(rows[0]["text"], genes, ctrl, base, decoder.decoder)
    np.testing.assert_allclose(delta, lfc)
    np.testing.assert_allclose(expr - ctrl, lfc)


def test_empty_means_zero_residual(outlier):
    decoder, genes, ctrl, base, _, _ = outlier
    expr, delta = decoder.reconstruct("", genes, ctrl, base)
    np.testing.assert_array_equal(expr, base)
    np.testing.assert_array_equal(delta, base.astype(float) - ctrl)


def test_invalid_gene_order_and_profiles(outlier):
    decoder, genes, ctrl, base, _, _ = outlier
    with pytest.raises(ValueError, match="unique"):
        decoder.reconstruct("", genes + [genes[0].lower()], ctrl, base)
    with pytest.raises(ValueError, match="baseline"):
        decoder.reconstruct("", genes, ctrl, base[:-1])
    with pytest.raises(ValueError, match="Control"):
        decoder.reconstruct("", genes, ctrl[:-1], base)
    with pytest.raises(ValueError, match="mode"):
        decoder.reconstruct("", genes, ctrl, base, mode="unknown")


def test_compact_ranks_lengths_and_vote(outlier, frozen):
    decoder, genes, ctrl, base, rows, truth = outlier
    state = decoder.rollout_state(rows, genes, base)
    sign, rank, logp, lengths, amp = state.transpose(1, 0, 2)
    for i, row in enumerate(rows):
        np.testing.assert_allclose(amp[i], decoder.residual(row["text"], genes, base))
        for side, limit in zip((1, -1), decoder.bounds, strict=True):
            chosen = sign[i] == side
            count = chosen.sum()
            assert count <= limit
            np.testing.assert_array_equal(np.sort(rank[i, chosen]), np.arange(count))
            np.testing.assert_array_equal(lengths[i, chosen], count)
    pred = base.astype(float) - ctrl + logprob_consensus_vote(sign, rank, logp, amp)
    expected = frozen["per_perturbation"][rows[0]["id"]]["vote"]
    np.testing.assert_allclose(np.mean((truth - pred) ** 2), expected["mse"], atol=1e-10, rtol=0)


def test_all_pairs_redecoded_from_text(archive_root, frozen):
    actual = replay_norman(archive_root)
    assert actual["n_pairs"] == frozen["n_perturbations"] == 48
    assert actual["n_draws"] == 8 * actual["n_pairs"]
    assert list(actual["per_pair"]) == frozen["ids"]
    for mode, scores in actual["methods"].items():
        key = {"official1": "vanilla", "official8": "k8"}.get(mode, mode)
        for name, value in scores.items():
            expected = frozen["methods"][key][name]["mean"]
            np.testing.assert_allclose(value, expected, atol=1e-5, rtol=0)
        for pair_id, values in actual["per_pair"].items():
            for metric in ("pearson_delta", "mse"):
                expected = frozen["per_perturbation"][pair_id][key][metric]
                np.testing.assert_allclose(values[mode][metric], expected, atol=1e-5, rtol=0)


def test_all_torch_checkpoints_match_numpy_at_running_mean(archive_root):
    """Exercise the real BN input mean of every decoder, without any generated sample."""
    torch = pytest.importorskip("torch")
    from cellgemma_robust import ExpressionDecoder

    paths = sorted((archive_root / "cellgemma-e4b/decoders").glob("*/model.safetensors"))
    assert len(paths) == 13
    for path in paths:
        module = ExpressionDecoder.from_pretrained(path.parent)
        reference = NumpyExpressionDecoder.from_pretrained(path.parent)
        assert module.bounds == reference.bounds
        row = module.bn0.running_mean.unsqueeze(0)
        with torch.inference_mode():
            actual = module(row[:, :-1], row[:, -1]).numpy()
        expected = reference(row[:, :-1].numpy(), row[:, -1].numpy())
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
