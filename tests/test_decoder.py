"""Unconditional API tests cover list semantics and mathematical aggregation."""

import json
from pathlib import Path

import numpy as np
import pytest

from cellgemma_robust.decoder import clean_mean_aggregate, clean_parse_genes, logprob_consensus_vote


def test_first_occurrence_across_signs():
    result = clean_parse_genes("-x +X +Y +y -Y +Z", {"X": 0, "Y": 1, "Z": 2})
    assert result == (["Y", "Z"], ["X"])


def test_unknown_tokens_never_consume_capacity():
    result = clean_parse_genes("X -? +UNKNOWN +X -Y -X", {"X": 0, "Y": 1}, (1, 1))
    assert result == (["X"], ["Y"])


def test_clipped_gene_cannot_reappear_under_the_other_sign():
    index = {"X": 0, "Y": 1, "Z": 2}
    assert clean_parse_genes("+X +Y -Y -Z", index, (1, 1)) == (["X"], ["Z"])


def test_empty_list():
    assert clean_parse_genes("no hits", {"X": 0}) == ([], [])


def test_archived_outlier_has_both_conflicts_and_duplicates():
    path = Path(__file__).resolve().parents[1] / "examples/rhoxf2_set.npz"
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(z["provenance"].item())
        assert metadata["completed"] and metadata["rollout"] == 0
        index = {g: i for i, g in enumerate(z["genes"])}
        text = z["text"].item()
        signed = [t for t in text.split() if t.startswith(("+", "-")) and t[1:] in index]
        assert len(signed) > len(set(signed)) > len({t[1:] for t in signed})
        up, down = clean_parse_genes(text, index)
        first = {}
        for term in signed:
            first.setdefault(term[1:], term[0])
        assert up == [k for k, v in first.items() if v == "+"]
        assert down == [k for k, v in first.items() if v == "-"]


def test_average_across_draws():
    np.testing.assert_array_equal(clean_mean_aggregate([[1, 4], [3, 2]]), [2, 3])


@pytest.mark.parametrize("invalid", [[], [1], [[np.nan]], np.zeros((3, 0))])
def test_reject_invalid_mean(invalid):
    with pytest.raises(ValueError):
        clean_mean_aggregate(invalid)


def test_insufficient_support_returns_baseline_residual():
    signs = np.array([[1, -1, 0], [-1, 0, 0]])
    zeros = np.zeros_like(signs)
    np.testing.assert_array_equal(logprob_consensus_vote(signs, zeros, zeros, signs), 0.0)


def test_consensus_weights_both_rank_and_probability():
    value = logprob_consensus_vote([[1], [1]], [[0], [1]], [[0], [np.log(0.5)]], [[2], [7]])
    np.testing.assert_allclose(value, [(2 + 7 / 4) / (1 + 1 / 4)])


def test_consensus_rejects_minority_and_clips_outlier():
    signs = np.array([[1], [1], [1], [-1]])
    zeros = np.zeros_like(signs)
    value = logprob_consensus_vote(signs, zeros, zeros, [[3], [3], [100], [-1]])
    np.testing.assert_allclose(value, [3 * (2 - 1) / (4 - 1)])


def test_vote_needs_replicates():
    with pytest.raises(ValueError, match="two draws"):
        logprob_consensus_vote([[1]], [[0]], [[0]], [[1]])


def test_vote_rejects_broadcasting():
    with pytest.raises(ValueError, match="matching shapes"):
        logprob_consensus_vote([[1], [1]], [[0]], [[0], [0]], [[1], [1]])
