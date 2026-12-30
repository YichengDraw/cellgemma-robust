"""Token grammar tests. No model weights or biological predictions required."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from cellgemma_robust.logits import GeneNoRepeatLogitsProcessor


class Vocabulary:
    # IDs include both split and fused spellings, aliases, whitespace, and EOS.
    tokens = ("<pad>", "+", "▁-", "X", "Y", "+X", "-X", "x", "▁X", ".", "<eos>", "▁+Y", "-Y")

    def get_vocab(self):
        return {name: idx for idx, name in enumerate(self.tokens)}

    def get_added_vocab(self):
        return {name: self.tokens.index(name) for name in ("X", "Y", "<pad>", "<eos>")}


def _mask(ids, width=0):
    scores = np.arange(len(Vocabulary.tokens), dtype=np.float32)[None, :].repeat(len(ids), axis=0)
    original = scores.copy()
    processor = GeneNoRepeatLogitsProcessor(Vocabulary(), width)
    actual = processor(np.array(ids), scores)
    masked = np.isneginf(actual)
    np.testing.assert_array_equal(actual[~masked], original[~masked])
    return [set(np.flatnonzero(row)) for row in masked]


def test_left_padded_prompt_symbols_do_not_count():
    assert _mask([[0, 0, 5, 2], [0, 2, 3, 1]], 3) == [set(), set()]


def test_last_prompt_sign_does_not_start_a_generated_gene():
    assert _mask([[0, 1, 3, 2]], 2) == [set()]


def test_batched_rows_mask_independently_across_signs():
    assert _mask([[0, 0, 11, 1, 3, 2], [0, 1, 3, 2, 4, 1]], 3) == [{3, 5, 6, 7}, {4, 11, 12}]


def test_bare_tokens_remain_available_without_a_pending_sign():
    assert _mask([[2, 7], [1, 4]]) == [{5, 6}, {11, 12}]


def test_mask_fused_both_signs_and_split_aliases():
    assert _mask([[5, 1], [6, 2], [11, 2], [12, 1]]) == [
        {3, 5, 6, 7},
        {3, 5, 6, 7},
        {4, 11, 12},
        {4, 11, 12},
    ]


def test_non_symbol_cancels_pending_and_unsigned_symbols_do_not_count():
    assert _mask([[1, 9, 3, 1], [1, 8, 4, 2]]) == [set(), set()]


def test_prompt_only_and_reordered_beams():
    processor = GeneNoRepeatLogitsProcessor(Vocabulary(), 1)
    ids = np.array([[5, 2, 4, 1], [11, 1, 3, 2]])
    scores = np.zeros((2, len(Vocabulary.tokens)))
    np.testing.assert_array_equal(processor(ids[:, :1], scores.copy()), scores)
    first = processor(ids, scores.copy())
    assert np.isneginf(first[0, 4]) and np.isneginf(first[1, 3])
    np.testing.assert_array_equal(processor(ids[::-1], scores.copy()), first[::-1])


def test_wrong_dimensions_or_prompt_boundary_rejected():
    with pytest.raises(ValueError, match="padded prompt"):
        _mask([[1]], -1)
    with pytest.raises(ValueError, match="aligned"):
        _mask([[1]], 2)
    with pytest.raises(ValueError, match="vocabulary"):
        GeneNoRepeatLogitsProcessor(Vocabulary(), 0)(np.array([[1]]), np.zeros((1, 4)))


def test_torch_processor_matches_numpy_after_each_step():
    torch = pytest.importorskip("torch")
    ids = np.array([[0, 0, 5, 2, 4, 1, 3, 1], [0, 2, 3, 5, 2, 4, 3, 2]])
    processor = GeneNoRepeatLogitsProcessor(Vocabulary(), 3)
    for end in range(3, ids.shape[1] + 1):
        scores = np.zeros((len(ids), len(Vocabulary.tokens)), dtype=np.float32)
        expected = processor(ids[:, :end], scores.copy())
        actual = processor(torch.from_numpy(ids[:, :end]), torch.from_numpy(scores))
        np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.skipif(not os.getenv("CELLGEMMA_ARCHIVE"), reason="requires original tokenizer")
def test_official_vocab_and_all_signed_spellings():
    root = Path(os.environ["CELLGEMMA_ARCHIVE"])
    reference = json.loads((root / "phase2/vocab/coverage.json").read_text())
    model = root / "cellgemma-e4b"
    transformers = pytest.importorskip("transformers")
    tokens = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
    processor = GeneNoRepeatLogitsProcessor(tokens, 0)
    assert isinstance(processor, transformers.LogitsProcessor)
    codes, columns, _, fused = processor._lookup
    assert len(codes) == len(tokens) == reference["vocab_size"]
    assert processor.n_genes == reference["canonical_symbols"]
    assert len(columns) == reference["mask_columns"]
    assert int(fused.sum()) == reference["fused_signed_columns"]
    genes = sorted(g for g in tokens.get_added_vocab() if not g.startswith("<"))
    for prefix in ("+", "-", " +", " -"):
        encoded = tokens.backend_tokenizer.encode_batch(
            [prefix + g for g in genes], add_special_tokens=False
        )
        for i, spelling in enumerate(encoded, 1):
            assert codes[spelling.ids].tolist() == [-1, i], spelling.tokens

    # The two spellings share one symbol logit, even for a base-vocabulary gene.
    ids = tokens.encode("+SET -", add_special_tokens=False)
    scores = np.zeros((1, len(tokens)))
    result = processor(np.array([ids]), scores)
    assert np.isneginf(result[0, ids[1]])
    assert np.isfinite(result[0, tokens.eos_token_id])
