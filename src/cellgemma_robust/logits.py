"""Prevent repeated signed genes without constraining unrelated text or the prompt."""

from __future__ import annotations

import numpy as np

try:
    from transformers import LogitsProcessor
except ImportError:

    class LogitsProcessor:
        """The core install supports checking processor behavior on NumPy arrays."""


def _lexicon(tokenizer):
    vocab = tokenizer.get_vocab()
    # CellGemma lists its symbols in the added vocabulary, including entries
    # (e.g. SET) whose IDs are shared with the base vocabulary.
    added = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
    names = {t.lstrip("▁ +-").upper() for t in added if not t.startswith("<")} - {""}
    if not names:
        # Tokenizers exposing only fused signed symbols need no separate gene list.
        pieces = (t.lstrip("▁ ") for t in vocab)
        names = {p[1:].upper() for p in pieces if len(p) > 1 and p[0] in "+-"}
    if not vocab or not names:
        raise ValueError("Tokenizer has no CellGemma gene vocabulary")
    genes = {name: i for i, name in enumerate(sorted(names), 1)}
    # Codes: 0 other, -1 sign, g bare symbol, -1-g fused signed symbol.
    codes = np.zeros(max(vocab.values()) + 1, dtype=np.int64)
    for token, idx in vocab.items():
        piece = token.replace("▁", " ").lstrip().upper()
        if piece in ("+", "-"):
            codes[idx] = -1
        elif piece.startswith(("+", "-")) and piece[1:] in genes:
            codes[idx] = -1 - genes[piece[1:]]
        elif token.upper() in genes:
            # A space between the sign and gene would fail the signed parser.
            codes[idx] = genes[token.upper()]
    cols = np.flatnonzero((codes > 0) | (codes < -1))
    values = codes[cols]
    fused = values < -1
    return len(genes), (codes, cols, np.where(fused, -values - 1, values), fused)


class GeneNoRepeatLogitsProcessor(LogitsProcessor):
    """Mask both signs of genes already emitted in each row.

    Pass the padded input width (inputs.input_ids.shape[1]), including left
    padding. CellGemma normally emits a sign followed by a bare gene ID.
    A bare gene is masked only after a sign. Fused signed IDs, if present, are
    masked in every position. Arbitrary fragmentations of genes are outside
    this token-level constraint. Use clean reconstruction for final validation.

    The prefix determines all state, so beam reordering and repeated calls do
    not mix rows. Scores are updated in place. No host reads of GPU IDs.
    """

    def __init__(self, tokenizer, prompt_width: int):
        if not isinstance(prompt_width, int) or prompt_width < 0:
            raise ValueError("prompt_width must be the nonnegative padded prompt width")
        self.prompt_width = prompt_width
        self.n_genes, self._lookup = _lexicon(tokenizer)
        self._device = None

    def __call__(self, input_ids, scores):
        if (
            input_ids.ndim != 2
            or scores.ndim != 2
            or len(input_ids) != len(scores)
            or input_ids.shape[1] < self.prompt_width
        ):
            raise ValueError("Expected aligned [batch, sequence] IDs and [batch, vocab] scores")
        if scores.shape[1] < len(self._lookup[0]):
            raise ValueError("Logits truncate the CellGemma vocabulary")
        suffix = input_ids[:, self.prompt_width :]
        if suffix.shape[1] == 0:
            return scores
        if isinstance(scores, np.ndarray):
            return self._numpy(suffix, scores)
        return self._torch(suffix, scores)

    def _numpy(self, ids, scores):
        codes, cols, genes, fused = self._lookup
        if np.any(ids < 0) or np.any(ids >= len(codes)):
            raise ValueError("Token IDs outside the tokenizer vocabulary")
        stream = codes[ids]
        hit = np.where(stream < -1, -stream - 1, 0)
        signed = (stream[:, :-1] == -1) & (stream[:, 1:] > 0)
        np.copyto(hit[:, 1:], stream[:, 1:], where=signed)
        seen = np.zeros((len(ids), self.n_genes + 1), dtype=bool)
        seen[np.arange(len(ids))[:, None], hit] = True
        mask = seen[:, genes] & (fused | (stream[:, -1:] == -1))
        rows, selected = np.nonzero(mask)
        scores[rows, cols[selected]] = -np.inf
        return scores

    def _torch(self, ids, scores):
        import torch

        if self._device != scores.device:
            self._tables = tuple(torch.as_tensor(t, device=scores.device) for t in self._lookup)
            self._device = scores.device
        codes, cols, genes, fused = self._tables
        stream = codes.index_select(0, ids.reshape(-1)).view_as(ids)
        hit = torch.where(stream < -1, -stream - 1, 0)
        signed = (stream[:, :-1] == -1) & (stream[:, 1:] > 0)
        hit[:, 1:] = torch.where(signed, stream[:, 1:], hit[:, 1:])
        seen = torch.zeros((len(ids), self.n_genes + 1), device=scores.device, dtype=torch.bool)
        seen.scatter_(1, hit, True)
        mask = seen.index_select(1, genes) & (fused | (stream[:, -1:] == -1))
        values = scores.index_select(1, cols).masked_fill_(mask, -torch.inf)
        return scores.index_copy_(1, cols, values)
