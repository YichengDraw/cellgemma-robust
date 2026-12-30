"""CPU reconstruction of CellGemma's signed lists in the mean-global task.

ExpressionDecoder is loaded on explicit request so offline users need no torch.
Both implementations consume weights from one decoders/<dataset> directory.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def __getattr__(name):
    if name == "ExpressionDecoder":
        from ._torch_decoder import ExpressionDecoder

        return ExpressionDecoder
    raise AttributeError(name)


def _bounds(mean, variance) -> tuple[int, int]:
    mu, var = (np.asarray(x, dtype=float)[2:4] for x in (mean, variance))
    if mu.shape != (2,) or var.shape != (2,) or np.any(var < 0):
        raise ValueError("Invalid BatchNorm length statistics")
    limits = np.floor(mu + 2 * np.sqrt(var))
    if not np.isfinite(limits).all() or np.any(limits < 0):
        raise ValueError("Invalid decoder length bounds")
    return int(limits[0]), int(limits[1])


class NumpyExpressionDecoder:
    """Evaluate the pretrained BatchNorm/MLP in float64, in inference mode."""

    def __init__(self, weights: Mapping, input_dim=12, hidden_dims=(32, 32, 32), max_exp_arg=88.0):
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg

        def read(key, shape):
            arr = np.asarray(weights[key], dtype=float)
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Expected finite {key} with shape {shape}")
            return arr

        width = input_dim + 1
        self.mean, var, self.scale, self.bias = (
            read("bn0." + k, (width,)) for k in ("running_mean", "running_var", "weight", "bias")
        )
        if np.any(var < 0):
            raise ValueError("Negative BatchNorm variance")
        self.std = np.sqrt(var + 1e-5)
        self.bounds = _bounds(self.mean, var)
        self.layers = []
        for i, size in enumerate([*hidden_dims, 1]):
            name = f"mlp.{2 * i + 1}"
            weight = read(name + ".weight", (size, width))
            self.layers.append((weight, read(name + ".bias", (size,))))
            width = size

    @classmethod
    def from_pretrained(cls, decoder_dir: str | Path) -> NumpyExpressionDecoder:
        """Read a local decoder without loading the language model."""
        folder = Path(decoder_dir)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        return cls(load_file(str(folder / "model.safetensors")), **config)

    def __call__(self, features, control_expression) -> np.ndarray:
        """Return one residual per row as [N, 1]. Supply mean-shift baselines here."""
        control = np.asarray(control_expression, dtype=float).reshape(-1, 1)
        features = np.asarray(features, dtype=float)
        if features.shape != (len(control), self.input_dim):
            raise ValueError(f"Expected features of shape {(len(control), self.input_dim)}")
        x = np.column_stack((features, control))
        if not np.isfinite(x).all() or np.any(control < 0):
            raise ValueError("Expected finite features and nonnegative baselines")
        x = (x - self.mean) / self.std * self.scale + self.bias
        for i, (weight, bias) in enumerate(self.layers):
            x = x @ weight.T + bias
            if i + 1 < len(self.layers):
                np.maximum(x, 0, out=x)
        # Only negative logits use the scaled exponential. At zero its value is zero.
        mask = x < 0
        scale = control[mask] + 1e-6
        x[mask] = scale * np.expm1(np.minimum(x[mask] / scale, self.max_exp_arg))
        if not np.isfinite(x).all():
            raise ValueError("Non-finite decoder output")
        return x + 1e-6

    forward = __call__


def _mentions(text, index):
    for token in text.split():
        if token[0] in "+-" and (gene := token[1:].upper()) in index:
            yield gene, int(token[0] == "-"), 0.0


def _scored_mentions(scores, index):
    counts = [0, 0]
    for token, rank, start, end, logp in scores:
        gene = token[1:].upper()
        side = int(token.startswith("-"))
        if (
            not token.startswith(("+", "-"))
            or gene not in index
            or rank != counts[side]
            or not 0 <= start < end
            or not np.isfinite(logp)
        ):
            raise ValueError(f"Invalid scored gene span for {token!r}")
        counts[side] += 1
        yield gene, side, logp / (end - start)


def _select(mentions, mode, bounds):
    """Return ordered (gene, side, rank, logp) entries and the two list lengths."""
    if mode not in {"official", "first", "dedup", "clean"}:
        raise ValueError(f"Unknown decoding mode: {mode}")
    if mode == "official":
        # The model-card scatter writes the entire down list after the up list.
        lists = ([], [])
        for gene, side, logp in mentions:
            lists[side].append((gene, side, len(lists[side]), logp))
        return lists[0] + lists[1], list(map(len, lists))
    raw, compact = [0, 0], [0, 0]
    seen, chosen = set(), []
    for gene, side, logp in mentions:
        original_rank = raw[side]
        raw[side] += 1
        if gene in seen:
            continue
        seen.add(gene)  # A clipped first appearance still owns the sign.
        if mode == "clean" and bounds is not None and compact[side] >= bounds[side]:
            continue
        rank = original_rank if mode == "first" else compact[side]
        chosen.append((gene, side, rank, logp))
        compact[side] += 1
    return chosen, raw if mode == "first" else compact


def clean_parse_genes(text: str, gene_to_idx: Mapping, bounds=None) -> tuple[list, list]:
    """Keep the first sign, ignore unknown genes, and optionally cap each direction.

    As in the model card, gene_to_idx has uppercase keys. Pass decoder.bounds
    to inspect exactly the lists used by clean reconstruction.
    """
    chosen, _ = _select(_mentions(text, gene_to_idx), "clean", bounds)
    lists = ([], [])
    for gene, side, _, _ in chosen:
        lists[side].append(gene)
    return lists


def _profile(genes, baseline):
    index = {gene.upper(): i for i, gene in enumerate(genes)}
    base = np.asarray(baseline, dtype=float)
    if not index or len(index) != len(genes) or "" in index:
        raise ValueError("Provide unique nonempty gene symbols")
    if base.shape != (len(index),) or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError("Expected a finite nonnegative baseline vector aligned to genes")
    return index, base


class CleanExpressionDecoder:
    """Use a NumPy or torch decoder with first-mention, rank and length fixes."""

    def __init__(self, decoder):
        if decoder.input_dim != 12:
            raise ValueError("Expected CellGemma's 12 mean-global input features")
        self.decoder = decoder
        if isinstance(decoder, NumpyExpressionDecoder):
            self.bounds = decoder.bounds
        else:
            decoder.eval()
            bn = decoder.bn0
            self.bounds = _bounds(
                bn.running_mean.detach().float().cpu().numpy(),
                bn.running_var.detach().float().cpu().numpy(),
            )

    @classmethod
    def from_pretrained(cls, decoder_dir: str | Path) -> CleanExpressionDecoder:
        return cls(NumpyExpressionDecoder.from_pretrained(decoder_dir))

    def _decode(self, mentions, index, base, mode):
        chosen, lengths = _select(mentions, mode, self.bounds)
        idx = np.fromiter((index[g] for g, *_ in chosen), dtype=np.intp)
        side, rank, lp = np.asarray([x[1:] for x in chosen], dtype=float).reshape(-1, 3).T
        features = np.zeros((len(idx), self.decoder.input_dim))
        features[:, 0], features[:, 1] = 1 - side, rank
        features[:, 2:4], features[:, -1] = lengths, 1.0
        if isinstance(self.decoder, NumpyExpressionDecoder):
            amp = self.decoder(features, base[idx]).ravel()
        else:
            import torch

            param = next(self.decoder.parameters())
            with torch.inference_mode():
                amp = (
                    self.decoder(
                        torch.as_tensor(features, dtype=param.dtype, device=param.device),
                        torch.as_tensor(base[idx], dtype=param.dtype, device=param.device),
                    )
                    .cpu()
                    .double()
                    .numpy()
                    .ravel()
                )
            if not np.isfinite(amp).all():
                raise ValueError("Non-finite decoder output")
        return idx, 1 - 2 * side, rank, lp, np.asarray(lengths)[side.astype(int)], amp

    def residual(self, text, genes, baseline, mode="clean") -> np.ndarray:
        """Return changes relative to the mean shift, with zero for absent genes."""
        index, base = _profile(genes, baseline)
        idx, *_, amp = self._decode(_mentions(text, index), index, base, mode)
        residual = np.zeros_like(base)
        residual[idx] = amp
        return residual

    def reconstruct(self, text, genes, ctrl_expr, baseline, mode="clean"):
        """Return (expression, expression - control) in the input gene order.

        official reproduces overwrite semantics. first preserves initial ranks
        and list lengths. dedup compacts both. clean also caps the two lists.
        Empty or entirely unknown lists return the mean-shift baseline.
        """
        residual = self.residual(text, genes, baseline, mode)
        ctrl = np.asarray(ctrl_expr, dtype=float)
        if ctrl.shape != residual.shape or not np.isfinite(ctrl).all() or np.any(ctrl < 0):
            raise ValueError("Control expression must be finite, nonnegative and aligned")
        expr = np.asarray(baseline, dtype=float) + residual
        return expr, expr - ctrl

    def rollout_state(self, rows: Sequence[Mapping], genes, baseline) -> np.ndarray:
        """Build [draw, 5, gene] sign/rank/mean logp/list length/residual arrays.

        Each row contains gene_scores in emitted order. Each score is
        (signed_symbol, original_rank, token_start, token_end, summed_logp).
        Token ranges are half-open and include the sign. Absent genes are zero.
        """
        if not rows or len({r.get("id") for r in rows}) != 1:
            raise ValueError("Expected draws for one condition")
        index, base = _profile(genes, baseline)
        state = np.zeros((len(rows), 5, len(index)))
        for row, output in zip(rows, state, strict=True):
            mentions = _scored_mentions(row["gene_scores"], index)
            idx, *values = self._decode(mentions, index, base, "clean")
            output[:, idx] = values
        return state


def reconstruct_clean(text, genes, ctrl_expr, baseline, decoder):
    """Drop-in replacement for the model-card reconstruct function."""
    if not isinstance(decoder, CleanExpressionDecoder):
        decoder = CleanExpressionDecoder(decoder)
    return decoder.reconstruct(text, genes, ctrl_expr, baseline)


def clean_mean_aggregate(preds) -> np.ndarray:
    """Average clean expression or LFC vectors for one condition across draws."""
    x = np.asarray(preds, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected finite predictions of shape [draws, genes]")
    return x.mean(axis=0)


def logprob_consensus_vote(sign, rank, logp, amplitude) -> np.ndarray:
    """Aggregate [draws, genes] arrays into residuals relative to the baseline.

    Each draw gives at most one signed vote per gene. Weight the winning sign
    by geometric token probability and reciprocal rank, then shrink weak votes.
    """
    sign, rank, logp, amp = (np.asarray(x, dtype=float) for x in (sign, rank, logp, amplitude))
    if sign.ndim != 2 or sign.shape[0] < 2 or not sign.size:
        raise ValueError("Consensus requires at least two draws")
    if any(x.shape != sign.shape or not np.isfinite(x).all() for x in (sign, rank, logp, amp)):
        raise ValueError("All vote arrays must be finite and have matching shapes")
    if not np.isin(sign, (-1, 0, 1)).all() or (rank < 0).any() or (logp > 0).any():
        raise ValueError("Invalid sign, rank or log probability")
    net = sign.sum(axis=0)
    active = (sign == np.sign(net)) & (sign != 0)
    strength = np.maximum(0, (np.abs(net) - 1) / (len(sign) - 1))
    weights = active * np.exp(logp) / (1 + rank)

    def median(x):
        return np.ma.median(np.ma.array(x, mask=~active), axis=0).filled(0.0)

    center = median(amp)
    radius = 1.5 * 1.4826 * median(abs(amp - center))
    winsorized = np.clip(amp, center - radius, center + radius)
    return strength * (weights * winsorized).sum(0) / np.maximum(1e-30, weights.sum(0))
