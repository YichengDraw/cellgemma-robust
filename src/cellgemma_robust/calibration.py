"""Label-free rollout features and grouped, nested Ridge calibration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# Names, order and dtype match the frozen Phase 2 feature matrices.
FEATURES = (
    "prior",
    "prior_abs",
    "prior_logbase",
    "ctrl",
    "baseline_expr",
    "logbase",
    "consensus",
    "clean_average",
    "std_amplitude",
    "signed_freq",
    "consensus_freq",
    "sign_consistency",
    "rank",
    "std_rank",
    "mean_logp",
    "dedup_len",
    "borda",
    "direction",
    "signed_logrank",
    "signed_recip",
    "signed_borda",
    "signed_borda_logp",
    "signed_confidence",
    "signed_stability",
    "signed_length",
    "signed_baseline",
    "support_prior",
    "support_base",
    "best",
    "best_signed",
    "conflict",
    "positive_mean",
    "negative_mean",
    "positive_borda",
    "negative_borda",
    "clean_x_support",
    "clean_x_logp",
    "clean_x_logbase",
    "clean_x_std_rank",
)
_PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)


def _profiles(ctrl_expr, baseline, n_genes):
    ctrl, base = (np.asarray(a, dtype=float) for a in (ctrl_expr, baseline))
    if ctrl.shape != (n_genes,) or base.shape != ctrl.shape:
        raise ValueError("Expected one control and baseline value per gene")
    if not (np.isfinite(ctrl).all() and np.isfinite(base).all()) or (base < 0).any():
        raise ValueError("Expected finite profiles and a nonnegative baseline")
    return ctrl, base


def extract_rollout_features(state, ctrl_expr, baseline) -> np.ndarray:
    """Return the Phase 2 float32 [genes, 39] matrix for one condition.

    Pass CleanExpressionDecoder.rollout_state output [draws, 5, genes] with
    sign, zero-based rank, mean token log probability, retained list length,
    and signed decoder residual. Absent entries are zero in all channels.
    'consensus_freq' is frequency, 'rank' and 'std_rank' summarize present
    ranks. The baseline is the expression after applying the mean shift.
    """
    from .decoder import logprob_consensus_vote

    state = np.asarray(state, dtype=float)
    if state.ndim != 3 or state.shape[0] < 2 or state.shape[1] != 5 or not state.shape[2]:
        raise ValueError("Expected state shaped [at least two draws, 5, genes]")
    ctrl, base = _profiles(ctrl_expr, baseline, state.shape[2])
    sign, rank, logp, length, amp = state.transpose(1, 0, 2)
    if not np.isfinite(length).all() or (rank[sign != 0] >= length[sign != 0]).any():
        raise ValueError("Present ranks must be smaller than the retained list lengths")
    if (np.any(state, axis=1) & (sign == 0)).any():
        raise ValueError("Absent genes must have all-zero state")
    vote = logprob_consensus_vote(sign, rank, logp, amp)
    present = np.abs(sign)
    count = present.sum(0).clip(min=1)

    def avg(x):
        return (x * present).sum(0) / count

    prior = base - ctrl
    direction = np.sign(sign.sum(0))
    signed_freq = sign.mean(0)
    freq = present.mean(0)
    agreement = np.abs(sign.sum(0)) / count
    mean_rank = avg(rank)
    rank_std = np.sqrt(avg((rank - mean_rank) ** 2))
    prob, size = avg(logp), avg(length)
    inv = 1 / (1 + rank)
    borda = avg(inv)
    best = (inv * present).max(0)
    logbase = np.log1p(base)
    clean = amp.mean(0)
    features = np.column_stack(
        [
            prior,
            abs(prior),
            prior * logbase,
            ctrl,
            base,
            logbase,
            vote,
            clean,
            amp.std(0),
            signed_freq,
            freq,
            agreement,
            mean_rank,
            rank_std,
            prob,
            size,
            borda,
            direction,
            signed_freq * np.log1p(mean_rank),
            signed_freq / (1 + mean_rank),
            signed_freq * borda,
            signed_freq * borda * prob,
            signed_freq * prob,
            signed_freq * rank_std,
            signed_freq * size,
            signed_freq * logbase,
            freq * prior,
            freq * logbase,
            best,
            direction * best,
            (1 - agreement) * freq,
            (amp * (sign > 0)).mean(0),
            (amp * (sign < 0)).mean(0),
            (inv * (sign > 0)).mean(0),
            (inv * (sign < 0)).mean(0),
            clean * freq,
            clean * prob,
            clean * logbase,
            clean * rank_std,
        ]
    ).astype(np.float32)
    if features.shape != (len(ctrl), len(FEATURES)) or not np.isfinite(features).all():
        raise ValueError("Invalid rollout features")
    return features


def _group_grams(X, y, groups):
    """Compute a mean outer product per group, in first-seen ID order."""
    x, y = np.asarray(X), np.asarray(y)
    if x.ndim not in (2, 3) or not x.size or x.shape[:-1] != y.shape:
        raise ValueError(
            "X must be [rows, features] or [groups, genes, features], y.shape = X.shape[:-1]"
        )
    ids = np.asarray(groups)
    if ids.shape != (len(x),) or ids.dtype.kind not in "iufUO":
        raise ValueError("Expected one perturbation ID per first-axis entry")
    if ids.dtype.kind == "f" and not np.isfinite(ids).all():
        raise ValueError("Group IDs must be finite")
    if ids.dtype.kind == "O":
        if not all(isinstance(s, (str, int, np.integer)) for s in ids):
            raise ValueError("Group IDs must be strings or integers")
        ids = ids.astype(str)
    labels, starts, inverse = np.unique(ids, return_index=True, return_inverse=True)
    labels = labels.astype(str)
    if any(not s.strip() for s in labels):
        raise ValueError("Group IDs must be nonempty")
    order = np.argsort(starts)
    members = np.split(np.argsort(inverse, kind="stable"), np.cumsum(np.bincount(inverse))[:-1])
    grams = []
    for i in order:
        rows = members[i]
        xy = np.column_stack((x[rows].reshape(-1, x.shape[-1]), y[rows].ravel())).astype(
            float, copy=False
        )
        if not np.isfinite(xy).all():
            raise ValueError("Expected finite training data")
        grams.append(xy.T @ xy / len(xy))
    return labels[order], np.stack(grams)


def _ridge(gram, penalty):
    # Only training groups contribute to the per-column scales, even in the inner CV.
    a = gram[:-1, :-1]
    scale = np.sqrt(a.diagonal())
    scale[scale == 0] = 1.0
    normalized = a / scale[:, None] / scale[None]
    coef = np.linalg.solve(normalized + np.eye(len(a)) * penalty, gram[:-1, -1] / scale) / scale
    if not np.isfinite(coef).all():
        raise ValueError("Nonfinite Ridge coefficients")
    return coef


def _loss(gram, coef):
    v = np.append(coef, -1.0)
    return float(v @ gram @ v)


class CalibExpressionDecoder:
    """No-intercept Ridge with equal perturbation weights and group-exclusive CV.

    Use the observed LFC minus (baseline - ctrl_expr) as y. Each distinct
    perturbation contributes once regardless of its row count. Group order
    follows first appearance. All held-out groups stay outside feature scaling,
    penalty selection and fitting for their outer-fold scores. The final model
    selects the penalty by cross-validation on all training groups, then refits.
    """

    def __init__(self, *, penalties=_PENALTIES, n_splits=5, seed=20261228):
        self.penalties = tuple(float(v) for v in penalties)
        if not self.penalties or any(p <= 0 or not np.isfinite(p) for p in self.penalties):
            raise ValueError("Expected finite positive Ridge penalties")
        if not isinstance(n_splits, (int, np.integer)) or n_splits < 3:
            raise ValueError("Nested CV requires at least three folds")
        self.n_splits = int(n_splits)
        self.seed = int(seed)

    def fit(self, X_train, y_train, groups):
        """Fit [rows, features] or [conditions, genes, features] with first-axis group IDs."""
        ids, grams = _group_grams(X_train, y_train, groups)
        if len(ids) < self.n_splits:
            raise ValueError("Need at least n_splits distinct perturbation groups")
        indices = np.random.default_rng(self.seed).permutation(len(ids))
        blocks = np.array_split(indices, self.n_splits)
        pooled = [grams[block].sum(0) for block in blocks]
        folds = list(range(len(blocks)))

        def select(train):
            table = []
            for penalty in self.penalties:
                errors = {}
                for v in train:
                    gram = np.sum([pooled[i] for i in train if i != v], axis=0)
                    errors[str(v)] = _loss(pooled[v], _ridge(gram, penalty)) / len(blocks[v])
                mse = sum(errors[str(i)] * len(blocks[i]) for i in train) / sum(
                    len(blocks[i]) for i in train
                )
                table.append({"penalty": penalty, "mse": mse, "validation_mse": errors})
            chosen = min(table, key=lambda row: (row["mse"], -row["penalty"]))["penalty"]
            return _ridge(np.sum([pooled[i] for i in train], axis=0), chosen), chosen, table

        outer, loss = [], 0.0
        for v, block in enumerate(blocks):
            coef, penalty, table = select([i for i in folds if i != v])
            err = _loss(pooled[v], coef)
            loss += err
            outer.append(
                {
                    "excluded_block": v,
                    "penalty": penalty,
                    "table": table,
                    "mse": err / len(block),
                    "coefficients": coef.tolist(),
                }
            )
        coef, penalty, table = select(folds)
        names = (
            list(FEATURES) if len(coef) == len(FEATURES) else [f"x{i}" for i in range(len(coef))]
        )
        self._set_model(
            {
                "blocks": [ids[ix].tolist() for ix in blocks],
                "outer": outer,
                "n": len(ids),
                "seed": self.seed,
                "penalty": penalty,
                "oof_mse": loss / len(ids),
                "full_cv": table,
                "features": names,
                "coefficients": coef.tolist(),
            }
        )
        return self

    def _set_model(self, model):
        coef = np.asarray(model["coefficients"], dtype=float)
        if coef.ndim != 1 or not coef.size or not np.isfinite(coef).all():
            raise ValueError("Invalid calibration coefficients")
        if len(model["features"]) != len(coef) or (
            len(coef) == len(FEATURES) and model["features"] != list(FEATURES)
        ):
            raise ValueError("Calibration feature names or order differ")
        self.alpha_, self.oof_mse_ = float(model["penalty"]), float(model["oof_mse"])
        if self.alpha_ not in self.penalties or not np.isfinite(self.oof_mse_):
            raise ValueError("Invalid calibration penalty or OOF MSE")
        self.coef_, self.n_features_in_ = coef, len(coef)
        self.cv_results_ = model

    def _check_fitted(self):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit or load a calibration model first")

    def predict(self, X, *, ctrl_expr=None, baseline=None):
        """Return residuals, or clipped-expression LFC if both profiles are given."""
        self._check_fitted()
        x = np.asarray(X, dtype=float)
        if x.ndim not in (2, 3) or not x.size or x.shape[-1] != self.n_features_in_:
            raise ValueError("Unexpected calibration feature dimensions")
        residual = x @ self.coef_
        if not np.isfinite(residual).all():
            raise ValueError("Nonfinite calibration prediction")
        if ctrl_expr is None and baseline is None:
            return residual
        ctrl, base = _profiles(ctrl_expr, baseline, x.shape[-2])
        return np.maximum(0, base + residual) - ctrl

    def save(self, path):
        """Write deterministic, inspectable JSON containing the nested CV audit."""
        self._check_fitted()
        contents = json.dumps(self.cv_results_, allow_nan=False, sort_keys=True, indent=2)
        Path(path).write_text(contents + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Read a saved model or an original Phase 2 calibration JSON file."""
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            penalties = [row["penalty"] for row in model["full_cv"]]
            obj = cls(penalties=penalties, n_splits=len(model["blocks"]), seed=model["seed"])
            obj._set_model(model)
        except (KeyError, TypeError) as exc:
            raise ValueError("Incomplete calibration model") from exc
        return obj
