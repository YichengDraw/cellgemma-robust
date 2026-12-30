"""Validate the wrapper against saved prompts and tokens without model inference."""

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from cellgemma_robust.pipeline import RobustCellGemma, _profile, _prompt


def test_input_checks_happen_before_sampling():
    wrapper = RobustCellGemma(None, None, ".")
    for params in ({"n_samples": 0}, {"temperature": np.nan}, {"max_new_tokens": -1}):
        with pytest.raises(ValueError, match="positive"):
            wrapper.predict_drug("C", canonicalize=False, **params)
    with pytest.raises(ValueError, match="SMILES"):
        wrapper.predict_drug("non canonical", canonicalize=False)
    with pytest.raises(ValueError, match="activation"):
        wrapper.predict_genetic("", task="unsupported")
    with pytest.raises(ValueError, match="threshold"):
        wrapper.audit_smiles_stability("C", threshold=2)


@pytest.mark.parametrize(
    ("genes", "values", "shifts"),
    [
        (["x", "X"], [1, 1], {"X": 0}),
        (["X"], [np.nan], {"X": 1}),
        (["X"], [1], {}),
        (["X"], [[1]], {"X": 1}),
        (["X"], [0], {"X": 1}),
        (["X"], [1], {"X": -np.inf}),
    ],
)
def test_axis_or_scale_errors(genes, values, shifts):
    with pytest.raises(ValueError):
        _profile(genes, values, shifts)


def test_ranked_fields_stop_at_positive_values():
    axes = ["A", "B", "C"]
    prompt = _prompt("description", axes, np.array([1, 2, 0]), np.array([3, 0, 5]))
    assert prompt.endswith("description\n\nSource: B A\n\nMean Global prediction: C A\nTarget: ")


@pytest.fixture(scope="module")
def archive():
    if not os.getenv("CELLGEMMA_ARCHIVE"):
        pytest.skip("requires archived prompts and the matching model directory")
    return Path(os.environ["CELLGEMMA_ARCHIVE"])


def _draw(root, batch):
    with gzip.open(root / "phase2/b2v1" / batch / "generations.jsonl.gz", "rt") as fh:
        return json.loads(next(fh))


def test_sample_and_custom_controls_match_archived_prompt_hashes(archive):
    wrapper = RobustCellGemma(None, None, archive / "cellgemma-e4b")
    _, profile = wrapper._context("k562", 0, None)
    assert len(profile[0]) == len(profile[1]) == len(profile[2]) > 0
    with pytest.raises(ValueError, match="cell_idx"):
        wrapper._context("tahoe", -1, None)
    with pytest.raises(ValueError, match="matched control"):
        wrapper._context("norman", 0, None)
    row = _draw(archive, "pair_000")
    with np.load(archive / "data/phase1/panel.npz") as data:
        control = data["genes"], data["ctrl"]

    def archived_draw(prompt, *args):
        assert hashlib.sha256(prompt.encode()).hexdigest() == row["prompt_sha256"]
        return [row["text"]], [not row["completed"]]

    wrapper._sample = archived_draw
    result = wrapper.predict_genetic(
        row["id"], task="activation", dataset="norman", control=control, n_samples=1
    )
    assert result["text"] == row["text"]
    assert result["capped"] == [not row["completed"]]
    np.testing.assert_allclose(result["expr"] - result["control"], result["lfc"])


def test_offline_drug_token_replay_and_mean(archive, monkeypatch):
    """Only the language-model generation call is replaced by real archived IDs."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("rdkit")
    panel = json.loads((archive / "phase2/smiles/panel.json").read_text())
    rows = [_draw(archive, batch) for batch in ("smiles_024", "smiles_120")]
    assert {r["arm"] for r in rows} == {"canonical", "repeat"}
    assert rows[0]["id"] == rows[1]["id"]
    compound = next(d for d in panel["panel"] if d["name"] == rows[0]["id"])

    class ArchivedGeneration:
        device = torch.device("cpu")

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            assert kwargs["num_return_sequences"] == len(rows)
            assert kwargs["do_sample"] and not kwargs["logits_processor"]
            assert input_ids.shape == (1, rows[0]["input_length"])
            wrapped = wrapper.tokenizer.decode(input_ids[0], skip_special_tokens=False)
            body = wrapped.removeprefix("<bos><|turn>user\n").removesuffix(
                "<turn|>\n<|turn>model\n"
            )
            assert hashlib.sha256(body.encode()).hexdigest() == rows[0]["prompt_sha256"]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(row["token_ids"]) for row in rows],
                batch_first=True,
                padding_value=kwargs["pad_token_id"],
            )
            return torch.cat((input_ids.expand(len(rows), -1), ids), 1)

    def load(directory, **kwargs):
        assert kwargs["local_files_only"] and not kwargs["use_kernels"]
        return ArchivedGeneration()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    wrapper = RobustCellGemma.from_pretrained(
        archive / "cellgemma-e4b", device_map="cpu", local_files_only=True
    )
    rng = torch.get_rng_state()
    result = wrapper.predict_drug(compound["variants"][0], n_samples=len(rows), no_repeat=False)
    assert torch.equal(rng, torch.get_rng_state())
    assert result["smiles"] == compound["canonical"]
    assert result["texts"] == [row["text"] for row in rows]
    assert result["capped"] == [not row["completed"] for row in rows]
    decoder, profile = wrapper._context("tahoe", 0, None)
    values = [decoder.reconstruct(row["text"], *profile)[1] for row in rows]
    np.testing.assert_allclose(result["lfc"], np.mean(values, axis=0), atol=1e-12)


def test_audit_preserves_all_archived_rewritings(archive):
    """Recover each frozen prompt and the signed-list scores from the real archive."""
    pytest.importorskip("rdkit")
    panel = json.loads((archive / "phase2/smiles/panel.json").read_text())
    rows = [_draw(archive, f"smiles_{i:03d}") for i in (24, 48, 72, 96)]
    compound = next(d for d in panel["panel"] if d["name"] == rows[0]["id"])
    reference = json.loads((archive / "phase2/results/phase2_smiles_metrics.json").read_text())
    equivalent = reference["per_perturbation"][compound["name"]]["equivalent"]
    draws = iter(rows)

    def archived_draw(prompt, n_samples, no_repeat, temperature, max_new_tokens, seed):
        row = next(draws)
        assert n_samples == 1 and not no_repeat
        assert hashlib.sha256(prompt.encode()).hexdigest() == row["prompt_sha256"]
        return [row["text"]], [not row["completed"]]

    wrapper = RobustCellGemma(None, None, archive / "cellgemma-e4b")
    wrapper._sample = archived_draw
    result = wrapper.audit_smiles_stability(
        compound["canonical"], seed=compound["seed"], no_repeat=False
    )
    assert result["rewrites"] == compound["variants"]
    assert result["capped"] == [not row["completed"] for row in rows]
    # The continuous residuals use clean decoding. Signed terms are unchanged.
    for metric in ("signed_jaccard", "rank_spearman"):
        assert result[metric] == pytest.approx(equivalent[metric], abs=1e-12)
