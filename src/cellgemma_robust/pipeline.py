"""CellGemma generation using the official mean-global task and clean reconstruction."""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

from .decoder import CleanExpressionDecoder, clean_mean_aggregate

# Fixed model-card instruction. Changing words or line breaks changes generation.
_PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _top(values, genes):
    ranked = np.argsort(values)[::-1]
    return " ".join(genes[i] for i in ranked[values[ranked] > 0][:1000])


def _prompt(description, genes, ctrl, baseline):
    return (
        f"{_PREAMBLE}\n\n{description}\n\n"
        f"Source: {_top(ctrl, genes)}\n\n"
        f"Mean Global prediction: {_top(baseline, genes)}\nTarget: "
    )


def _profile(genes, expression, shifts):
    genes = [g.upper() for g in genes]
    ctrl = np.asarray(expression, dtype=np.float32)
    if not genes or len(set(genes)) != len(genes) or ctrl.shape != (len(genes),):
        raise ValueError("Control requires unique genes and one expression value per gene")
    if not np.isfinite(ctrl).all() or (ctrl < 0).any() or not ctrl.any():
        raise ValueError("Control expression must be finite, nonnegative and nonempty")
    missing = set(genes).difference(shifts)
    if missing:
        raise ValueError(f"{len(missing)} control genes missing from this decoder's mean shifts")
    delta = np.array([shifts[g] for g in genes], dtype=np.float32)
    baseline = np.maximum(0, ctrl + delta)
    if not np.isfinite(delta).all() or not np.isfinite(baseline).all():
        raise ValueError("Decoder prior must be finite")
    return genes, ctrl, baseline


class RobustCellGemma:
    """Generate signed gene lists and average the cleaned residuals.

    Use from_pretrained() or supply an existing tokenizer, model in eval mode
    and local CellGemma data directory. The checkpoint bundles sample controls
    for Tahoe and K562. For other datasets pass control=(genes, ctrl_expr) on
    the decoder's expression scale. The returned genes index every vector.
    """

    def __init__(self, tokenizer, model, model_dir):
        self.tokenizer = tokenizer
        self.model = model
        self.model_dir = Path(model_dir)
        self._decoders = {}

    @classmethod
    def from_pretrained(
        cls,
        model_id_or_dir="google/cellgemma-e4b",
        *,
        use_kernels=False,
        revision=None,
        local_files_only=False,
        cache_dir=None,
        token=None,
        **model_kwargs,
    ):
        """Load model, tokenizer, controls and decoder files from the same snapshot.

        The default is bfloat16 on one CUDA device if available, CPU otherwise.
        Explicit device_map settings are forwarded to Transformers.
        """
        try:
            import torch
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Generation requires pip install 'cellgemma-robust[torch]'") from exc

        directory = Path(model_id_or_dir).expanduser()
        if not directory.is_dir():
            directory = Path(
                snapshot_download(
                    repo_id=str(model_id_or_dir),
                    revision=revision,
                    cache_dir=cache_dir,
                    token=token,
                    local_files_only=local_files_only,
                    allow_patterns=["*.json", "*.safetensors", "*.model"],
                )
            )
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        tokenizer.padding_side = "left"
        if "torch_dtype" not in model_kwargs:
            model_kwargs.setdefault("dtype", torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, use_kernels=use_kernels, **model_kwargs
        ).eval()
        if model_kwargs.get("device_map") is None and torch.cuda.is_available():
            model.to("cuda")
        return cls(tokenizer, model, directory)

    @cached_property
    def _controls(self):
        return _read(self.model_dir / "controls_sample.json")

    @cached_property
    def _knowledge(self):
        return _read(self.model_dir / "kg_sentences.json")

    def _context(self, dataset, cell_idx, control):
        if not dataset.isidentifier():
            raise ValueError("Expected a decoder dataset name")
        if control is None:
            if dataset not in self._controls:
                raise ValueError(f"{dataset} requires a matched control=(genes, ctrl_expr)")
            samples = self._controls[dataset]
            if not 0 <= cell_idx < len(samples["cells"]):
                raise ValueError(f"cell_idx outside sample controls for {dataset}")
            control = samples["genes"], samples["cells"][cell_idx]["expression"]
        elif cell_idx != 0:
            raise ValueError("Use either a custom control or a sample cell_idx")
        if dataset not in self._decoders:
            folder = self.model_dir / "decoders" / dataset
            shifts = _read(folder / "mean_delta_global.json")
            self._decoders[dataset] = (
                CleanExpressionDecoder.from_pretrained(folder),
                {g.upper(): x for g, x in shifts.items()},
            )
        decoder, shifts = self._decoders[dataset]
        return decoder, _profile(*control, shifts)

    def _sample(self, prompt, n_samples, no_repeat, temperature, max_new_tokens, seed):
        import torch

        from .logits import GeneNoRepeatLogitsProcessor

        tok = self.tokenizer
        device = self.model.device
        inputs = tok(
            f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n",
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)
        width = inputs["input_ids"].shape[1]
        stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
        processors = [GeneNoRepeatLogitsProcessor(tok, width)] if no_repeat else []
        # Keep reproducibility local to this call and its sampling device.
        devices = [device] if device.type == "cuda" else []
        with torch.inference_mode(), torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            outputs = self.model.generate(
                **inputs,
                num_return_sequences=n_samples,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                logits_processor=processors,
                pad_token_id=tok.pad_token_id,
                eos_token_id=stops,
                return_dict_in_generate=False,
            )
        texts, capped = [], []
        for ids in outputs[:, width:].cpu().tolist():
            end = next((i for i, token in enumerate(ids) if token in stops), None)
            texts.append(tok.decode(ids[:end], skip_special_tokens=True).strip())
            capped.append(end is None and len(ids) == max_new_tokens)
        return texts, capped

    def _predict(
        self,
        description,
        dataset,
        *,
        cell_idx=0,
        control=None,
        n_samples=8,
        no_repeat=True,
        temperature=0.7,
        max_new_tokens=8192,
        seed=42,
    ):
        if (
            not isinstance(n_samples, int)
            or n_samples < 1
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
            or not np.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("n_samples, max_new_tokens and temperature must be positive")
        decoder, (genes, ctrl, baseline) = self._context(dataset, cell_idx, control)
        prompt = _prompt(description, genes, ctrl, baseline)
        texts, capped = self._sample(
            prompt, n_samples, no_repeat, temperature, max_new_tokens, seed
        )
        residual = clean_mean_aggregate([decoder.residual(t, genes, baseline) for t in texts])
        expr = baseline + residual
        return {
            "genes": genes,
            "expr": expr,
            "lfc": expr - ctrl,
            "residual": residual,
            "baseline": baseline,
            "control": ctrl,
            "texts": texts,
            "text": texts[0],
            "capped": capped,
            "dataset": dataset,
            "seed": seed,
            "n_samples": n_samples,
        }

    def predict_drug(
        self,
        smiles,
        *,
        drug_name="Unknown",
        concentration="0.5 uM",
        dataset="tahoe",
        canonicalize=True,
        n_samples=8,
        no_repeat=True,
        **kwargs,
    ):
        """Predict one structure. The default concentration is a model-card example.

        Additional options: cell_idx, control, temperature, max_new_tokens, seed.
        Set canonicalize=False to send an already validated spelling unchanged.
        """
        if canonicalize:
            from .smiles import canonicalize_smiles

            smiles = canonicalize_smiles(smiles)
        if not isinstance(smiles, str) or not smiles or any(c.isspace() for c in smiles):
            raise ValueError("Expected a nonempty SMILES string without whitespace")
        description = (
            f"Drug name: {drug_name}\nDrug SMILES: {smiles}\nConcentration: {concentration}"
        )
        result = self._predict(
            description, dataset, n_samples=n_samples, no_repeat=no_repeat, **kwargs
        )
        result["smiles"] = smiles
        return result

    def predict_genetic(
        self, gene, *, dataset="k562", task="knockdown", n_samples=8, no_repeat=True, **kwargs
    ):
        """Describe each gene with its official knowledge graph sentence.

        Use '+' for combinations. For activation use task='activation' with a
        matched decoder and control. Sampling options are shared with predict_drug.
        """
        if task not in ("knockdown", "activation"):
            raise ValueError("Expected knockdown or activation")
        symbols = [g.strip().upper() for g in gene.split("+")]
        if not all(g in self._knowledge for g in symbols):
            raise ValueError("Unknown gene in the CellGemma knowledge graph")
        description = "\n".join(f"Gene {task}: {self._knowledge[g].strip()}" for g in symbols)
        return self._predict(
            description, dataset, n_samples=n_samples, no_repeat=no_repeat, **kwargs
        )

    def audit_smiles_stability(self, smiles, *, n=3, seed=42, threshold=0.5, **kwargs):
        """Compare single draws under a common seed, changing only SMILES spelling."""
        from .smiles import (
            canonicalize_smiles,
            compute_rewriting_stability,
            enumerate_equivalent_smiles,
        )

        if "canonicalize" in kwargs or kwargs.pop("n_samples", 1) != 1:
            raise ValueError("The audit requires one draw per distinct spelling")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must lie in [0, 1]")
        canonical = canonicalize_smiles(smiles)
        variants = enumerate_equivalent_smiles(canonical, n=n, seed=seed)
        predictions = [
            self.predict_drug(s, canonicalize=False, n_samples=1, seed=seed, **kwargs)
            for s in [canonical, *variants]
        ]
        scores = compute_rewriting_stability(predictions[0], predictions[1:], threshold=threshold)
        return {
            **scores,
            "canonical": canonical,
            "rewrites": variants,
            "samples_per_smiles": 1,
            "capped": [p["capped"][0] for p in predictions],
            "seed": seed,
        }
