# cellgemma-robust

Drop-in clean decoder, repeat-masking logits processor, SMILES canonicalization guard, and grouped residual calibration for [Google CellGemma (`google/cellgemma-e4b`)](https://huggingface.co/google/cellgemma-e4b).

`v0.2.0` · Python 3.10+ · Apache-2.0 · CPU replay (NumPy + safetensors) & GPU generation (PyTorch + Transformers)

## Install

```bash
# Core package (CPU replay, clean decoder, grouped calibration, CLI)
pip install git+https://github.com/YichengDraw/cellgemma-robust.git

# With GPU generation (PyTorch + Transformers) and RDKit SMILES guard
pip install "cellgemma-robust[torch,chem] @ git+https://github.com/YichengDraw/cellgemma-robust.git"
```

From a local clone:

```bash
pip install -e .
pip install -e '.[torch,chem]'
```

The core reads local decoder weights with NumPy and `safetensors`. Model weights are downloaded separately from Hugging Face.

## 1-line fix for existing model-card code

Keep your existing generation loop, `text`, `genes`, `ctrl_expr`, `baseline`, and loaded PyTorch `decoder`, and replace the [model-card `reconstruct()`](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md):

```python
from cellgemma_robust import reconstruct_clean as reconstruct

expr, lfc = reconstruct(text, genes, ctrl_expr, baseline, decoder)
```

### Two-layer repeat protection

1. **During generation**, pass `GeneNoRepeatLogitsProcessor` to `model.generate()`. Once a signed gene appears after the prompt, it masks whole tokens for that gene after either sign as well as fused signed tokens.
2. **After decoding**, run `reconstruct_clean()`. It deduplicates case-insensitively across both signs (keeping the first mention), compacts ranks, and caps out-of-distribution list lengths to the decoder's BatchNorm $\lfloor\mu + 2\sigma\rfloor$ bounds.

```python
from cellgemma_robust import GeneNoRepeatLogitsProcessor

processor = GeneNoRepeatLogitsProcessor(tokenizer, inputs["input_ids"].shape[1])
outputs = model.generate(**inputs, logits_processor=[processor], do_sample=True)
```

Both layers are needed: across 6,672 constrained draws, the model still bypassed whole-token masking once by emitting `+CCS` and later spelling the same gene via subwords `c` + `CS`. Post-hoc `reconstruct_clean()` catches split-token duplicates.

## 3-line high-level wrapper

```python
from cellgemma_robust import RobustCellGemma

model = RobustCellGemma.from_pretrained("google/cellgemma-e4b", use_kernels=False)
prediction = model.predict_drug("CN(C)C(=N)NC(=N)N", concentration="0.5 uM")
```

Defaults: RDKit canonical isomeric SMILES (`canonicalize=True`), hidden drug name, temperature `0.7`, seed `42`, 8 repeat-masked draws, 8,192-token cap per draw, and mean clean reconstruction. Check `prediction["capped"]` before interpreting `prediction["lfc"]`.

```python
knockdown = model.predict_genetic("PPARG", dataset="k562", n_samples=1)
audit = model.audit_smiles_stability("CN(C)C(=N)NC(=N)N", n=3, seed=42)
print(audit["signed_jaccard"], audit["fragility_warning"])
```

For custom assays, pass the decoder name and a matched `control=(genes, ctrl_expr)`. Genetic activation accepts `task="activation"` with a single gene or a `+`-separated pair.

## 20-line CPU reproduction (no 4B weights needed)

Download only the 12 KB Norman decoder weights and replay the included real `RHOXF2+SET` draw (`examples/rhoxf2_set.npz`):

```bash
pip install -e . huggingface_hub
hf download google/cellgemma-e4b \
  --revision 6212145e0131d3744171739ea5232afc6aaa7c76 \
  --local-dir cellgemma-e4b --include 'decoders/norman/*'
python docs/replay_cellgemma_issue.py cellgemma-e4b
```

This single non-truncated completion (7,301 tokens; 3,391 `+` and 159 `-` entries; up-list length **12.68 SD** above Norman BatchNorm mean `454.07`) contributed 53.1% of Norman first-draw MSE. Step-by-step replay on the exact same text (verified in [`docs/decoder_replay.json`](docs/decoder_replay.json)):

| Decoding step on the same text | MSE vs measured LFC | Notes |
| --- | ---: | --- |
| `official` (model-card scatter) | `0.34820` | Later repeats overwrite earlier ranks; `-` overrides `+`; raw lengths |
| `first` (first mention across signs) | `0.24797` | Stops overwrite, keeps original ranks & raw lengths |
| `dedup` (compact ranks & recompute lengths) | `0.12039` | Removes duplicate inflation, still passes OOD list length to BatchNorm |
| `clean` (add BatchNorm $\lfloor\mu + 2\sigma\rfloor$ cap) | `0.00735` | **47.4×** total reduction (**16.4×** from the BatchNorm cap beyond dedup) |

CLI shortcuts:

```bash
cellgemma-robust canonicalize 'CN(C)C(=N)NC(=N)N'
cellgemma-robust inspect-decoder-bounds cellgemma-e4b
cellgemma-robust replay-compare examples/rhoxf2_set.npz --decoder-dir cellgemma-e4b/decoders/norman
```

## Key audit results across four perturbation modalities

All measurements use `google/cellgemma-e4b` at revision [`6212145e01`](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) across **14,072 GPU completions** and **1,346 jointly Benjamini–Hochberg–adjusted paired sign-flip tests**. Full details and per-task caveats are in [`docs/deepmind_cellgemma_issue_report.md`](docs/deepmind_cellgemma_issue_report.md).

![Four perturbation tasks benchmark](assets/fig1_four_modality_overview.png)

Values are mean within-condition Pearson correlation between predicted and measured log fold changes across local held-out units (95% bootstrap CI in brackets):

| Task | Local held-out units | Original (1 draw) | Mean shift | Clean (8 draws) | Calibrated [95% CI] | LoRA (8 draws) | Domain linear reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Norman K562 double activation | 48 pairs | `0.4736` | `0.6036` | `0.6407` | `0.7085` `[0.6655, 0.7468]` | `0.6413` | `0.8318` (measured singles sum) |
| HepG2 knockdown | 48 targets | `0.1309` | `0.1617` | `0.1686` | `0.1741` `[0.1210, 0.2320]` | `0.1718` | `0.1954` matched / `0.2357` full |
| ↳ VCC subset of HepG2 | 30 targets | `0.1134` | `0.1582` | `0.1577` | `0.1634` `[0.0981, 0.2372]` | `0.1618` | `0.1917` matched / `0.2288` full |
| SciPlex 3 MCF7 drugs (10 µM) | 48 Murcko scaffolds | `-0.0008` | `0.0059` | `0.0075` | `0.0434` `[0.0223, 0.0667]` | `0.0125` | `0.2663` (Morgan Ridge, wins 47/48) |
| Parse 10M memory CD4 T cells | 6 donors | `0.0981` | `0.0785` | `0.2164` | `0.2856` `[0.2573, 0.3124]` | `0.2206` | `0.3479` (cytokine Ridge) |

Practical takeaways:
- **Cleaning alone vs. multi-draw + local calibration:** Replaying the same 8 Norman draws with `clean` lifts Pearson `0.5988 → 0.6403` (`+0.0415`), while cleaning single draws alone leaves single-draw $R^2$ negative on all 4 tasks (and slightly raises single-draw HepG2 MSE `0.0107 → 0.0117`). Most accuracy and MSE gains come from multi-draw aggregation plus in-domain calibration (on HepG2, local 120-target calibration cuts MSE by **41.9%** vs. transferring Norman calibration, `0.005387 → 0.003130`).
- **Parse donor resolution:** Calibration beats mean shift in 6/6 donors (`+0.2071`), with final 1,346-test adjusted `q = 0.0503` (bounded by $2^6 = 64$ exact sign flips).
- **Local splits:** DeepMind has not published sample-level pretraining/fine-tuning manifests for `google/cellgemma-e4b`; splits above enforce strict local train/test separation (and 0 Murcko scaffold / connectivity overlap on SciPlex).

![Norman decoder and calibration ablation](assets/fig2_norman_decoder_and_calibration.png)

## SMILES canonicalization, TTA, and LoRA negative results

Always canonicalize SMILES with `SMILESGuard.canonicalize_smiles()` before querying `CellGemma`.

![SMILES W-shape fragility across 24 blinded compounds](assets/fig4a_smiles_fragility_w_shape.png)

- **W-shaped instability (24 blinded Tahoe compounds):** Rewriting the *same* molecule as an RDKit-verified equivalent SMILES drops Signed Jaccard from `0.6571` (canonical repeat) to **`0.2444`** — lower than switching to a *different* structural analog (mean Tanimoto `0.811`, **`0.4325`**; gap `-0.1881`, `q = 0.00047`). On 48 held-out SciPlex scaffolds, canonical repeat vs. rewrite drops `0.4205 → 0.2199` (`q = 0.00025`).
- **8× SMILES-TTA fails on unseen scaffolds:** Averaging 8 equivalent SMILES changes calibrated SciPlex Pearson by `+0.0019 [-0.0071, +0.0121]` (`q = 0.788`).
- **Scaffold-split SMILES-enumeration LoRA also fails to generalize:** Training LoRA (`9.08M` params) on 75 scaffolds (15 val, 48 held-out test) modestly raises rewrite overlap (`+0.0251`, `q = 0.0085`) while leaving measured Pearson unchanged (`+0.0033 [-0.0010, +0.0080]`, `q = 0.242`), hurting rank Spearman (`-0.0584`) and MSE, pushing rewrite token-limit truncation from `86.2% → 97.0%`, and showing zero transfer to Tahoe (`-0.0023`). Non-drug Pearson retention passed across Norman, HepG2, and Parse.

## Supervised calibration API (opt-in)

For assays with matched training perturbations and token log-probabilities, `CalibExpressionDecoder` fits a 39-feature grouped Ridge residual calibrator (keep `groups` strictly disjoint by target, scaffold, or donor; minimum 5 distinct groups):

```python
from cellgemma_robust import CalibExpressionDecoder, extract_rollout_features, logprob_consensus_vote

state = decoder.rollout_state(rows, genes, base)
sign, rank, logp, length, amplitude = state.transpose(1, 0, 2)
vote_lfc = base.astype(float) - ctrl + logprob_consensus_vote(sign, rank, logp, amplitude)

X = extract_rollout_features(state, ctrl, base)
cal = CalibExpressionDecoder().fit(X_train, y_train, groups=pert_ids)
cal.save("calibration.json")
calibrated_lfc = CalibExpressionDecoder.load("calibration.json").predict(X, ctrl_expr=ctrl, baseline=base)
```

## Related community work

This audit and package were developed independently in late December 2026 against the unchanged initial release of `google/cellgemma-e4b` (`6212145e01`). Earlier Hugging Face community threads documented related issues on the same checkpoint:
- Duplicate-gene overwrite in `parse_genes()` / `reconstruct()`: [PR #8](https://huggingface.co/google/cellgemma-e4b/discussions/8) (`rpinho1`) and [PR #38](https://huggingface.co/google/cellgemma-e4b/discussions/38) (`mabusimsala`).
- 8,192-token truncation, tail sign flips, and SMILES string sensitivity: [Discussion #9](https://huggingface.co/google/cellgemma-e4b/discussions/9) (`dsugurtuna`) and [Discussion #35](https://huggingface.co/google/cellgemma-e4b/discussions/35) (`JunK18`).
- Additive baselines, PBMC QLoRA, diagnostics, calibration wrappers, and multi-domain audits: [Discussions #26](https://huggingface.co/google/cellgemma-e4b/discussions/26), [#27](https://huggingface.co/google/cellgemma-e4b/discussions/27), [#28](https://huggingface.co/google/cellgemma-e4b/discussions/28), [#34](https://huggingface.co/google/cellgemma-e4b/discussions/34), and [#41](https://huggingface.co/google/cellgemma-e4b/discussions/41).

This repository builds on and extends that landscape with: (1) the frozen-BatchNorm out-of-distribution list-length cap (`16.4×` extra MSE drop beyond dedup on `RHOXF2+SET`), (2) the two-layer repeat mask + post-hoc clean defense addressing split-token bypass (`+CCS` → `c`+`CS`), (3) the W-shaped analog comparison and 48-unseen-scaffold Morgan Ridge benchmark, and (4) controlled negative results on both SMILES-TTA and scaffold-split SMILES-enumeration LoRA across all four official modalities.

## 中文速用

```bash
pip install "cellgemma-robust[torch,chem] @ git+https://github.com/YichengDraw/cellgemma-robust.git"
```

已有官方脚本时，直接 `from cellgemma_robust import reconstruct_clean as reconstruct` 替换 `reconstruct()`，并在 `model.generate()` 中加入 `GeneNoRepeatLogitsProcessor`；药物查询前先调用 `SMILESGuard.canonicalize_smiles()`。只做纯 CPU 文本回放时安装核心包即可。

## Tests

```bash
pip install -e '.[dev]'
pytest -q
ruff check .
```

Tests that require full local `google/cellgemma-e4b` weights, `torch`, or `rdkit` skip automatically when those optional dependencies or `CELLGEMMA_ARCHIVE` are absent.
