# cellgemma-robust

Drop-in clean decoder, repeat-masking logits processor, SMILES canonicalization guard, and grouped residual calibration for [Google CellGemma (`google/cellgemma-e4b`)](https://huggingface.co/google/cellgemma-e4b).

`v0.2.0` · Python 3.10+ · Apache-2.0 · CPU replay (NumPy + safetensors) & GPU generation (PyTorch + Transformers)

## Key findings (14,072 GPU runs, 4 perturbation modalities)

1. **Same drug, different SMILES shifts output more than switching drugs.** Across 24 blinded compounds (Tahoe A549), rewriting a molecule as an equivalent RDKit SMILES drops signed gene overlap from `0.6571` to **`0.2444`** — lower than a *different* structural analog (**`0.4325`**, mean Tanimoto `0.811`; `q = 0.00047`).
2. **Neither SMILES-TTA nor SMILES LoRA fixes unseen drug scaffolds.** On 48 held-out Murcko scaffolds (SciPlex 3), 8× SMILES-TTA (`+0.0019`, `q = 0.788`) and scaffold-split SMILES-enumeration LoRA (`+0.0033`, `q = 0.242`; token-limit truncation worsened `86.2% → 97.0%`) both fail to improve accuracy. A plain Morgan-fingerprint Ridge still beats calibrated CellGemma on **47/48** scaffolds (`0.2663` vs `0.0434`).
3. **Long outputs overflow the official decoder's frozen BatchNorm.** Beyond duplicate-gene overwrites, raw list lengths push `ExpressionDecoder`'s `BatchNorm1d` out of range (up to **12.68 SD** above training mean). Capping lengths at $\lfloor\mu + 2\sigma\rfloor$ cuts MSE **16.4×** beyond deduplication (**47.4×** total on `RHOXF2+SET`: `0.34820 → 0.12039 → 0.00735`).
4. **Two-layer repeat protection + local calibration move the needle.** Whole-token repeat masking can still be bypassed by split tokens (`+CCS` → `c`+`CS`, `1/6,672` draws), so generation masking and post-hoc cleaning are both required. Combined with local calibration, Norman Pearson rises `0.4736 → 0.7085` (vs `0.6036` mean shift) and HepG2 MSE drops **41.9%** vs transferred calibration.

![SMILES fragility across 24 blinded compounds](assets/fig4a_smiles_fragility_w_shape.png)

![Four perturbation tasks benchmark](assets/fig1_four_modality_overview.png)

### Four-modality benchmark (`google/cellgemma-e4b`, rev `6212145e01`)

Mean within-condition Pearson correlation across local held-out units (95% bootstrap CI in brackets; 1,346 jointly BH-adjusted paired tests):

| Task | Local held-out units | Original (1 draw) | Mean shift | Clean (8 draws) | Calibrated [95% CI] | LoRA (8 draws) | Domain linear reference |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Norman K562 double activation | 48 pairs | `0.4736` | `0.6036` | `0.6407` | `0.7085` `[0.6655, 0.7468]` | `0.6413` | `0.8318` (measured singles sum) |
| HepG2 knockdown | 48 targets | `0.1309` | `0.1617` | `0.1686` | `0.1741` `[0.1210, 0.2320]` | `0.1718` | `0.1954` matched / `0.2357` full |
| ↳ VCC subset of HepG2 | 30 targets | `0.1134` | `0.1582` | `0.1577` | `0.1634` `[0.0981, 0.2372]` | `0.1618` | `0.1917` matched / `0.2288` full |
| SciPlex 3 MCF7 drugs (10 µM) | 48 Murcko scaffolds | `-0.0008` | `0.0059` | `0.0075` | `0.0434` `[0.0223, 0.0667]` | `0.0125` | `0.2663` (Morgan Ridge, 47/48) |
| Parse 10M memory CD4 T cells | 6 donors | `0.0981` | `0.0785` | `0.2164` | `0.2856` `[0.2573, 0.3124]` | `0.2206` | `0.3479` (cytokine Ridge) |

Notes: single-draw cleaning alone leaves single-draw $R^2$ negative across all 4 tasks (multi-draw + local calibration drives most gains); Parse beats mean shift in 6/6 donors (`q = 0.0503` across all 1,346 tests); DeepMind has not published sample-level training manifests, so splits are local held-out. Full numbers and diagnostics are in [`docs/deepmind_cellgemma_issue_report.md`](docs/deepmind_cellgemma_issue_report.md).

<details>
<summary>Norman decoder & calibration ablation plot</summary>

![Norman decoder and calibration ablation](assets/fig2_norman_decoder_and_calibration.png)

</details>

## Quick start

```bash
# Core (CPU replay, clean decoder, grouped calibration, CLI)
pip install git+https://github.com/YichengDraw/cellgemma-robust.git

# With GPU generation (PyTorch + Transformers) and RDKit SMILES guard
pip install "cellgemma-robust[torch,chem] @ git+https://github.com/YichengDraw/cellgemma-robust.git"
```

### Drop-in 1-line decoder fix + repeat mask

Keep your existing model-card loop and swap `reconstruct()`:

```python
from cellgemma_robust import GeneNoRepeatLogitsProcessor, reconstruct_clean as reconstruct

processor = GeneNoRepeatLogitsProcessor(tokenizer, inputs["input_ids"].shape[1])
outputs = model.generate(**inputs, logits_processor=[processor], do_sample=True)
expr, lfc = reconstruct(text, genes, ctrl_expr, baseline, decoder)
```

### 3-line wrapper (canonical SMILES + masked draws + clean mean)

```python
from cellgemma_robust import RobustCellGemma

model = RobustCellGemma.from_pretrained("google/cellgemma-e4b", use_kernels=False)
pred = model.predict_drug("CN(C)C(=N)NC(=N)N", concentration="0.5 uM")
```

Also supports `model.predict_genetic("PPARG", dataset="k562")`, `model.audit_smiles_stability(...)`, `SMILESGuard.canonicalize_smiles(...)`, and opt-in grouped Ridge calibration (`CalibExpressionDecoder`).

## 20-line CPU reproduction (no 4B model weights)

Download only the 12 KB Norman decoder and replay the included real `RHOXF2+SET` draw (`examples/rhoxf2_set.npz`):

```bash
pip install -e . huggingface_hub
hf download google/cellgemma-e4b \
  --revision 6212145e0131d3744171739ea5232afc6aaa7c76 \
  --local-dir cellgemma-e4b --include 'decoders/norman/*'
python docs/replay_cellgemma_issue.py cellgemma-e4b
```

| Same text, step-by-step decoding | MSE vs measured LFC |
| --- | ---: |
| `official` (model-card scatter) | `0.34820` |
| `first` (first mention across signs) | `0.24797` |
| `dedup` (compact ranks & recompute lengths) | `0.12039` |
| `clean` (+ BatchNorm $\lfloor\mu + 2\sigma\rfloor$ length cap) | **`0.00735`** |

Matches [`docs/decoder_replay.json`](docs/decoder_replay.json). CLI helpers: `cellgemma-robust canonicalize`, `inspect-decoder-bounds`, `replay-compare`.

## Related community work

Developed independently in late December 2026 against the unchanged initial release of `google/cellgemma-e4b` (`6212145e01`). Earlier Hugging Face threads on the same checkpoint reported duplicate-gene overwrites ([PR #8](https://huggingface.co/google/cellgemma-e4b/discussions/8), [PR #38](https://huggingface.co/google/cellgemma-e4b/discussions/38)), 8,192-token truncation and SMILES sensitivity ([#9](https://huggingface.co/google/cellgemma-e4b/discussions/9), [#35](https://huggingface.co/google/cellgemma-e4b/discussions/35)), additive baselines, QLoRA, diagnostics, calibration wrappers, and multi-domain audits ([#26](https://huggingface.co/google/cellgemma-e4b/discussions/26), [#27](https://huggingface.co/google/cellgemma-e4b/discussions/27), [#28](https://huggingface.co/google/cellgemma-e4b/discussions/28), [#34](https://huggingface.co/google/cellgemma-e4b/discussions/34), [#41](https://huggingface.co/google/cellgemma-e4b/discussions/41)).

This package and audit add: the frozen-BatchNorm length cap (`16.4×` extra MSE reduction beyond dedup), split-token repeat bypass (`+CCS` → `c`+`CS`) + two-layer defense, W-shaped analog comparison, 48-unseen-scaffold Morgan Ridge benchmark, and controlled negative results on SMILES-TTA and scaffold-split SMILES LoRA.

## Tests

```bash
pip install -e '.[dev]'
pytest -q && ruff check .
```
