# CellGemma E4B: BatchNorm length extrapolation, split-token repeat bypass, SMILES sensitivity, and four-modality baselines

Thank you for releasing `google/cellgemma-e4b`, example code, and assay-specific decoders. We conducted an independent audit of [the initial release (`6212145e01`)](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) across four perturbation modalities (14,072 GPU completions; 1,346 jointly Benjamini–Hochberg–adjusted paired tests).

**Relation to earlier community reports.** Earlier Hugging Face discussions on the same unmodified commit already flagged duplicate-gene overwrites ([PR #8](https://huggingface.co/google/cellgemma-e4b/discussions/8), [PR #38](https://huggingface.co/google/cellgemma-e4b/discussions/38)), 8,192-token truncation and SMILES sensitivity ([Discussion #9](https://huggingface.co/google/cellgemma-e4b/discussions/9), [Discussion #35](https://huggingface.co/google/cellgemma-e4b/discussions/35)), additive baselines, diagnostics, calibration wrappers, QLoRA, and multi-domain audits ([#26](https://huggingface.co/google/cellgemma-e4b/discussions/26), [#27](https://huggingface.co/google/cellgemma-e4b/discussions/27), [#28](https://huggingface.co/google/cellgemma-e4b/discussions/28), [#34](https://huggingface.co/google/cellgemma-e4b/discussions/34), [#41](https://huggingface.co/google/cellgemma-e4b/discussions/41)). Below we report four concrete extensions—including a BatchNorm out-of-distribution length effect beyond deduplication, a split-token repeat-mask bypass, and controlled negative tests of SMILES-TTA and scaffold-split SMILES-enumeration LoRA (directly answering the open augmentation question raised in [#35](https://huggingface.co/google/cellgemma-e4b/discussions/35)).

## 1. Beyond deduplication: BatchNorm list-length extrapolation in `reconstruct()`

As noted in [#8](https://huggingface.co/google/cellgemma-e4b/discussions/8) and [#38](https://huggingface.co/google/cellgemma-e4b/discussions/38), the model-card `reconstruct()` scatters upregulated genes then downregulated genes into a NumPy array, letting later repeats overwrite earlier high-confidence ranks and letting `-` override `+`. In addition, both raw list lengths (`len(up)`, `len(down)`) are fed into **every** row of `ExpressionDecoder`'s frozen `BatchNorm1d`, so extreme list lengths distort the predicted amplitude even for genes mentioned only once.

Across 696 initial archived outputs, 660 contained repeated symbols and 10,196 output–gene pairs had both signs. Adding a whole-gene repeat mask (`GeneNoRepeatLogitsProcessor`) removes whole-token repeats across all four modalities:

| Test panel | Original repeat fraction | Masked | Masked draws reaching 8,192-token limit |
| --- | ---: | ---: | ---: |
| Norman double activation | 15.13% | 0% | 31.25% |
| HepG2 knockdown | 17.81% | 0% | 50.26% |
| SciPlex canonical drug input | 26.27% | 0% | 74.48% |
| Parse memory CD4 T cells | 12.46% | 0% | 27.43% |

**Decomposing overwrite vs. BatchNorm OOD length.** The first Norman `RHOXF2+SET` draw stopped normally at 7,301 tokens (non-truncated). Its 3,391 `+` and 159 `-` entries put the up-list length **12.68 BatchNorm scale units** above Norman's running mean of `454.07` (scale `231.57`). That single completion contributed 53.1% of Norman's total first-draw MSE across 48 pairs.

| Same text, cumulative changes | MSE vs measured expression change |
| --- | ---: |
| Model-card scatter (`official`) | `0.34820` |
| First occurrence across signs, keep original ranks and lengths (`first`) | `0.24797` |
| Compact ranks and recompute lengths (`dedup`, equivalent to PR #8 / #38) | `0.12039` |
| Also cap each list at BatchNorm $\lfloor\mu + 2\sigma\rfloor$ and recompute lengths (`clean`) | `0.00735` |

Capping each list at the decoder's input BatchNorm $\lfloor\mu + 2\sigma\rfloor$ (`917` up, `996` down for Norman) cuts MSE an additional **16.4×** beyond deduplication (**47.4×** total on this case; median ratio across 48 pairs is `1.05`). Cleaning the same eight draws across all 48 Norman pairs lifts mean Pearson from `0.5988` to `0.6403` (`+0.0415`, 95% CI `[0.0241, 0.0580]`). On HepG2, cleaning single draws alone slightly raised first-draw MSE (`0.010727 → 0.011701`), and single-draw clean $R^2$ remains negative across all four panels—multi-draw aggregation and in-domain calibration drive most of the gain. Exposing repeat counts, sign conflicts, and BatchNorm length warnings in the official decoder with an assay-configurable cap policy would help downstream users.

**20-line CPU reproduction (no 4B model weights needed):**

```bash
pip install -e . huggingface_hub
hf download google/cellgemma-e4b \
  --revision 6212145e0131d3744171739ea5232afc6aaa7c76 \
  --local-dir cellgemma-e4b --include 'decoders/norman/*'
python docs/replay_cellgemma_issue.py cellgemma-e4b
```

The script prints input SHA-256 digests, BatchNorm diagnostics, and all four MSE values (archived in [`docs/decoder_replay.json`](decoder_replay.json)). For existing model-card loops, `from cellgemma_robust import reconstruct_clean as reconstruct` is a drop-in replacement.

## 2. A whole-gene logits mask can miss split-token gene spellings

`GeneNoRepeatLogitsProcessor` blocks any previously emitted whole-gene token after either sign. On the third SciPlex SMILES rewrite of one compound, the model emitted `+CCS` and later emitted the sign followed by two subword tokens `c` + `CS`. After detokenization and case normalization, both map to `CCS`.

This occurred in **1/6,672** constrained draws across the base/adapter audit (the same cached draw accounts for **1/5,040** in the four-task run). Even when using a generation-time logits processor, a post-hoc check on normalized detokenized symbols (`reconstruct_clean`) is still required.

## 3. Equivalent SMILES disrupt agreement more than switching to a structural analog—and neither TTA nor small-scale LoRA fixes unseen scaffolds

Holding the control fixed and hiding drug names across 24 compounds in Tahoe A549 (0.5 µM), we compared each completion to its canonical anchor (molecular identity verified by RDKit canonical isomeric SMILES and InChIKey):

| Input | Signed Jaccard | Rank Spearman | Residual Pearson |
| --- | ---: | ---: | ---: |
| Repeat canonical input | `0.6571` | `0.6468` | `0.6432` |
| Same molecule, equivalent SMILES | `0.2444` | `-0.0562` | `0.3151` |
| Structural analog (mean Tanimoto `0.811`) | `0.4325` | `0.2625` | `0.4912` |
| Unrelated control (mean Tanimoto `0.066`) | `0.1667` | `-0.2369` | `0.2385` |

Rewrites drop `-0.1881` below different structural analogs (`[-0.2789, -0.0975]`, `q = 0.00047`). On 48 held-out SciPlex Murcko scaffolds (MCF7, 10 µM, 24 h), signed Jaccard drops from `0.4205` (canonical repeat) to `0.2199` (equivalent rewrite; `q = 0.00025`).

We directly tested the two most natural remedies on the 48 unseen SciPlex scaffolds:
- **8× SMILES test-time augmentation (SMILES-TTA):** One draw across each of 8 equivalent SMILES vs. 8 canonical draws changed calibrated Pearson by `+0.0019 [-0.0071, +0.0121]` (`q = 0.7879`; uncalibrated clean moved `0.0075 → -0.0111`).
- **Scaffold-split SMILES-enumeration LoRA:** Trained on 75 scaffolds, selected on 15 validation scaffolds, and evaluated on the 48 unseen test scaffolds (9.08M adapted parameters, with Norman single-gene replay). Under matched uncalibrated clean decoding (8 draws × 3 rewrites), signed Jaccard rose `+0.0251 [+0.0095, +0.0412]` (`q = 0.0085`), but measured Pearson changed by only `+0.0033 [-0.0010, +0.0080]` (`q = 0.2415`), rank Spearman dropped `-0.0584`, MSE increased, and the share of rewrites hitting the 8,192-token cap rose from `86.2%` to `97.0%`. Cross-assay transfer on the 24 Tahoe compounds moved rewrite Jaccard by `-0.0023 [-0.0295, +0.0209]`. Non-drug Pearson retention passed across Norman, HepG2, and Parse.

Specifying the exact canonicalization toolkit/version on the model card and canonicalizing inputs before routine inference (`SMILESGuard.canonicalize_smiles()`) avoids silent representation drift. Fixing unseen-scaffold generalization likely requires large-scale pretraining over diverse SMILES traversals or graph-level molecular conditioning rather than inference-time TTA or small-scale LoRA.

## 4. Four-modality benchmark against domain-matched linear baselines

Each entry is mean within-condition Pearson correlation between predicted and measured log fold changes across local held-out units. Calibration fits a 39-feature grouped Ridge residual model on disjoint local training units using 8 repeat-masked draws.

| Task and local test unit | First draw | Mean shift | Clean (8) | Calibrated (8) | Domain linear reference |
| --- | ---: | ---: | ---: | ---: | --- |
| Norman, 48 pairs | `0.4736` | `0.6036` | `0.6407` | `0.7085` | `0.8318` (measured singles added, wins 45/48) |
| HepG2, 48 targets | `0.1309` | `0.1617` | `0.1686` | `0.1741` | `0.1954` matched (120) / `0.2357` full (2,284), KG Ridge |
| VCC subset, 30 of those targets | `0.1134` | `0.1582` | `0.1577` | `0.1634` | `0.1917` matched / `0.2288` full, KG Ridge |
| SciPlex, 48 Murcko scaffolds | `-0.0008` | `0.0059` | `0.0075` | `0.0434` | `0.2663` (Morgan Ridge on same 96 drugs, wins 47/48) |
| Parse, 6 donors | `0.0981` | `0.0785` | `0.2164` | `0.2856` | `0.3479` (cytokine Ridge) |

- **In-domain calibration matters:** On HepG2, fitting calibration on 120 local targets cuts MSE by **41.9%** compared with transferring Norman calibration (`0.005387 → 0.003130`, `q = 0.00025`).
- **Parse donor resolution:** Calibration beats mean shift in 6/6 donors (`+0.2071`, exact two-sided `p = 0.03125`, final 1,346-test `q = 0.0503`).
- **Split transparency:** Echoing [Discussion #1](https://huggingface.co/google/cellgemma-e4b/discussions/1), sample-level pretraining and fine-tuning split manifests for `google/cellgemma-e4b` would greatly aid external benchmarking of scaffold and donor generalization.

Source panels: [Norman (GSE133344)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344), [HepG2 (GSE264667)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264667), [SciPlex 3 (GSM4150378)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378), and [Parse 10M PBMC](https://www.parsebiosciences.com/datasets/10-million-human-pbmcs-in-a-single-experiment/).
