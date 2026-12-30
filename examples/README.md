# Replaying the first RHOXF2+SET sample

`rhoxf2_set.npz` is a compressed NumPy archive of aligned inputs for one
outlier in [Norman et al., GSE133344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344).
The benchmark groups cells into triples and uses the measured change in mean
log-normalized expression. This selected case isolates the overwrite and
BatchNorm out-of-distribution list-length failure mode; use all 48 pairs to
assess average performance.

| Key | Meaning |
| --- | --- |
| `genes` | Gene symbols in the original panel order |
| `ctrl` | Control expression |
| `baseline` | Nonnegative control plus the decoder's global mean shift, clipped after addition |
| `truth` | Measured perturbed expression minus control |
| `text` | First completion from [the audited revision](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) |
| `provenance` | JSON string with the model revision, source file SHA-256 digests, prompt and control hashes, sampling seed, and completion status |

Supply the matching Norman decoder folder separately (12 KB `model.safetensors`,
no 4B language model required). Run from the repository root:

```python
import numpy as np
from cellgemma_robust import CleanExpressionDecoder

decoder = CleanExpressionDecoder.from_pretrained("cellgemma-e4b/decoders/norman")
with np.load("examples/rhoxf2_set.npz", allow_pickle=False) as z:
    for mode in ("official", "first", "dedup", "clean"):
        _, delta = decoder.reconstruct(z["text"].item(), z["genes"], z["ctrl"], z["baseline"], mode)
        print(mode, np.mean((delta - z["truth"]) ** 2))
```
