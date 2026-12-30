"""Optional PyTorch implementation of Google's CellGemma decoder architecture."""

from __future__ import annotations

import json
from pathlib import Path

try:
    import torch
    from safetensors.torch import load_file
    from torch import nn
except ImportError as exc:
    raise ImportError("Install cellgemma-robust[torch] to use ExpressionDecoder") from exc

from .decoder import _bounds


class ExpressionDecoder(nn.Module):
    """Checkpoint-compatible BatchNorm and MLP from the CellGemma model card."""

    def __init__(self, input_dim, hidden_dims, max_exp_arg=88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        width = input_dim + 1
        self.bn0 = nn.BatchNorm1d(width)
        # Checkpoints contain both bn0.* and mlp.0.* for the same module.
        modules = [self.bn0]
        for next_width in hidden_dims:
            modules.extend((nn.Linear(width, next_width), nn.ReLU()))
            width = next_width
        self.mlp = nn.Sequential(*modules, nn.Linear(width, 1))

    def forward(self, features, control_expression):
        baseline = control_expression.reshape(-1, 1)
        raw = self.mlp(torch.cat((features, baseline), dim=1))
        eps = 1e-6
        scale = baseline - torch.where(raw >= 0, eps, -eps)
        arg = torch.clamp_max(raw / scale, self.max_exp_arg)
        return torch.where(raw > 0, raw, scale * (arg.exp() - 1)) + eps

    @property
    def bounds(self) -> tuple[int, int]:
        return _bounds(
            self.bn0.running_mean.detach().float().cpu().numpy(),
            self.bn0.running_var.detach().float().cpu().numpy(),
        )

    @classmethod
    def from_pretrained(cls, decoder_dir: str | Path) -> ExpressionDecoder:
        """Load one local decoder on CPU in evaluation mode."""
        folder = Path(decoder_dir)
        decoder = cls(**json.loads((folder / "config.json").read_text(encoding="utf-8")))
        decoder.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
        return decoder.eval()
