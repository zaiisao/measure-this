"""Selected six-class metrical readout and canonical numerator mapping."""

from __future__ import annotations

import torch
from torch import nn


GS_CLASSES = (
    (2, 2), (3, 2), (4, 2),
    (2, 3), (3, 3), (4, 3),
)
CANONICAL_NUMERATORS = (2, 3, 4, 6, 9, 12)


def canonical_numerator(g: int, s: int) -> int:
    """Return the conventional numerator for supported simple/compound meter."""
    if (g, s) not in GS_CLASSES:
        raise ValueError(f"Unsupported metrical structure: G={g}, S={s}")
    return g if s == 2 else 3 * g


class MetricalReadout(nn.Module):
    """The selected C0 linear readout: 512-D frame features to six G/S logits."""

    def __init__(self, input_dim: int = 512, num_classes: int = len(GS_CLASSES)):
        super().__init__()
        if int(num_classes) != len(GS_CLASSES):
            raise ValueError("the selected metrical readout has exactly six classes")
        self.proj = nn.Linear(input_dim, len(GS_CLASSES))

    def forward(self, encoder_features: torch.Tensor) -> torch.Tensor:
        return self.proj(encoder_features.float())

    def recording_probabilities(self, encoder_features: torch.Tensor) -> torch.Tensor:
        return self(encoder_features).softmax(dim=-1).mean(dim=-2)


def marginalize_gs(probabilities: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginalize six (G,S) classes to G and S in the historical class order."""
    if probabilities.shape[-1] != len(GS_CLASSES):
        raise ValueError("expected six probabilities ordered as G2/G3/G4 by S2 then S3")
    by_s = probabilities.reshape(*probabilities.shape[:-1], 2, 3)
    return by_s.sum(dim=-2), by_s.sum(dim=-1)


def fuse_g_probabilities(readout_g: torch.Tensor,
                         acf_g: torch.Tensor) -> torch.Tensor:
    """Equal-weight product-of-experts fusion used in Experiment 16."""
    if readout_g.shape != acf_g.shape or readout_g.shape[-1] != 3:
        raise ValueError("C0-I and ACF G distributions must have matching [...,3] shapes")
    product = readout_g.clamp_min(1e-12) * acf_g.clamp_min(1e-12)
    return product / product.sum(dim=-1, keepdim=True)


def joint_gs_probabilities(g_probabilities: torch.Tensor,
                           s_probabilities: torch.Tensor) -> torch.Tensor:
    """Form the historical unconditional-G approximation used for joint scoring."""
    if g_probabilities.shape[-1] != 3 or s_probabilities.shape[-1] != 2:
        raise ValueError("expected G [...,3] and S [...,2] distributions")
    return torch.cat((s_probabilities[..., 0:1] * g_probabilities,
                      s_probabilities[..., 1:2] * g_probabilities), dim=-1)


def canonical_numerator_probabilities(
    joint_probabilities: torch.Tensor,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Map joint G/S probabilities to conventional numerator classes.
    This mapping does not recover the written denominator and is restricted
    to the six supported simple and compound metrical structures.
    """
    if joint_probabilities.shape[-1] != len(GS_CLASSES):
        raise ValueError("expected six joint G/S probabilities")
    return joint_probabilities, CANONICAL_NUMERATORS
