"""Beat-synchronous subdivision-count head for verified S=2/3 regions."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


POSITIONS = (1 / 4, 1 / 3, 1 / 2, 2 / 3, 3 / 4)


def sample_beat_sync_features(encoder: torch.Tensor,
                              start_frames: torch.Tensor,
                              end_frames: torch.Tensor) -> torch.Tensor:
    """Sample transformer features at five interior fractions of beat intervals.

    This is the validated frozen-probe representation: linearly interpolate the
    512-D transformer output at 1/4, 1/3, 1/2, 2/3, and 3/4 between each pair of
    beat boundaries, then concatenate the five vectors (5 * 512 = 2560).
    Interpolation weights remain differentiable with respect to boundary times.
    """
    if encoder.ndim != 2:
        raise ValueError(f"encoder must be [frames,channels], got {tuple(encoder.shape)}")
    start_frames = torch.as_tensor(start_frames, device=encoder.device,
                                   dtype=torch.float32).reshape(-1)
    end_frames = torch.as_tensor(end_frames, device=encoder.device,
                                 dtype=torch.float32).reshape(-1)
    if start_frames.shape != end_frames.shape:
        raise ValueError("start/end interval counts differ")
    if not len(start_frames):
        return encoder.new_zeros((0, len(POSITIONS) * encoder.shape[-1]))
    pos = torch.as_tensor(POSITIONS, device=encoder.device, dtype=torch.float32)
    query = start_frames[:, None] + (end_frames - start_frames)[:, None] * pos[None]
    query = query.clamp(0, max(encoder.shape[0] - 1, 0))
    lo = query.floor().long()
    hi = (lo + 1).clamp_max(encoder.shape[0] - 1)
    weight = (query - lo.to(query.dtype)).unsqueeze(-1)
    left = encoder[lo]
    right = encoder[hi]
    sampled = left + weight.to(encoder.dtype) * (right - left)
    return sampled.reshape(len(start_frames), -1)


class SubdivisionCountHead(nn.Module):
    """Small MLP mapping one beat-synchronous feature vector to counts 2 or 3."""

    def __init__(self, encoder_dim: int = 512, hidden_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        feature_dim = len(POSITIONS) * int(encoder_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def class_composition_balanced_cross_entropy(logits: torch.Tensor,
                                             labels: torch.Tensor,
                                             compositions: list[str]) -> torch.Tensor:
    """Equal CE mass for count class, then composition, within the batch.

    This removes the effective class and composition-frequency advantage from
    the auxiliary loss. Missing/unknown labels never enter ``labels``; a batch
    with only one supported count still contributes its ordinary CE term.
    """
    if logits.ndim != 2 or logits.shape[-1] != 2:
        raise ValueError("count logits must have shape [intervals,2]")
    labels = torch.as_tensor(labels, device=logits.device, dtype=torch.long)
    if labels.shape != (len(logits),) or len(compositions) != len(logits):
        raise ValueError("count labels/compositions do not match logits")
    if not len(labels):
        return logits.sum() * 0.0
    row_loss = F.cross_entropy(logits.float(), labels, reduction="none")
    class_terms = []
    for cls in (0, 1):
        comp_terms = []
        class_ix = torch.nonzero(labels == cls, as_tuple=False).flatten().tolist()
        if not class_ix:
            continue
        comp_buckets: dict[str, list[int]] = {}
        for ix in class_ix:
            comp_buckets.setdefault(str(compositions[ix]), []).append(ix)
        for indices in comp_buckets.values():
            comp_terms.append(row_loss[indices].mean())
        class_terms.append(torch.stack(comp_terms).mean())
    return torch.stack(class_terms).mean() if class_terms else logits.sum() * 0.0
