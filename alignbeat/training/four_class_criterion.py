"""Four-class, partial-label hard-EM objective for DB/B/SD/BG alignment.

Class order is DB, B, SD, BG. Candidate-specific unmatched-class masks encode
subdivision completeness: complete verified score regions use BG alone, while
regions without verified SD use SD+BG. Candidate region -1 is reserved for
padding that is ineligible for matching and unmatched loss.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from alignbeat.training.dp import subset_select_dp


DB, BEAT, SD, BG = range(4)
FOUR_CLASS_NAMES = ("DB", "B", "SD", "BG")


def _log_mass(log_probs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Log probability mass for one or more boolean class subsets."""
    return torch.logsumexp(log_probs.masked_fill(~masks, -torch.inf), dim=-1)


def build_match_cost(
    log_probs: torch.Tensor,
    t_hat: torch.Tensor,
    target_times: torch.Tensor,
    target_class_masks: torch.Tensor,
    target_regions: torch.Tensor,
    candidate_unmatched_masks: torch.Tensor,
    candidate_regions: torch.Tensor,
    lambda_l1: float,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Construct the assignment-consistent pair cost matrix [M, N].

    ``candidate_regions == -1`` marks padding/ineligible candidates that receive
    no unmatched loss and cannot match any target. Otherwise a target can match
    only candidates from its own annotation region.
    """
    n = log_probs.shape[0]
    m = target_times.numel()
    if m and (not target_class_masks.any(dim=-1).all()):
        raise ValueError("every target must permit at least one class")
    if n and ((candidate_regions >= 0) != candidate_unmatched_masks.any(dim=-1)).any():
        raise ValueError("supervised candidate regions and unmatched masks disagree")

    target_log_mass = torch.logsumexp(
        log_probs.unsqueeze(0).masked_fill(~target_class_masks[:, None, :], -torch.inf),
        dim=-1,
    )
    unmatched_log_mass = _log_mass(log_probs, candidate_unmatched_masks)
    cost = (
        -target_log_mass
        + float(gamma) * unmatched_log_mass.unsqueeze(0)
        + float(lambda_l1) * (target_times[:, None] - t_hat[None, :]).abs()
    )
    eligible = (target_regions[:, None] == candidate_regions[None, :]) & (
        candidate_regions[None, :] >= 0
    )
    return cost.masked_fill(~eligible, torch.inf)


class FourClassSubsetCriterion(nn.Module):
    """One ordered hard assignment over beat and verified SD-grid targets."""

    def __init__(
        self,
        window_seconds: float = 30.0,
        f_measure_tolerance: float = 0.07,
        gamma: float = 1.0,
        meter_prior=None,
    ):
        super().__init__()
        if window_seconds <= 0 or f_measure_tolerance <= 0:
            raise ValueError("window_seconds and F-measure tolerance must be positive")
        self.window_seconds = float(window_seconds)
        self.laplace_b = float(f_measure_tolerance) / (2.0 * self.window_seconds)
        self.lambda_l1 = 1.0 / self.laplace_b
        self.gamma = float(gamma)
        # Retained for shared Algorithm 5 decoding in alignbeat.integration.subset.
        self.meter_prior = meter_prior or {}

    def forward(self, class_logits: torch.Tensor, t_hat: torch.Tensor, targets: list[dict]):
        log_probs = F.log_softmax(class_logits.float(), dim=-1)
        zero = class_logits.float().sum() * 0.0
        class_terms, time_terms, unmatched_terms = [], [], []
        residuals, assignments, candidate_counts = [], [], []

        for b, target in enumerate(targets):
            times = target["times"].to(device=class_logits.device, dtype=torch.float32)
            masks = target["class_masks"].to(device=class_logits.device, dtype=torch.bool)
            regions = target["target_regions"].to(device=class_logits.device, dtype=torch.long)
            unmatched_masks = target["candidate_unmatched_masks"].to(
                device=class_logits.device, dtype=torch.bool
            )
            candidate_regions = target["candidate_regions"].to(
                device=class_logits.device, dtype=torch.long
            )
            n, m = class_logits.shape[1], times.numel()
            lp = log_probs[b]

            if m:
                with torch.no_grad():
                    costs = build_match_cost(
                        lp.detach(),
                        t_hat[b].detach().float(),
                        times,
                        masks,
                        regions,
                        unmatched_masks,
                        candidate_regions,
                        self.lambda_l1,
                        self.gamma,
                    )
                    sigma_np = subset_select_dp(costs.cpu().numpy())
                    sigma = torch.as_tensor(sigma_np, device=lp.device, dtype=torch.long)
                matched_lp = lp[sigma]
                matched_mass = torch.logsumexp(
                    matched_lp.masked_fill(~masks, -torch.inf), dim=-1
                )
                class_terms.append(-matched_mass.sum())
                residual = (times - t_hat[b, sigma].float()).abs()
                time_terms.append(residual.sum() / self.laplace_b)
                residuals.append(residual.detach())
                matched = torch.zeros(n, dtype=torch.bool, device=lp.device)
                matched[sigma] = True
                assignments.append(sigma_np)
            else:
                matched = torch.zeros(n, dtype=torch.bool, device=lp.device)
                assignments.append(np.empty(0, dtype=np.int64))

            supervised = candidate_regions >= 0
            unmatched = supervised & ~matched
            if unmatched.any():
                candidate_mass = _log_mass(lp, unmatched_masks)
                unmatched_terms.append(-self.gamma * candidate_mass[unmatched].sum())
            candidate_counts.append(int(supervised.sum()))

        cls = torch.stack(class_terms).sum() if class_terms else zero
        time = torch.stack(time_terms).sum() if time_terms else zero
        unmatched = torch.stack(unmatched_terms).sum() if unmatched_terms else zero
        losses = {
            "class": cls,
            "time": time,
            "unmatched": unmatched,
            "total": cls + time + unmatched,
        }
        stats = {
            "num_targets": sum(len(a) for a in assignments),
            "num_supervised_candidates": sum(candidate_counts),
            "mean_residual": float(torch.cat(residuals).mean()) if residuals else float("nan"),
            "assignments": assignments,
        }
        return losses, stats
