"""Four-class, partial-label hard-EM objective for the isolated SD experiment.

Class order is DB, B, SD, BG. This module does not alter the published three-class
criterion. Candidate-specific unmatched-class masks encode SD completeness: complete
verified score regions use BG alone, while regions without verified SD use SD+BG.
Candidate region -1 is reserved for actual beat-label/crop padding that is ineligible
for matching and unmatched loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DB, BEAT, SD, BG = range(4)
FOUR_CLASS_NAMES = ("DB", "B", "SD", "BG")


@dataclass(frozen=True)
class MatchResult:
    sigma: np.ndarray
    cost: float


def ordered_subset_dp(cost: np.ndarray) -> MatchResult:
    """Minimum-cost strictly increasing injection, O(MN), allowing +inf masks."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError(f"cost must be two-dimensional, got {cost.shape}")
    m, n = cost.shape
    if m == 0:
        return MatchResult(np.empty(0, dtype=np.int64), 0.0)
    if m > n:
        raise ValueError(f"infeasible ordered assignment: {m} targets > {n} candidates")
    if np.isnan(cost).any() or np.isneginf(cost).any():
        raise ValueError("cost matrix may contain finite values or +inf masks only")

    previous = np.zeros(n + 1, dtype=np.float64)
    choice = np.zeros((m + 1, n + 1), dtype=np.int32)
    one_based = np.arange(1, n + 1, dtype=np.int32)
    for i in range(1, m + 1):
        values = previous[:n] + cost[i - 1]
        prefix = np.minimum.accumulate(values)
        is_minimum = values <= prefix
        argmin = np.maximum.accumulate(np.where(is_minimum, one_based, 0))
        current = np.empty(n + 1, dtype=np.float64)
        current[0] = np.inf
        current[1:] = prefix
        choice[i, 1:] = argmin
        previous = current

    best = float(previous[n])
    if not np.isfinite(best):
        raise ValueError("no finite order-preserving assignment satisfies eligibility masks")
    sigma = np.empty(m, dtype=np.int64)
    j = n
    for i in range(m, 0, -1):
        selected = int(choice[i, j])
        if selected < 1:
            raise RuntimeError("ordered assignment backtracking failed")
        sigma[i - 1] = selected - 1
        j = selected - 1
    if np.any(np.diff(sigma) <= 0):
        raise RuntimeError("ordered assignment is not a strict injection")
    return MatchResult(sigma, best)


def _log_mass(log_probs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Log probability mass for one or more boolean class subsets."""
    if log_probs.shape[-1] != 4 or masks.shape[-1] != 4:
        raise ValueError("four-class log probabilities and masks are required")
    return torch.logsumexp(log_probs.masked_fill(~masks, -torch.inf), dim=-1)


def _safe_logsumexp(values: torch.Tensor, dim: int) -> torch.Tensor:
    """logsumexp with zero gradient for an all-unreachable (-inf) state slice."""
    maximum = values.max(dim=dim).values
    reachable = torch.isfinite(maximum)
    safe_maximum = torch.where(reachable, maximum, torch.zeros_like(maximum))
    shifted = values - safe_maximum.unsqueeze(dim)
    mass = torch.exp(shifted).sum(dim=dim)
    finite_value = safe_maximum + torch.log(mass.clamp_min(torch.finfo(values.dtype).tiny))
    return torch.where(reachable, finite_value,
                       torch.full_like(finite_value, -torch.inf))


def build_match_cost(log_probs: torch.Tensor,
                     t_hat: torch.Tensor,
                     target_times: torch.Tensor,
                     target_class_masks: torch.Tensor,
                     target_regions: torch.Tensor,
                     candidate_unmatched_masks: torch.Tensor,
                     candidate_regions: torch.Tensor,
                     lambda_l1: float,
                     gamma: float = 1.0) -> torch.Tensor:
    """Construct the assignment-consistent pair cost in the revised Algorithm 1.

    ``candidate_regions == -1`` means beat-label completeness is unavailable; those
    candidates have no unmatched loss and are ineligible for every target.  Otherwise
    a target can use only candidates from its same complete annotation region.  The
    allowed unmatched class set is candidate-specific (BG for complete SD labels,
    SD+BG when SD labels are unavailable).
    """
    n = log_probs.shape[0]
    m = target_times.numel()
    if log_probs.shape != (n, 4) or t_hat.shape != (n,):
        raise ValueError("expected log_probs [N,4] and t_hat [N]")
    if target_class_masks.shape != (m, 4):
        raise ValueError("target_class_masks must have shape [M,4]")
    if target_regions.shape != (m,) or candidate_regions.shape != (n,):
        raise ValueError("region arrays have incorrect shapes")
    if candidate_unmatched_masks.shape != (n, 4):
        raise ValueError("candidate_unmatched_masks must have shape [N,4]")
    if m and (not target_class_masks.any(dim=-1).all()):
        raise ValueError("every target must permit at least one class")
    if n and ((candidate_regions >= 0) != candidate_unmatched_masks.any(dim=-1)).any():
        raise ValueError("supervised candidate regions and unmatched masks disagree")

    target_log_mass = torch.logsumexp(
        log_probs.unsqueeze(0).masked_fill(
            ~target_class_masks[:, None, :], -torch.inf), dim=-1)
    unmatched_log_mass = _log_mass(log_probs, candidate_unmatched_masks)
    # An empty unmatched mask has log mass -inf. It only occurs for excluded
    # candidates, whose pair costs are masked below.
    cost = (-target_log_mass
            + float(gamma) * unmatched_log_mass.unsqueeze(0)
            + float(lambda_l1) * (target_times[:, None] - t_hat[None, :]).abs())
    eligible = ((target_regions[:, None] == candidate_regions[None, :])
                & (candidate_regions[None, :] >= 0))
    return cost.masked_fill(~eligible, torch.inf)


class FourClassSubsetCriterion(nn.Module):
    """One ordered hard assignment over beat and verified SD-grid targets."""

    def __init__(self, window_seconds: float = 30.0,
                 f_measure_tolerance: float = 0.07, gamma: float = 1.0,
                 meter_prior=None, meter_candidates=None, meter_transition=None,
                 metrical_downbeats: bool = False,
                 incompatible_meter_fallback: str = "independent"):
        super().__init__()
        if window_seconds <= 0 or f_measure_tolerance <= 0:
            raise ValueError("window_seconds and F-measure tolerance must be positive")
        self.window_seconds = float(window_seconds)
        self.laplace_b = float(f_measure_tolerance) / (2.0 * self.window_seconds)
        self.lambda_l1 = 1.0 / self.laplace_b
        self.gamma = float(gamma)
        # Shared with AlignBeat's existing Algorithm 5 read-out. This is only a
        # development/training-fold prior used by decoding, not a training loss.
        self.meter_prior = meter_prior or {}
        self.metrical_downbeats = bool(metrical_downbeats)
        self.incompatible_meter_fallback = str(incompatible_meter_fallback)
        if self.incompatible_meter_fallback != "independent":
            raise ValueError("the only supported incompatible-meter fallback is 'independent'")
        self.meter_candidates = tuple(sorted(int(x) for x in
            (meter_candidates if meter_candidates is not None else self.meter_prior)))
        if self.metrical_downbeats:
            if not self.meter_candidates or any(g <= 1 for g in self.meter_candidates):
                raise ValueError("metrical downbeat loss requires supported G candidates > 1")
            prior = np.asarray([float(self.meter_prior.get(g,
                                      self.meter_prior.get(str(g), 0.0)))
                                for g in self.meter_candidates], dtype=np.float64)
            if not np.isfinite(prior).all() or np.any(prior <= 0):
                raise ValueError("meter prior must give every supported G positive mass")
            prior /= prior.sum()
            if meter_transition is None:
                raise ValueError("metrical downbeat loss requires a train-derived G transition table")
            trans = np.asarray([[float(meter_transition.get(g, meter_transition.get(str(g), {})).get(
                                      g2, meter_transition.get(g, meter_transition.get(str(g), {})).get(str(g2), 0.0)))
                                 for g2 in self.meter_candidates]
                                for g in self.meter_candidates], dtype=np.float64)
            if (not np.isfinite(trans).all() or np.any(trans <= 0)
                    or not np.allclose(trans.sum(axis=1), 1.0, atol=1e-6)):
                raise ValueError("meter transition rows must be positive and normalized")
            states = [(g, phase) for g in self.meter_candidates for phase in range(g)]
            state_index = {state: i for i, state in enumerate(states)}
            init = np.empty(len(states), dtype=np.float64)
            log_trans = np.full((len(states), len(states)), -np.inf, dtype=np.float64)
            for i, (g, phase) in enumerate(states):
                init[i] = np.log(prior[self.meter_candidates.index(g)]) - np.log(g)
                if phase < g - 1:
                    log_trans[i, state_index[(g, phase + 1)]] = 0.0
                else:
                    for j, g_next in enumerate(self.meter_candidates):
                        log_trans[i, state_index[(g_next, 0)]] = np.log(trans[
                            self.meter_candidates.index(g), j])
            self._meter_states = tuple(states)
            self.register_buffer("_metrical_log_initial", torch.as_tensor(init, dtype=torch.float64),
                                 persistent=False)
            self.register_buffer("_metrical_log_transition", torch.as_tensor(log_trans, dtype=torch.float64),
                                 persistent=False)
        else:
            self._meter_states = ()

    def forward(self, class_logits: torch.Tensor, t_hat: torch.Tensor,
                targets: list[dict]):
        if class_logits.ndim != 3 or class_logits.shape[-1] != 4:
            raise ValueError("class_logits must have shape [batch,candidates,4]")
        if t_hat.shape != class_logits.shape[:2] or len(targets) != len(class_logits):
            raise ValueError("timestamp/target batch shapes do not match logits")
        log_probs = F.log_softmax(class_logits.float(), dim=-1)
        zero = class_logits.float().sum() * 0.0
        class_terms, meter_terms, time_terms, unmatched_terms = [], [], [], []
        metrical_records = []
        residuals, assignments, candidate_counts = [], [], []
        metrical_known, metrical_incompatible = 0, 0

        for b, target in enumerate(targets):
            times = target["times"].to(device=class_logits.device, dtype=torch.float32)
            masks = target["class_masks"].to(device=class_logits.device, dtype=torch.bool)
            regions = target["target_regions"].to(device=class_logits.device, dtype=torch.long)
            unmatched_masks = target["candidate_unmatched_masks"].to(
                device=class_logits.device, dtype=torch.bool)
            candidate_regions = target["candidate_regions"].to(
                device=class_logits.device, dtype=torch.long)
            n, m = class_logits.shape[1], times.numel()
            if masks.shape != (m, 4) or regions.shape != (m,):
                raise ValueError(f"bad target masks/regions in batch item {b}")
            if unmatched_masks.shape != (n, 4) or candidate_regions.shape != (n,):
                raise ValueError(f"bad candidate masks/regions in batch item {b}")

            lp = log_probs[b]
            if m:
                with torch.no_grad():
                    costs = build_match_cost(
                        lp.detach(), t_hat[b].detach().float(), times, masks,
                        regions, unmatched_masks, candidate_regions,
                        self.lambda_l1, self.gamma)
                    result = ordered_subset_dp(costs.cpu().numpy())
                    sigma = torch.as_tensor(result.sigma, device=lp.device,
                                             dtype=torch.long)
                matched_lp = lp[sigma]
                matched_mass = torch.logsumexp(
                    matched_lp.masked_fill(~masks, -torch.inf), dim=-1)
                if self.metrical_downbeats:
                    beat_rows = masks[:, DB] | masks[:, BEAT]
                    sd_rows = masks[:, SD]
                    if (masks[beat_rows, SD:].any()
                            or masks[sd_rows, :SD].any()
                            or masks[sd_rows, BG].any()):
                        raise ValueError("metrical objective received a non-DB/B beat mask or non-SD target")
                    beat_lp = matched_lp[beat_rows]
                    beat_masks = masks[beat_rows][:, [DB, BEAT]]
                    # Preserve event existence exactly: -log p(DB or B). The
                    # normalized metrical factor replaces only the conditional DB/B term.
                    event_term = -torch.logsumexp(beat_lp[:, [DB, BEAT]], dim=-1).sum()
                    sd_term = -matched_mass[sd_rows].sum()
                    beat_ell = beat_lp[:, 0] - beat_lp[:, 1]
                    known = beat_masks[:, 0] ^ beat_masks[:, 1]
                    db_target = beat_masks[:, 0]
                    independent = F.binary_cross_entropy_with_logits(
                        beat_ell, db_target.to(beat_ell.dtype), reduction="none")
                    independent = independent.masked_fill(~known, 0.0).sum()
                    metrical_records.append({
                        "batch_index": b, "ell": beat_ell,
                        "allowed": beat_masks, "event_term": event_term,
                        "sd_term": sd_term, "historical_class_term": -matched_mass.sum(),
                        "independent": independent,
                    })
                else:
                    class_terms.append(-matched_mass.sum())
                residual = (times - t_hat[b, sigma].float()).abs()
                time_terms.append(residual.sum() / self.laplace_b)
                residuals.append(residual.detach())
                matched = torch.zeros(n, dtype=torch.bool, device=lp.device)
                matched[sigma] = True
                assignments.append(result.sigma)
            else:
                sigma = torch.empty(0, dtype=torch.long, device=lp.device)
                matched = torch.zeros(n, dtype=torch.bool, device=lp.device)
                assignments.append(np.empty(0, dtype=np.int64))

            supervised = candidate_regions >= 0
            unmatched = supervised & ~matched
            if unmatched.any():
                candidate_mass = _log_mass(lp, unmatched_masks)
                unmatched_terms.append(-self.gamma * candidate_mass[unmatched].sum())
            candidate_counts.append(int(supervised.sum()))

        meter_diagnostics = {
            "meter_independent_reference": zero,
            "meter_grad_ell_abs": zero,
            "meter_independent_grad_ell_abs": zero,
            "meter_state_entropy": zero,
            "meter_wrong_known_phase_rate": zero,
            "meter_responsibility_sequences": 0,
        }
        if metrical_records:
            batch_meter, compatible, meter_diagnostics = self._metrical_batch_conditional_nll(
                [r["ell"] for r in metrical_records],
                [r["allowed"] for r in metrical_records],
                [r["independent"] for r in metrical_records])
            for record, meter_term, is_compatible in zip(
                    metrical_records, batch_meter, compatible):
                if is_compatible:
                    # Restore the original local DB/B conditional supervision while
                    # retaining the existing hard metrical marginal likelihood.
                    # For known labels, event_term + independent + sd_term is the
                    # original four-class target mass; for unknown DB/B labels the
                    # local conditional term is exactly zero.
                    class_terms.append(record["event_term"] + record["sd_term"]
                                       + record["independent"])
                    meter_terms.append(meter_term)
                    known = record["allowed"][:, 0] ^ record["allowed"][:, 1]
                    metrical_known += int(known.sum().detach().cpu() > 0)
                else:
                    # Annotation irregularities cannot make a crop infinitely costly
                    # or disappear from training: retain the historical class term.
                    class_terms.append(record["historical_class_term"])
                    meter_terms.append(zero)
                    metrical_incompatible += 1

        cls = torch.stack(class_terms).sum() if class_terms else zero
        meter = torch.stack(meter_terms).sum() if meter_terms else zero
        time = torch.stack(time_terms).sum() if time_terms else zero
        unmatched = torch.stack(unmatched_terms).sum() if unmatched_terms else zero
        losses = {"class": cls, "meter": meter, "time": time, "unmatched": unmatched,
                  "total": cls + meter + time + unmatched}
        stats = {
            "num_targets": sum(len(a) for a in assignments),
            "num_supervised_candidates": sum(candidate_counts),
            "mean_residual": (float(torch.cat(residuals).mean())
                              if residuals else float("nan")),
            "assignments": assignments,
            "metrical_known_fragments": metrical_known,
            "metrical_incompatible_fragments": metrical_incompatible,
            **meter_diagnostics,
        }
        if metrical_records:
            stats["sd_supervision_reference"] = torch.stack(
                [record["sd_term"] for record in metrical_records]).sum()
        return losses, stats

    def _metrical_conditional_nll(self, matched_db_beat_logp, allowed_db_beat):
        """Compute log Z_all - log Z_compatible for fixed hard-aligned beat events.

        The common sum_i log(1-q_i) is factored out. Therefore each state emits
        d_i * ell_i, where ell_i=logit(q_i)=log p(DB)-log p(B). This is exactly
        equivalent to q_i**d_i (1-q_i)**(1-d_i) in the normalized ratio.
        """
        if matched_db_beat_logp.shape[0] == 0:
            return matched_db_beat_logp.sum() * 0.0, True
        ell = matched_db_beat_logp[:, 0] - matched_db_beat_logp[:, 1]
        loss, compatible, _ = self._metrical_batch_conditional_nll(
            [ell], [allowed_db_beat])
        return loss[0], compatible[0]

    def _metrical_batch_conditional_nll(self, ell_list, allowed_list,
                                        independent_list=None):
        """Batched exact forward-backward and Fisher-identity M-step gradient.

        Sequences have different lengths; they are padded and the recursion freezes
        at each sequence's last valid beat. Two batched scans compute the all-path
        and annotation-compatible partitions. No candidate/event tensor moves to
        CPU in this step.
        """
        if len(ell_list) != len(allowed_list) or not ell_list:
            raise ValueError("nonempty, equally sized metrical batch required")
        device, dtype = ell_list[0].device, ell_list[0].dtype
        if any(x.device != device or x.dtype != dtype for x in ell_list):
            raise ValueError("all metrical sequences must share device and dtype")
        batch_size = len(ell_list)
        length_values = [int(x.numel()) for x in ell_list]
        if any(length <= 0 for length in length_values):
            raise ValueError("metrical sequences must contain at least one beat")
        lengths = torch.as_tensor(length_values,
                                  device=device, dtype=torch.long)
        max_length = max(length_values)
        states = len(self._meter_states)
        ell = torch.zeros((batch_size, max_length), dtype=dtype, device=device)
        allowed = torch.ones((batch_size, max_length, 2), dtype=torch.bool, device=device)
        for b, (values, masks) in enumerate(zip(ell_list, allowed_list)):
            n = int(values.numel())
            if masks.shape != (n, 2):
                raise ValueError("each DB/B allowed-mask sequence must have shape [T,2]")
            ell[b, :n] = values.detach()
            allowed[b, :n] = masks

        state_is_db = torch.as_tensor([phase == 0 for _, phase in self._meter_states],
                                      device=device, dtype=torch.bool)
        log_init = self._metrical_log_initial.to(device=device, dtype=dtype)
        log_trans = self._metrical_log_transition.to(device=device, dtype=dtype)
        valid = torch.arange(max_length, device=device)[None, :] < lengths[:, None]
        all_emit = torch.where(state_is_db[None, None, :], ell[:, :, None],
                               torch.zeros((batch_size, max_length, states),
                                           dtype=dtype, device=device))
        compatible_state = ((state_is_db[None, None, :] & allowed[:, :, 0:1])
                            | (~state_is_db[None, None, :] & allowed[:, :, 1:2]))
        comp_emit = all_emit.masked_fill(~compatible_state, -torch.inf)
        comp_emit = torch.where(valid[:, :, None], comp_emit,
                                torch.zeros_like(comp_emit))

        def forward(emissions):
            alpha_steps = [log_init[None, :] + emissions[:, 0, :]]
            alpha = alpha_steps[0]
            for t in range(1, max_length):
                candidate = torch.logsumexp(alpha[:, :, None] + log_trans[None, :, :], dim=1)
                candidate = candidate + emissions[:, t, :]
                alpha = torch.where(valid[:, t:t + 1], candidate, alpha)
                alpha_steps.append(alpha)
            log_z = torch.logsumexp(alpha, dim=-1)
            return log_z, alpha_steps

        def backward(emissions, alpha_steps, log_z):
            beta_steps = [None] * max_length
            beta = torch.zeros((batch_size, states), dtype=dtype, device=device)
            beta_steps[-1] = beta
            for t in range(max_length - 2, -1, -1):
                candidate = torch.logsumexp(
                    log_trans[None, :, :] + emissions[:, t + 1, None, :]
                    + beta[:, None, :], dim=-1)
                has_next = (lengths > (t + 1))[:, None]
                beta = torch.where(has_next, candidate,
                                   torch.zeros_like(candidate))
                beta_steps[t] = beta
            finite = torch.isfinite(log_z)
            safe_log_z = torch.where(finite, log_z, torch.zeros_like(log_z))
            marginals = torch.stack([
                torch.exp(alpha_steps[t] + beta_steps[t] - safe_log_z[:, None])
                for t in range(max_length)
            ], dim=1)
            marginals = torch.where(valid[:, :, None] & finite[:, None, None],
                                    marginals, torch.zeros_like(marginals))
            if max_length > 1:
                edge_marginals = []
                for t in range(max_length - 1):
                    edge = torch.exp(
                        alpha_steps[t][:, :, None] + log_trans[None, :, :]
                        + emissions[:, t + 1, None, :] + beta_steps[t + 1][:, None, :]
                        - safe_log_z[:, None, None])
                    active_edge = (lengths > (t + 1))[:, None, None] & finite[:, None, None]
                    edge_marginals.append(torch.where(active_edge, edge,
                                                      torch.zeros_like(edge)))
                edge_marginals = torch.stack(edge_marginals, dim=1)
            else:
                edge_marginals = torch.zeros((batch_size, 0, states, states),
                                             dtype=dtype, device=device)
            return marginals.detach(), edge_marginals.detach()

        log_z_all, alpha_all = forward(all_emit)
        log_z_comp, alpha_comp = forward(comp_emit)
        marginal_all, edges_all = backward(all_emit, alpha_all, log_z_all)
        marginal_comp, edges_comp = backward(comp_emit, alpha_comp, log_z_comp)
        compatible = torch.isfinite(log_z_comp)
        p_db_all = marginal_all[:, :, state_is_db].sum(dim=-1)
        p_db_comp = marginal_comp[:, :, state_is_db].sum(dim=-1)
        grad_ell = p_db_all - p_db_comp
        grad_ell = torch.where(compatible[:, None], grad_ell, torch.zeros_like(grad_ell))
        raw_value = log_z_all - log_z_comp
        raw_value = torch.where(compatible, raw_value, torch.zeros_like(raw_value))
        losses = []
        for b, values in enumerate(ell_list):
            n = int(values.numel())
            value = raw_value[b].detach()
            surrogate = ((values - values.detach()) * grad_ell[b, :n]).sum()
            losses.append(value + surrogate)

        known = torch.zeros((batch_size, max_length), dtype=torch.bool, device=device)
        db_targets = torch.zeros((batch_size, max_length), dtype=torch.bool, device=device)
        for b, masks in enumerate(allowed_list):
            n = int(masks.shape[0])
            known[b, :n] = masks[:, 0] ^ masks[:, 1]
            db_targets[b, :n] = masks[:, 0]
        ell_for_stats = torch.zeros((batch_size, max_length), dtype=dtype, device=device)
        for b, values in enumerate(ell_list):
            ell_for_stats[b, :values.numel()] = values.detach()
        q = torch.sigmoid(ell_for_stats)
        independent_grad = torch.where(known, q - db_targets.to(dtype),
                                       torch.zeros_like(q))
        independent_grad_abs = independent_grad.abs().sum() / known.sum().clamp_min(1)
        meter_grad_abs = grad_ell.abs().sum() / valid.sum().clamp_min(1)
        combined_conditional_grad = grad_ell + independent_grad
        labeled_compatible = known & compatible[:, None]
        labeled_total = labeled_compatible.sum()
        labeled_count = labeled_total.clamp_min(1)
        local_meter_product = independent_grad * grad_ell
        sign_agreement = ((local_meter_product >= -1e-12) & labeled_compatible).sum()
        # Entropy of the marginal G posterior, averaged only over valid beat slots.
        g_marginals = torch.stack([
            marginal_all[:, :, torch.as_tensor(
                [g0 == g for g0, _ in self._meter_states], device=device)].sum(-1)
            for g in self.meter_candidates
        ], dim=-1)
        entropy = -(g_marginals * torch.log(g_marginals.clamp_min(1e-12))).sum(-1)
        state_entropy = (entropy * valid).sum() / valid.sum().clamp_min(1)
        predicted_db = p_db_all >= 0.5
        phase_wrong = ((predicted_db != db_targets) & known).sum() / known.sum().clamp_min(1)
        # Sufficient statistics for the fixed-prior generalized-EM audit. These
        # expected transition counts are exposed for monitoring; the transition
        # table itself is a train-annotation estimate and is not optimized here.
        transition_delta = edges_all - edges_comp
        transition_delta_norm = transition_delta.abs().sum() / lengths.sub(1).clamp_min(1).sum()
        if independent_list is None:
            independent_value = ell.sum() * 0.0
        else:
            independent_value = torch.stack(list(independent_list)).sum()
        wrong_mask = (predicted_db != db_targets) & known
        correct_mask = (predicted_db == db_targets) & known
        wrong_grad = (grad_ell.abs() * wrong_mask).sum() / wrong_mask.sum().clamp_min(1)
        correct_grad = (grad_ell.abs() * correct_mask).sum() / correct_mask.sum().clamp_min(1)
        diagnostics = {
            "meter_independent_reference": independent_value,
            "meter_grad_ell_abs": meter_grad_abs.detach(),
            "meter_independent_grad_ell_abs": independent_grad_abs.detach(),
            "meter_combined_grad_ell_abs": (
                combined_conditional_grad.abs() * labeled_compatible
            ).sum().div(labeled_count).detach(),
            "meter_local_meter_sign_agreement": torch.where(
                labeled_total > 0, sign_agreement.to(dtype) / labeled_count,
                torch.ones((), dtype=dtype, device=device)).detach(),
            "meter_state_entropy": state_entropy.detach(),
            "meter_wrong_known_phase_rate": phase_wrong.detach(),
            "meter_grad_ell_wrong_phase_abs": wrong_grad.detach(),
            "meter_grad_ell_correct_phase_abs": correct_grad.detach(),
            "meter_transition_responsibility_delta": transition_delta_norm.detach(),
            "meter_responsibility_sequences": int(batch_size),
        }
        return losses, [bool(x) for x in compatible.detach().cpu().tolist()], diagnostics

    @staticmethod
    def _metrical_forward_backward(ell, allowed_db_beat, state_is_db,
                                   log_init, log_trans):
        """Exact state/transition responsibilities for one fixed beat sequence.

        If ``allowed_db_beat`` is None, this is the all-path partition. Otherwise
        each row masks DB versus non-DB states according to the observed label.
        Returned marginals are detached E-step responsibilities.
        """
        n = int(ell.numel())
        emissions = torch.where(state_is_db[None, :], ell[:, None],
                                torch.zeros((n, len(state_is_db)),
                                            dtype=ell.dtype, device=ell.device))
        if allowed_db_beat is not None:
            allowed_state = ((state_is_db[None, :] & allowed_db_beat[:, 0:1])
                             | (~state_is_db[None, :] & allowed_db_beat[:, 1:2]))
            emissions = emissions.masked_fill(~allowed_state, -torch.inf)

        alpha = [log_init + emissions[0]]
        for i in range(1, n):
            alpha.append(_safe_logsumexp(alpha[-1][:, None] + log_trans, dim=0)
                         + emissions[i])
        log_z = _safe_logsumexp(alpha[-1], dim=0)
        if not bool(torch.isfinite(log_z)):
            s = len(state_is_db)
            return (log_z, torch.zeros((n, s), dtype=ell.dtype, device=ell.device),
                    torch.zeros((max(n - 1, 0), s, s), dtype=ell.dtype, device=ell.device))

        beta = [None] * n
        beta[-1] = torch.zeros_like(log_init)
        for i in range(n - 2, -1, -1):
            beta[i] = _safe_logsumexp(log_trans + emissions[i + 1][None, :]
                                      + beta[i + 1][None, :], dim=1)
        state_marginals = torch.stack([
            torch.exp(alpha[i] + beta[i] - log_z) for i in range(n)
        ]).detach()
        if n > 1:
            transition_marginals = torch.stack([
                torch.exp(alpha[i][:, None] + log_trans
                          + emissions[i + 1][None, :] + beta[i + 1][None, :]
                          - log_z)
                for i in range(n - 1)
            ]).detach()
        else:
            transition_marginals = torch.zeros((0, len(state_is_db), len(state_is_db)),
                                               dtype=ell.dtype, device=ell.device)
        return log_z, state_marginals, transition_marginals
