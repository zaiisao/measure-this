import numpy as np
import torch

from alignbeat.inference.measure_this import Prediction
from alignbeat.inference.meter import acf_grouping_probabilities, pulse_sequence
from alignbeat.inference.decode import decode_four_class_greedy
from alignbeat.model.meter import (
    GS_CLASSES,
    CANONICAL_NUMERATORS,
    canonical_numerator,
    canonical_numerator_probabilities,
    fuse_g_probabilities,
    joint_gs_probabilities,
    marginalize_gs,
)
from alignbeat.training.meter import partial_metrical_nll


def test_gs_marginals_fusion_and_canonical_numerator():
    p6 = torch.tensor([0.05, 0.10, 0.15, 0.20, 0.25, 0.25])
    g, s = marginalize_gs(p6)
    assert torch.allclose(g, torch.tensor([0.25, 0.35, 0.40]))
    assert torch.allclose(s, torch.tensor([0.30, 0.70]))
    fused = fuse_g_probabilities(g, torch.tensor([0.60, 0.20, 0.20]))
    assert torch.allclose(fused, torch.tensor([0.50, 7 / 30, 8 / 30]), atol=1e-6)
    q6 = joint_gs_probabilities(fused, s)
    numbers, classes = canonical_numerator_probabilities(q6)
    assert classes == (2, 3, 4, 6, 9, 12)
    assert torch.equal(numbers, q6)
    assert torch.allclose(numbers.sum(), torch.tensor(1.0))


def test_canonical_numerator_mapping():
    for gs, expected in zip(
        GS_CLASSES, CANONICAL_NUMERATORS
    ):
        assert canonical_numerator(*gs) == expected


def test_numerator_preserves_distinct_meter_classes():
    p6 = torch.eye(6)
    probabilities, classes = canonical_numerator_probabilities(p6)
    assert classes == (2, 3, 4, 6, 9, 12)
    assert torch.equal(probabilities, p6)
    decoded = [
        classes[int(row.argmax())]
        for row in probabilities
    ]
    assert decoded == [2, 3, 4, 6, 9, 12]


def test_canonical_numerator_rejects_unsupported_meter():
    import pytest
    with pytest.raises(ValueError):
        canonical_numerator(5, 2)
    with pytest.raises(ValueError):
        canonical_numerator(4, 4)


def test_acf_is_uniform_when_sequence_has_no_information():
    assert np.allclose(acf_grouping_probabilities(np.ones(12)), np.full(3, 1 / 3))
    assert np.allclose(acf_grouping_probabilities(np.arange(5)), np.full(3, 1 / 3))


def test_pulse_sequence_uses_conditional_db_probability_for_every_candidate():
    probs = torch.tensor([
        [0.45, 0.05, 0.10, 0.40],
        [0.10, 0.45, 0.10, 0.35],
        [0.20, 0.30, 0.10, 0.40],
    ]).log()
    frames, d = pulse_sequence(probs, torch.tensor([10.2, 11.1, 30.0]), 50)
    assert np.allclose(frames, [10.2, 11.1, 30.0])
    assert np.allclose(d, [0.9, 0.1 / 0.55, 0.4])


def test_four_class_greedy_decode_uses_half_open_end_and_double_precision():
    probs = torch.tensor([
        [0.25, 0.25, 0.50, 0.00],
        [0.10, 0.40, 0.10, 0.40],
    ], dtype=torch.float64)
    classes, beats, downbeats, subdivisions = decode_four_class_greedy(
        probs.log(), torch.tensor([10.0, 50.0]), valid_frames=50)
    assert classes.tolist() == [0]
    assert beats.tolist() == [10.0]
    assert downbeats.tolist() == [10.0]
    assert subdivisions.tolist() == [10.0]


def test_partial_meter_loss_is_zero_for_unknown_frames_and_masks_padding():
    logits = torch.randn(1, 3, 6, requires_grad=True)
    masks = torch.ones_like(logits, dtype=torch.bool)
    masks[0, 1] = torch.tensor([True, False, False, False, False, False])
    padding = torch.tensor([[True, True, False]])
    loss = partial_metrical_nll(logits, masks, padding)
    expected = -torch.log_softmax(logits[0, 1], dim=-1)[0]
    assert torch.allclose(loss, expected)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[0, 2]) == 0


def test_partial_meter_loss_supports_mean_reduction_and_g_weights():
    logits = torch.randn(1, 3, 6, requires_grad=True)
    masks = torch.ones_like(logits, dtype=torch.bool)
    # Frame 0: G3 (S unknown) -> weight w3=2.5; Frame 1: S2 (G unknown) -> weight 1.0
    masks[0, 0] = torch.tensor([False, True, False, False, True, False])
    masks[0, 1] = torch.tensor([True, True, True, False, False, False])
    padding = torch.tensor([[True, True, False]])
    loss_sum = partial_metrical_nll(logits, masks, padding, g_weights=(1.0, 2.5, 0.5), reduction="sum")
    loss_mean = partial_metrical_nll(logits, masks, padding, reduction="mean")
    lp = torch.log_softmax(logits, dim=-1)
    expected_sum = -2.5 * torch.logsumexp(lp[0, 0, [1, 4]], dim=-1) - torch.logsumexp(lp[0, 1, :3], dim=-1)
    expected_mean = (-torch.logsumexp(lp[0, 0, [1, 4]], dim=-1) - torch.logsumexp(lp[0, 1, :3], dim=-1)) / 2.0
    assert torch.allclose(loss_sum, expected_sum)
    assert torch.allclose(loss_mean, expected_mean)


def test_prediction_dataclass_properties():
    pred = Prediction(
        beat_times=np.array([0.5, 1.0]),
        downbeat_times=np.array([0.5]),
        subdivision_event_times=np.array([0.75]),
        g_probabilities=np.array([0.7, 0.2, 0.1]),
        s_probabilities=np.array([0.1, 0.9]),
        subdivision_count_probabilities=np.array([[0.2, 0.8]]),
    )
    assert pred.G == 2
    assert pred.S == 3
    assert pred.numerator == 6
    assert pred.subdivision_counts.tolist() == [3]
    assert np.allclose(pred.gs_probabilities, [0.07, 0.02, 0.01, 0.63, 0.18, 0.09])
