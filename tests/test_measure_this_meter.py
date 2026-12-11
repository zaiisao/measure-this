import json
import numpy as np
import pytest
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
from alignbeat.training.dp import subset_select_dp
from alignbeat.training.meter import (
    build_batch_metrical_masks,
    c0_meter_loss,
    partial_metrical_nll,
)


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


def test_subset_select_dp_handles_masks_ties_and_infeasibility():
    # Exact tie prefers later candidates: row 0 ties at 0,1; row 1 ties at 2,3 -> [1, 3]
    tied = np.array([
        [1.0, 1.0, 5.0, 5.0],
        [5.0, 5.0, 1.0, 1.0],
    ])
    assert subset_select_dp(tied).tolist() == [1, 3]

    # +inf eligibility mask forces [0, 2]
    masked = np.array([
        [1.0, np.inf, 5.0, 5.0],
        [5.0, 5.0, 1.0, np.inf],
    ])
    assert subset_select_dp(masked).tolist() == [0, 2]

    # Infeasible +inf mask raises visibly
    infeasible = np.array([
        [np.inf, np.inf, np.inf],
        [1.0, 1.0, 1.0],
    ])
    with pytest.raises(ValueError):
        subset_select_dp(infeasible)


def test_c0_meter_loss_preserves_probability_floor_and_gradient():
    probs = torch.tensor([[[1e-15, 0.2, 0.2, 0.2, 0.2, 0.2 - 1e-15]]], requires_grad=True)
    masks = torch.tensor([[[True, False, False, False, False, False]]])
    padding = torch.tensor([[True]])
    loss = c0_meter_loss(probs, masks, padding, g_weights=(2.0, 1.0, 1.0))
    expected = -2.0 * torch.log(torch.tensor(1e-12))
    assert torch.allclose(loss, expected)
    loss.backward()
    # Below the 1e-12 probability floor, clamp_min detaches the gradient.
    assert torch.count_nonzero(probs.grad) == 0


def test_build_batch_metrical_masks_sources_crop_conversion_and_padding():
    # 5 frames at 50 Hz -> [0.00..0.02, 0.02..0.04, 0.04..0.06, 0.06..0.08, 0.08..0.10]
    batch = {
        "spect": torch.zeros((4, 5, 128)),
        "padding_mask": torch.tensor([
            [True, True, True, True, False],   # frame 4 is padded
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ]),
        "four_class_eval_regions": [
            json.dumps([{"start_s": 0.01, "end_s": 0.07, "signature": "3/4"}]),
            "[]",
            "[]",
            "[]",
        ],
        "dataset": ["asap", "ballroom", "harmonix", "gaps"],
        "spect_path": [
            "asap/piece1/track.npy",
            "ballroom/rec1/track_ts100.npy",   # tempo_factor = 2.0
            "harmonix/rec2/track.npy",
            "gaps/rec3/track.npy",
        ],
        "start_frame": torch.tensor([0, 5, 10, 0]),  # crop_start = [0.0, 0.10, 0.20, 0.0]
    }
    ext_s1 = {
        "ballroom/rec1": [{"start_time_s": 0.20, "end_time_s": 0.32, "signature": "4/4"}],
        # local = [0.20/2 - 0.10, 0.32/2 - 0.10] = [0.00, 0.06] -> frames 0, 1, 2
    }
    exp_v3 = {
        "harmonix/rec2": [{"start_time_s": 0.22, "end_time_s": 0.28, "signature": "6/8"}],
        # local = [0.02, 0.08] -> frames 1, 2, 3
    }
    ext_v3 = {
        "gaps/rec3": [
            {"start_time_s": 0.00, "end_time_s": 0.04, "compatible_mask_6": "010010"},  # G3 unknown S
            {"start_time_s": 0.06, "end_time_s": 0.10, "signature": "5/4"},  # unsupported -> unknown (all True)
        ]
    }
    masks = build_batch_metrical_masks(
        batch, fps=50.0,
        external_s1_by_key=ext_s1,
        expanded_metrical_by_key=exp_v3,
        external_metrical_by_key=ext_v3,
    )
    # Item 0 (ASAP 3/4 -> (3,2)=idx 1): cells inside [0.01, 0.07] are frames 1, 2; frame 4 padded
    assert masks[0, 0].all()
    assert masks[0, 1].tolist() == [False, True, False, False, False, False]
    assert masks[0, 2].tolist() == [False, True, False, False, False, False]
    assert masks[0, 3].all() and masks[0, 4].all()

    # Item 1 (external S1 4/4 -> (4,2)=idx 2, tempo 2x, crop_start 0.10s -> frames 0, 1, 2)
    for t in (0, 1, 2):
        assert masks[1, t].tolist() == [False, False, True, False, False, False]
    assert masks[1, 3].all() and masks[1, 4].all()

    # Item 2 (expanded 6/8 -> (2,3)=idx 3, crop_start 0.20s -> frames 1, 2, 3)
    assert masks[2, 0].all()
    for t in (1, 2, 3):
        assert masks[2, t].tolist() == [False, False, False, True, False, False]
    assert masks[2, 4].all()

    # Item 3 (external time-sig-only 010010 on [0.0, 0.04] -> frames 0, 1; unsupported 5/4 -> all True)
    assert masks[3, 0].tolist() == [False, True, False, False, True, False]
    assert masks[3, 1].tolist() == [False, True, False, False, True, False]
    assert masks[3, 2].all() and masks[3, 3].all() and masks[3, 4].all()
