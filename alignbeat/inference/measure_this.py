"""Frozen-checkpoint inference for the selected constant-meter Measure This model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soxr
import torch

from alignbeat.inference.decode import decode_four_class_greedy
from alignbeat.inference.meter import infer_constant_meter
from alignbeat.inference.stitching import predict_and_stitch_fragments
from alignbeat.model.meter import MetricalReadout, canonical_numerator
from alignbeat.model.subdivision_count import sample_beat_sync_features
from alignbeat.model.tracker import MeasureThisTracker
from beat_this.preprocessing import LogMelSpect, load_audio


@dataclass
class Prediction:
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    subdivision_event_times: np.ndarray
    g_probabilities: np.ndarray
    s_probabilities: np.ndarray
    subdivision_count_probabilities: np.ndarray

    @property
    def G(self):
        return int(self.g_probabilities.argmax()) + 2

    @property
    def S(self):
        return int(self.s_probabilities.argmax()) + 2

    @property
    def numerator(self):
        return canonical_numerator(self.G, self.S)

    @property
    def gs_probabilities(self):
        return np.concatenate([
            self.s_probabilities[0] * self.g_probabilities,
            self.s_probabilities[1] * self.g_probabilities,
        ])

    @property
    def subdivision_counts(self):
        return self.subdivision_count_probabilities.argmax(axis=-1) + 2


class MeasureThisPredictor:
    """Load one fold's A5 and A0 acoustic models and C0-I/C0-IE metrical readouts.

    Checkpoint files stay outside Git. ``predict_mel`` accepts a 50 Hz, 128-bin
    log-mel tensor with the preprocessing used by Beat This. Both the A5
    acoustic checkpoint and the A0 grouping checkpoint are required to reproduce
    the selected Experiment 16 configuration.
    """

    def __init__(
        self,
        acoustic_checkpoint,
        internal_checkpoint,
        external_checkpoint,
        grouping_checkpoint,
        device="cpu",
    ):
        self.device = torch.device(device)
        self.model = self._load_acoustic(acoustic_checkpoint)
        self.grouping_model = self._load_acoustic(grouping_checkpoint)
        self.internal_readout = self._load_readout(internal_checkpoint)
        self.external_readout = self._load_readout(external_checkpoint)

    def _load_acoustic(self, path):
        model = MeasureThisTracker().to(self.device)
        acoustic = torch.load(path, map_location="cpu", weights_only=True)
        state = acoustic["model_state_dict"]
        if any(key.startswith("model.") for key in state):
            state = {
                key.removeprefix("model."): value
                for key, value in state.items()
                if key.startswith("model.")
            }
        model.load_state_dict(state, strict=True)
        return model.eval()

    def _load_readout(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        readout = MetricalReadout().to(self.device)
        readout.load_state_dict(checkpoint["head_state_dict"], strict=True)
        return readout.eval()

    @classmethod
    def from_fold(cls, fold, checkpoint_root, device="cpu"):
        """Load the documented A5/C0 bundle for fold 0 or fold 5."""
        if int(fold) not in (0, 5):
            raise ValueError("the selected checkpoints are available for folds 0 and 5")
        root = Path(checkpoint_root)
        return cls(
            root / "external_supervision_training" / "checkpoints" /
            f"fold{fold}_A5_step0500.pt",
            root / "beat_synchronous_meter" / "checkpoints" /
            f"fold{fold}_C0-I_step1000.pt",
            root / "beat_synchronous_meter" / "checkpoints" /
            f"fold{fold}_C0-IE_step1000.pt",
            device=device,
            grouping_checkpoint=(root / "checkpoints" /
                                 f"fold{fold}_A0_step0500.pt"),
        )

    @torch.inference_mode()
    def predict_mel(self, mel, *, fps=50, fragment_size=1500,
                    stitch_border=150, event_threshold=0.5,
                    subdivision_threshold=0.5, mixed_precision=True):
        mel = torch.as_tensor(mel, dtype=torch.float32, device=self.device)
        if mel.ndim != 2 or mel.shape[-1] != 128:
            raise ValueError("mel must have shape [frames,128]")
        if not 0 < event_threshold < 1:
            raise ValueError("event_threshold must be between zero and one")
        if mel.shape[0] == 0:
            raise ValueError("the spectrogram is empty")

        logits, frames, _fragment, features = predict_and_stitch_fragments(
            mel, self.model, fragment_size, border_size=stitch_border,
            return_encoder_features=True, mixed_precision=mixed_precision)
        grouping_logits, grouping_frames, _ = (
            predict_and_stitch_fragments(
                mel,
                self.grouping_model,
                fragment_size,
                border_size=stitch_border,
                return_encoder_features=False,
                mixed_precision=mixed_precision,
            )
        )
        # Match historical greedy decoding's half-open recording interval.
        valid = (frames >= 0) & (frames < mel.shape[0])
        logits, frames = logits[valid], frames[valid]
        grouping_valid = ((grouping_frames >= 0)
                          & (grouping_frames < mel.shape[0]))
        grouping_logits = grouping_logits[grouping_valid]
        grouping_frames = grouping_frames[grouping_valid]
        _, event_frames, downbeats, subdivision_frames = (
            decode_four_class_greedy(
                logits,
                frames,
                mel.shape[0],
                tau=event_threshold,
                subdivision_tau=subdivision_threshold,
            )
        )
        # The beat list is the complete beat sequence; downbeats are a subset of it.
        beats = event_frames

        p_g, s_external = infer_constant_meter(
            features, grouping_logits, grouping_frames, self.internal_readout,
            self.external_readout, valid_frames=mel.shape[0],
            threshold=event_threshold,
        )

        if len(beats) >= 2:
            beat_sync = sample_beat_sync_features(
                features, beats[:-1], beats[1:])
            count_logits = self.model.subdivision_count_head(beat_sync)
            subdivision_counts = count_logits.softmax(dim=-1)
        else:
            subdivision_counts = mel.new_zeros((0, 2))

        # Match the historical evaluator: move float32 frame positions to NumPy
        # before dividing, since GPU float32 division can round one ULP differently.
        seconds = lambda values: values.detach().cpu().numpy().astype(np.float32) / float(fps)
        return Prediction(
            beat_times=seconds(beats),
            downbeat_times=seconds(downbeats),
            subdivision_event_times=seconds(subdivision_frames),
            g_probabilities=p_g.detach().cpu().numpy(),
            s_probabilities=s_external.detach().cpu().numpy(),
            subdivision_count_probabilities=subdivision_counts.detach().cpu().numpy(),
        )

    @torch.inference_mode()
    def predict_audio(self, audio_path, *, event_threshold=0.5):
        """Run the inherited 22.05 kHz/50 Hz log-mel preprocessing on an audio file."""
        waveform, sample_rate = load_audio(str(audio_path), dtype="float32")
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=-1)
        if sample_rate != 22050:
            waveform = soxr.resample(waveform, sample_rate, 22050)
        waveform = torch.as_tensor(waveform, dtype=torch.float32, device=self.device)
        mel = LogMelSpect(device=self.device)(waveform)
        return self.predict_mel(mel, event_threshold=event_threshold)
