"""The frozen four-class AlignBeat acoustic model used by Measure This."""

from __future__ import annotations

from beat_this.model.beat_tracker import BeatThis

from alignbeat.model.head import SubsetHead, librosa_logmel_onset_strength
from alignbeat.model.subdivision_count import SubdivisionCountHead


class MeasureThisTracker(BeatThis):
    """Beat This encoder with the selected four-class AlignBeat heads.

    The defaults reproduce the A5 checkpoint: one candidate per input frame,
    1,500 candidates, two candidate-attention layers, four event classes, and a
    beat-synchronous binary/ternary subdivision-count head.
    """

    def __init__(self, transformer_dim: int = 512, num_candidates: int = 1500,
                 train_length: int = 1500, attention_layers: int = 2,
                 **kwargs):
        subset_kwargs = {
            "num_candidates": num_candidates,
            "train_length": train_length,
            "attention_layers": attention_layers,
            "num_classes": 4,
            "identity_candidates": True,
            "max_offset": 0.499,
        }
        # Match the historical AlignBeatTracker construction order: initialize the
        # inherited Beat This encoder first, then replace only its prediction head.
        # That also preserves the seeded initial values used by acoustic training.
        super().__init__(transformer_dim=transformer_dim, **kwargs)
        self.task_heads = SubsetHead(transformer_dim, **subset_kwargs)
        self.task_heads.apply(self._init_weights)
        self.task_heads.head._initialize_weights()
        self.task_heads.initialize_event_calibrator()
        self.subdivision_count_head = SubdivisionCountHead(
            encoder_dim=transformer_dim)

    def forward(self, spectrogram):
        task_heads = getattr(self.task_heads, "_orig_mod", self.task_heads)
        onset = (librosa_logmel_onset_strength(spectrogram)
                 if task_heads.onset_adjustment else None)
        features = self.transformer_blocks(self.frontend(spectrogram))
        prediction = self.task_heads(features, onset_strength=onset)
        prediction["encoder_features"] = features
        return prediction
