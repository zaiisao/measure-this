# Measure This!

Measure This extends [AlignBeat](https://github.com/zaiisao/AlignBeat) with a
four-class rhythmic event model and a recording-level estimate of rhythmic
grouping. The implementation inherits the complete AlignBeat main-branch
history through commit [`d2df394`](https://github.com/zaiisao/AlignBeat/commit/d2df394b1ed5e637fdd1d95c4dbb21cf69d49dc7).
The source commit is recorded in [`docs/model-provenance.md`](docs/model-provenance.md).

The acoustic model keeps AlignBeat's Beat This! backbone, spectrogram frontend,
monotonic candidate-time regression, order-preserving alignment, and fragment
stitching. Its event vocabulary is `DB/B/SD/BG`: downbeat, ordinary beat,
subdivision event, and background. Partial labels let unknown DB/B or subdivision
events remain marginalized instead of being assigned invented labels. A small
beat-synchronous head estimates whether beat intervals contain two or three
subdivisions.

The selected metrical readout is a separate linear 512-to-6 map over A5 frame
features. Its six classes are `(G,S) = (2,2), (3,2), (4,2), (2,3), (3,3),
(4,3)`. The selected G distribution combines the internal readout with
beat-index autocorrelation; the S distribution comes from the internal-plus-
external readout. To reproduce Experiment 16, autocorrelation uses conditional
DB/B evidence from a separate frozen A0 acoustic checkpoint, while A5 supplies
the public beat/downbeat/subdivision outputs and the features for both metrical
readouts. The two acoustic checkpoints share the same architecture. Their
probability product is an unconditional-G approximation, not a jointly
normalized conditional meter model. Canonical numerator outputs map the six
supported `(G,S)` classes to the conventional numerators `2, 3, 4, 6, 9, 12`:
simple meter (`S = 2`) has numerator `G`, and compound meter (`S = 3`) has
numerator `3G`. A numerator is not a written time signature, and written
denominators remain unsupported.

This model estimates a constant rhythmic grouping for a recording. Time-varying
meter tracking, denominators, asymmetric meters, and exact written time
signatures have not been validated.

## Installation

The inherited AlignBeat environment and package layout are retained:

```sh
conda env create -f environment.yml
conda activate alignbeat
pip install -e .
```

For CUDA, use the PyTorch and torchaudio builds matching the host's CUDA runtime.
The base acoustic architecture and the original three-class AlignBeat path remain
available unchanged through their existing modules.

## Inference

Checkpoints are distributed as documented bundles outside Git. The selected
bundle includes A5 and A0 acoustic checkpoints plus the two C0 readouts. See
[`docs/model-provenance.md`](docs/model-provenance.md) for their locations,
checksums, and conversion details.

```python
from alignbeat.inference.measure_this import MeasureThisPredictor

predictor = MeasureThisPredictor.from_fold(
    fold=0,
    checkpoint_root="/path/to/joint_metrical_segmentation",
    device="cuda",
)
prediction = predictor.predict_audio("recording.wav")

print(prediction.beat_times)
print(prediction.downbeat_times)
print(prediction.subdivision_event_times)
print(prediction.G, prediction.S, prediction.numerator)
print(prediction.gs_probabilities)
```

`predict_mel` is also available for an already preprocessed `[frames,128]`
log-mel spectrogram at 50 frames per second. Outputs include event candidates,
beat-interval subdivision-count predictions, point predictions (`G`, `S`,
`numerator`), metrical probabilities, and canonical numerator classes
`(2, 3, 4, 6, 9, 12)`. `G` and `S` are grouping conventions used by this model
(simple meter: `numerator = G`; compound meter: `numerator = 3G`); written
denominators and time-varying meter tracking remain unsupported/unvalidated.

## Training and evaluation

Training uses three sequential stages via [`launch_scripts/train_measure_this.py`](launch_scripts/train_measure_this.py):

1. **Stage 1 (`acoustic`, A3+count):** Initializes only `frontend` and `transformer_blocks` from the fold-matched Beat This! checkpoint (`beat_this-fold{0,5}.ckpt`), calibrates `subdivision_count_alpha` once on the first count-supervised batch (`0.1 * ||g_event|| / ||g_count||`), and trains for 20 epochs in `16-mixed` precision with `AdamW(lr=3e-4, weight_decay=0.01 on >=2D params)` and 1,000-step linear warmup + cosine decay using alignment event loss + `count_alpha * count_loss`:
   ```sh
   python launch_scripts/train_measure_this.py acoustic \
     --data-dir /path/to/beat_this/data \
     --sd-label-root /path/to/subdivision_label_construction \
     --expanded-s1-manifest /path/to/eligible_s1_regions.csv \
     --init-encoder-from /path/to/beat_this-fold0.ckpt \
     --output-dir /path/to/runs/a3_fold0 --fold 0
   ```
2. **Stage 2 (`continuation`, A0 and A5):** Initializes independently from Stage 1 `last.ckpt` and trains all acoustic parameters for 500 updates in FP32 with `AdamW(lr=1e-4, weight_decay=0.01 on all params)` and a 2,000-update cosine schedule (100-step warmup, 1,900-step decay to `1e-5`). `--objective event-count` produces **A0**; `--objective event-count-meter` adds a `MetricalReadout` supervised by the v2 expanded metrical manifest (`g_weights`, `c_a` from `sampler_and_loss_audit.json`) to produce **A5**:
   ```sh
   python launch_scripts/train_measure_this.py continuation \
     --data-dir /path/to/beat_this/data \
     --sd-label-root /path/to/subdivision_label_construction \
     --expanded-s1-manifest /path/to/eligible_s1_regions.csv \
     --init-checkpoint /path/to/runs/a3_fold0/checkpoints/last.ckpt \
     --objective event-count-meter \
     --expanded-metrical-manifest /path/to/expanded_metrical_supervision_v2.csv \
     --audit-json /path/to/sampler_and_loss_audit.json \
     --output-dir /path/to/runs/cont_fold0 --fold 0 --steps 500
   ```
3. **Stage 3 (`readout`, C0-I and C0-IE):** Freezes the A5 update-500 backbone (`eval()`, `torch.autocast("cuda", dtype=torch.float16)` feature extraction) and trains two identical-init `MetricalReadout` heads in FP32 for 1,000 updates (`AdamW(lr=1e-4, weight_decay=0.01)`, 1,000-step cosine schedule) using probability-space `normalized_meter_loss` over v3 internal (`C0-I`) and v3 internal + scheduled external (`C0-IE`) supervision:
   ```sh
   python launch_scripts/train_measure_this.py readout \
     --data-dir /path/to/beat_this/data \
     --sd-label-root /path/to/subdivision_label_construction \
     --expanded-s1-manifest /path/to/eligible_s1_regions.csv \
     --a5-checkpoint /path/to/runs/cont_fold0/fold0_A5_step0500.pt \
     --expanded-metrical-manifest /path/to/expanded_metrical_supervision_v3.csv \
     --external-metrical-manifest /path/to/external_metrical_supervision_v3.csv \
     --schedule-json /path/to/schedule_fold0_seed0.json \
     --output-dir /path/to/runs/readout_fold0 --fold 0 --steps 1000
   ```

Resulting checkpoints (`fold{0,5}_A5_step0500.pt`, `fold{0,5}_A0_step0500.pt`, `fold{0,5}_C0-I_step1000.pt`, `fold{0,5}_C0-IE_step1000.pt`) load directly via `MeasureThisPredictor(...)` or `MeasureThisPredictor.from_fold(...)`. The current two-acoustic-checkpoint architecture (`A5` + `A0`) is the retained experimental baseline, not necessarily the final research architecture. The clean training pipeline implements the retained scientific methodology; exact reproduction of historical optimization trajectories is not claimed or required, and the final model will be trained anew after dataset curation. Historical provenance, SHA-256 values, and commands are recorded in [`docs/model-provenance.md`](docs/model-provenance.md). Former remote `main` history is preserved in the
[`research-archive` branch](https://github.com/zaiisao/measure-this/tree/research-archive), while recent local experiment and training scripts reside in persistent local research backups rather than in the remote `research-archive` branch.

Run the inherited AlignBeat evaluation commands from the repository root:

```sh
python launch_scripts/compute_paper_metrics.py --models checkpoints/*.ckpt
python -m pytest -m 'not integration and not slow'
```

The selected development evaluation used folds 0 and 5 and 738 constant-meter
recordings. Both the joint `(G,S)` accuracy and the canonical numerator accuracy
are 94.72%. The clean inference utilities and saved
feature-cache reproduction script are described in the provenance report.
Development folds have been repeatedly inspected and are not independent test
sets. No independent confirmation data were used for this reconstruction.

## Model lineage and license

This repository imports AlignBeat's complete source history without squashing or
changing its original commits. AlignBeat is built on Beat This! and retains its
upstream notices. The MIT license and copyright notices remain in [`LICENSE`](LICENSE).
Please cite the AlignBeat paper when using its acoustic alignment framework:

```bibtex
@misc{ahn2025alignbeat,
  title         = {AlignBeat: A Latent Variable Model for Multi-Class Beat Tracking
                   from Partially Labeled Data},
  author        = {Ahn, Jaehoon and Hwang, Tae Gum and Jung, Moon-Ryul},
  year          = {2025},
  eprint        = {2510.14391},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  doi           = {10.48550/arXiv.2510.14391},
  url           = {https://arxiv.org/abs/2510.14391v3}
}
```
