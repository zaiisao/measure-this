# Selected model provenance and verification

## Source history and preservation

The implementation in this worktree is based directly on the latest public
AlignBeat main commit available at reconstruction time:

```text
d2df394b1ed5e637fdd1d95c4dbb21cf69d49dc7  Release AlignBeat 1.0.0
```

All inherited commits and their authorship remain in Git history. Measure This
adds commits on top of that lineage; it does not import the unrelated research
history into the implementation branch.

The destination repository's original `main` was
`057103dd0b891bdea5564e96eb6e3c8f6913b4c6`. The remote `research-archive`
branch was created at and verified against that exact commit (it does not contain
recent local experiment and training scripts, which are preserved in persistent
local research backups under `/disk3/jaehoon/measure_this_backups/`). The existing
research checkout, its dirty files, local branches, and tags have been left in
place. The historical four-class AlignBeat worktree is at
`/disk3/jaehoon/measure-this-historical-four-class-alignbeat/experiments/alignbeat_four_class_subdivision/AlignBeat`;
its checked out commit is `868b71e37d85d3b5560cc8e8941ff863c66f8700` and it
contains additional uncommitted research changes. It was not modified by this
reconstruction.

## Selected configuration

The frozen evaluation configuration is `q6_hybrid_C0I_C1acf`:

1. A5 four-class acoustic AlignBeat model, with output order `DB/B/SD/BG`.
2. A0 step-500 four-class acoustic checkpoint supplies the conditional DB/B
   sequence used by the selected C1 beat-index ACF calculation.
3. C0-I six-class linear readout for internal G evidence over A5 features.
4. C0-IE six-class linear readout for S evidence, trained with internal and
   external metrical supervision.
5. C1 beat-index autocorrelation probabilities for G at lags 2, 3, and 4,
   computed from the A0 conditional DB/B values at every beat candidate.
6. Equal-weight product of C0-I G probabilities and C1 probabilities.
7. An unconditional-G approximation: multiply the fused G probabilities by
   C0-IE's S probabilities. This does not use C0-I's conditional `G|S` output.
8. Map the six `(G,S)` classes to conventional canonical numerators
   `(2, 3, 4, 6, 9, 12)`: simple meter (`S=2`) maps to `G` and compound meter
   (`S=3`) maps to `3G`.

The historical Experiment 16 scoring pipeline combines C0-I features/posteriors
from A5 with C1 ACF inputs from the frozen A0 checkpoint. For each A0 candidate,
it retains the beat when `p(DB)+p(B) >= 0.5` and uses
`p(DB)/(p(DB)+p(B))`; it does not deduplicate close candidates. ACFs at
beat-index lags 2, 3, and 4 are normalized and softmaxed at temperature 1. A5
remains the model for returned beat, downbeat, and subdivision predictions.
Reproducing the published G/S scores therefore requires both acoustic
checkpoints; using A5 alone for ACF is a different inference configuration.

The joint distribution is ordered as `((2,2),(3,2),(4,2),(2,3),(3,3),(4,3))`.
The canonical numerator classes are `(2,3,4,6,9,12)`, using `numerator = G` for
simple meter (`S=2`) and `numerator = 3G` for compound meter (`S=3`). Numerator
output does not identify a written denominator or time signature, and
time-varying meter tracking remains unvalidated.

## Checkpoint bundle

Checkpoint files remain outside Git. These exact files were used and their
SHA-256 values were verified:

| Fold | Component | Original location | SHA-256 |
| --- | --- | --- | --- |
| 0 | A0 event/ACF source, update 500 | `validation/joint_metrical_segmentation/checkpoints/fold0_A0_step0500.pt` | `6487e7d8589c0b7c97ba9c76fe4bb9b64822398858ee31dd6bc666b8d2a1f749` |
| 5 | A0 event/ACF source, update 500 | `validation/joint_metrical_segmentation/checkpoints/fold5_A0_step0500.pt` | `926f26c0ca55e1c7ee5cc0468996586c1e878c14977562f58026cd611842dc41` |
| 0 | A5 acoustic, update 500 | `validation/joint_metrical_segmentation/external_supervision_training/checkpoints/fold0_A5_step0500.pt` | `2d58789d5a66aa952bce5994849b6a15f20a9e50339c8d6cb631910811a747eb` |
| 5 | A5 acoustic, update 500 | `validation/joint_metrical_segmentation/external_supervision_training/checkpoints/fold5_A5_step0500.pt` | `322565572f208a7d20e644608b2c14be7a65cf780f9b5f1736d486809d2daae1` |
| 0 | C0-I, update 1000 | `validation/joint_metrical_segmentation/beat_synchronous_meter/checkpoints/fold0_C0-I_step1000.pt` | `a8770f89b5aa9dfb03db20b23c99390b9346d2e9f13180accf8437f9aae2722c` |
| 0 | C0-IE, update 1000 | `validation/joint_metrical_segmentation/beat_synchronous_meter/checkpoints/fold0_C0-IE_step1000.pt` | `e0d6842a7ec4c2b4774e09ddf7455ba9d120e7df55e6bcf55e123bf5240dd72e` |
| 5 | C0-I, update 1000 | `validation/joint_metrical_segmentation/beat_synchronous_meter/checkpoints/fold5_C0-I_step1000.pt` | `b4101dd4dd12b3aa1fecee8849c44c66806ea5016a6afb79afb0a8257ba19b1e` |
| 5 | C0-IE, update 1000 | `validation/joint_metrical_segmentation/beat_synchronous_meter/checkpoints/fold5_C0-IE_step1000.pt` | `31a004c70e2cc8b763b4ac1b710515c9b773274eccd5ddaad47ef55c50ec8601` |

The A5 update-500 models were initialized from the fold-matched A3+count
checkpoint and continued for 500 updates. Those initial checkpoints are preserved
in the historical worktree:

| Fold | Initial checkpoint | SHA-256 |
| --- | --- | --- |
| 0 | `runs/count_joint_fold0/checkpoints/last.ckpt` | `c58fbb55f53b0433269fb9192d2442be54e074fef73c95633a1f1ee887eabf96` |
| 5 | `runs/count_joint_fold5/checkpoints/last.ckpt` | `74fda27e4cacd8e30b85868d4eaecd497d1fb5195a4ac5930786435c8013b9b0` |

The original A0 and A5 checkpoints strict-load into `MeasureThisTracker`; the
selected implementation loads the fold-matched A0 model only for its C1 ACF
evidence and returns events from A5. The C0 readouts strict-load into
`MetricalReadout` with their original 512-to-6 projection.

The A3 run configuration records identity candidate placement with 1,500 slots
over a 1,500-frame window and a candidate offset bound of `0.499`. The clean
tracker uses those values; this differs from the generic three-class AlignBeat
defaults.

Historical implementation provenance for the four-class model includes the
following files in the preserved worktree:

| File | SHA-256 |
| --- | --- |
| `alignbeat/model/tracker.py` | `b80c18e82de94a95c29c19091bd34b802c6d5870622f22492c6878326df28df1` |
| `alignbeat/model/subdivision_count.py` | `1da75587a77f0a0f08e75e84ff693a6346ae1080645c229b6d8467cf1af21d2d` |
| `alignbeat/training/four_class_criterion.py` | `0527933fc482ae75a54c79cc38cdd6b9caa5a6546bec50262cf53be968519533` |

The original metrical supervision and Experiment 14/16 implementations are in
the archived research branch. Their original data preparation and split
provenance are retained there; the clean package ports only the selected
architecture and readout path.

## Training recipe provenance

No training was performed for this reconstruction. The selected checkpoints
were produced by the archived scripts and exact inputs below:

- A3+count initialization: configured for 20 epochs, four-class ordered subset
  alignment, 1,500-frame windows at 50 Hz, 8 excerpts per batch, two
  candidate-attention layers on top of the six-layer, 512-dimensional Beat This!
  encoder. The selected historical `last.ckpt` checkpoints were saved at epoch
  15, global step 7,968 (fold 0) and epoch 16, global step 8,449 (fold 5). The
  historical run used AdamW at `3e-4`, weight decay `0.01`, and 1,000 warmup
  steps; no tempo, pitch, or mask augmentation. It added the five-position
  beat-synchronous count head with class- and composition-balanced count loss.
  The clean training pipeline (`launch_scripts/train_measure_this.py`) implements
  this retained scientific methodology without claiming exact replay of historical
  optimization trajectories; the final model will be trained anew after dataset
  curation, and the two-acoustic-checkpoint architecture remains the retained
  experimental baseline rather than necessarily the final research architecture.
- A5 update-500 continuation: 500 updates from each fold's A3+count checkpoint,
  AdamW at `1e-4`, weight decay `0.01`, 100 warmup steps and the recorded
  2,000-step cosine horizon. It included internal partial six-class metrical
  supervision as well as the A3+count objective. The count gradient ratio was
  `0.1`; the saved per-fold count coefficients are `4208.4468` (fold 0) and
  `704.8692` (fold 5). The weighted metrical loss used the fold-specific
  train-derived class weights and normalization recorded by the original run.
- A0 step-500 grouping checkpoint: the A3+count-only control from archived
  Experiment 2, using the four-class alignment plus beat-synchronous count
  objective without metrical loss. Its archived config records AdamW `1e-4`,
  weight decay `0.01`, batch 8, 1,500-frame windows, 100 warmup updates, and a
  2,000-update cosine horizon. This separate control checkpoint is required
  because Experiment 16 calculated its selected ACF from A0 DB/B predictions.
- C0-I and C0-IE: frozen A5 features, a linear `512 -> 6` readout, 1,000
  updates, AdamW at `1e-4`, weight decay `0.01`, 100 warmup steps then cosine
  decay. C0-I used internal verified metrical regions. C0-IE added the selected
  external supervision streams (GAPS, METER2800, and SynTheory) under the
  original fold-exclusion rules and sampling schedule.

Dataset manifests and curation code are preserved in the research archive. The
clean inference package does not ship large datasets, caches, or checkpoints.
Exact command-line reproduction of the historical training sequence still
requires those preserved inputs and the archived run scripts.

The archived source tree records these invocations (replace data and manifest
paths with the preserved local copies):

```sh
# A3+count initialization, fold 0; change the fold and pretrained checkpoint for fold 5.
python launch_scripts/train.py --name count_joint_f0 --gpu 0 --head_type subset \
  --four-class --subdivision-count-head --count-encoder-grad-ratio 0.1 \
  --sd-supervision full --fold 0 --seed 0 --max-epochs 20 --batch-size 8 \
  --lr 0.0003 --weight-decay 0.01 --warmup-steps 1000 --train_length 1500 \
  --max-offset 0.499 --no-tempo-augmentation --no-pitch-augmentation \
  --no-mask-augmentation --data-dir /path/to/beat_this/data \
  --sd-label-root /path/to/subdivision_label_construction \
  --expanded-s1-manifest /path/to/eligible_s1_regions.csv \
  --init_encoder_from /path/to/beat_this-fold0.ckpt

# A5 continuation from the matching A3+count checkpoint, then C0 readout training.
python validation/joint_metrical_segmentation/external_supervision_training/train_exp11.py \
  --fold 0 --arms A5 --gpu 0 --steps 500
python validation/joint_metrical_segmentation/beat_synchronous_meter/train_exp14.py \
  --fold 0 --gpu 0 --steps 1000
```

The Experiment 14 script trains its documented arm panel in lockstep; the
selected outputs are C0-I and C0-IE. It reads fold-specific internal and external
supervision schedules and manifests from the archived experiment tree. Fold 5
uses the corresponding fold-5 arguments and initial checkpoint. These commands
describe how the historical checkpoints were produced; they are not required for
inference and were not run during this reconstruction.

## Numerical verification

The project environment was `/home/sogang/mnt/db_1/anaconda3/envs/alignbeat`
(PyTorch 2.7.1+cu118). The machine exposed four RTX A6000 GPUs and CUDA was
available. The full development pass used the otherwise idle host GPU 2
(`CUDA_VISIBLE_DEVICES=2`, process-visible `cuda:0`); unrelated jobs on GPUs 1
and 3 were left untouched. No training or test/independent-confirmation data
access occurred.

### Historical acoustic forward parity

With the fold-0 A5 checkpoint and identical 1,500-frame input, the historical
`AlignBeatTracker` and the reconstructed `MeasureThisTracker` produced exactly
equal GPU outputs:

| Tensor | Maximum absolute difference |
| --- | ---: |
| Encoder features | 0.0 |
| Four-class event logits | 0.0 |
| Candidate timestamps | 0.0 |

This is an architecture/checkpoint forward parity check on a deterministic
synthetic spectrogram input. It is not a replacement for real-recording
end-to-end parity.

### Full development inference and Experiment 16 score

`tools/verify_development_panel.py` re-runs the selected checkpoints over all
571 fold-0 and 573 fold-5 development recordings using 1,500-frame windows,
150-frame ownership borders, batches of eight windows, and CUDA FP16
autocast. Beat/downbeat evaluation trims five seconds from both ends and uses
the historical 70 ms one-to-one matching tolerance. The matched beat and
downbeat TP/FP/FN totals were:

| Fold | Events | TP | FP | FN | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | Beat | 126,710 | 12,402 | 19,911 | 0.88691 |
| 5 | Beat | 121,774 | 18,954 | 19,944 | 0.86228 |
| 0 | Downbeat | 31,230 | 8,018 | 7,080 | 0.80533 |
| 5 | Downbeat | 29,220 | 9,397 | 11,805 | 0.73378 |

All beat TP/FP/FN vectors match the historical report for 1,144/1,144
recordings. Downbeat vectors match for all 941 recordings with annotated
downbeats. Candidate counts agree on all recordings; the 1,143 non-empty
candidate-time sequences differ from the saved five-decimal times by at most
`5 µs` (the remaining recording has an empty sequence). Pooled beat F1 is
`0.87467`; pooled downbeat F1 is `0.76908`.

The archive has verified subdivision-event labels for only 30 development
recordings (6 in fold 0, 24 in fold 5). On this restricted subset, using the
same 70 ms tolerance, subdivision TP/FP/FN are `12,067/10,024/12,722`
(precision `0.5462`, recall `0.4868`, F1 `0.5148`). These counts match the
historical report on all 30 labeled recordings. This is a limited annotation
subset, not an all-recording SD estimate.

The selected G/S readouts use A5 frame features and the selected ACF uses A0
conditional DB/B evidence. On the 738 verified constant-meter recordings,
recomputed C0-I G probabilities differ from cached references by at most
`2.98e-6`, and recomputed C1 ACF probabilities by at most `5.15e-7`. The
recomputed C0-IE S probabilities differ from A5 feature-cache outputs by at
most `7.16e-7` (fold 0) and `4.77e-7` (fold 5). The resulting `(G,S)` predictions
match the Experiment 16 cache on all 738 records.
The metrics are:

| Measure | Fold 0 | Fold 5 | Pooled |
| --- | ---: | ---: | ---: |
| Verified recordings | 370 | 368 | 738 |
| G accuracy | 0.96757 | 0.92935 | 0.94851 |
| G balanced accuracy | — | — | 0.83395 |
| S accuracy | 0.99730 | 0.96739 | 0.98238 |
| S balanced accuracy | — | — | 0.96664 |
| Joint `(G,S)` accuracy | 0.96757 | 0.92663 | 0.94715 |
| Canonical numerator accuracy | 0.96757 | 0.92663 | 0.94715 |

Composition-macro joint accuracy is `0.96607` across 658 compositions. G recall
is `0.7895/0.7313/0.9810` for G2/G3/G4. Joint-class recalls are `(2,2)=0.6667`,
`(3,2)=0.7313`, `(4,2)=0.9857`, `(2,3)=0.8824`, `(3,3)` unavailable (zero support), and `(4,3)=0.0` (3 recordings). Under the
conventional numerator mapping (`2, 3, 4, 6, 9, 12`, with simple `numerator = G`
and compound `numerator = 3G`), all six classes remain distinct and canonical
numerator accuracy equals joint `(G,S)` accuracy (`0.94715`). (An earlier
collapsed pulse-count `G*S` metric gave `0.95799`, which measured pulse-count
classification rather than conventional numerator accuracy.)

`tools/reproduce_experiment16.py /path/to/measure-this-research-checkout`
rebuilds the selected fusion metrics from the preserved feature cache. The
full-recording verification can be repeated with:

```sh
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 python tools/verify_development_panel.py \
  --reference-root /path/to/measure-this/validation/joint_metrical_segmentation/external_supervision_training/predictions \
  --metrical-reference /path/to/measure-this/validation/joint_metrical_segmentation/experiment_16/predictions/per_recording_phase_c_d.jsonl \
  --verified-region-root /path/to/measure-this/validation/complete_verified_regions \
  --checkpoint-root /path/to/measure-this/validation/joint_metrical_segmentation \
  --device cuda:0 --output /tmp/measure-this-development-panel.json
```

`--only-sd-targets` runs the small subset with verified subdivision labels.
The primary report JSON was kept outside the repository at
`/tmp/measure-this-development-panel-verified.json`; it contains per-recording
comparisons and probability differences, not model outputs or checkpoints.

### Regression tests and publication gate

All inherited and added tests passed: `91 passed` in the project environment,
including both audio integration tests and the compiled-head test. The original
Measure This `main` and `research-archive` were both verified at
`057103dd0b891bdea5564e96eb6e3c8f6913b4c6` before publication. The source
AlignBeat history remains unchanged at `d2df394b1ed5e637fdd1d95c4dbb21cf69d49dc7`.
