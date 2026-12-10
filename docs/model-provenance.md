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
branch was created at and verified against that exact commit. The existing
research checkout, its dirty files, local branches, and tags have been left in
place. The historical four-class AlignBeat worktree is at
`/disk3/jaehoon/measure-this-historical-four-class-alignbeat/experiments/alignbeat_four_class_subdivision/AlignBeat`;
its checked out commit is `868b71e37d85d3b5560cc8e8941ff863c66f8700` and it
contains additional uncommitted research changes. It was not modified by this
reconstruction.

## Selected configuration

The frozen evaluation configuration is `q6_hybrid_C0I_C1acf`:

1. A5 four-class acoustic AlignBeat model, with output order `DB/B/SD/BG`.
2. C0-I six-class linear readout for internal G evidence.
3. C0-IE six-class linear readout for S evidence, trained with internal and
   external metrical supervision.
4. C1 beat-index autocorrelation probabilities for G at lags 2, 3, and 4.
5. Equal-weight product of C0-I G probabilities and C1 probabilities.
6. An unconditional-G approximation: multiply the fused G probabilities by
   C0-IE's S probabilities. This does not use C0-I's conditional `G|S` output.
7. Aggregate equivalent `(G,S)` classes by canonical numerator `G*S`.

The joint distribution is ordered as `((2,2),(3,2),(4,2),(2,3),(3,3),(4,3))`.
The canonical numerator classes are `(4,6,8,9,12)`, where numerator 6 receives
mass from both `(3,2)` and `(2,3)`. Numerator output does not identify a
denominator or written time signature.

## Checkpoint bundle

Checkpoint files remain outside Git. These exact files were used and their
SHA-256 values were verified:

| Fold | Component | Original location | SHA-256 |
| --- | --- | --- | --- |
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

The original A5 checkpoints strict-load into `MeasureThisTracker`: all 206
model parameters/buffers matched on each fold. The C0 readouts strict-load into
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

- A3+count initialization: 20 epochs, four-class ordered subset alignment,
  1,500-frame windows at 50 Hz, 8 excerpts per batch, two candidate-attention
  layers on top of the six-layer, 512-dimensional Beat This! encoder. The historical
  run used AdamW at `3e-4`, weight decay `0.01`, and 1,000 warmup steps; no
  tempo, pitch, or mask augmentation. It added the five-position beat-synchronous
  count head with class- and composition-balanced count loss.
- A5 update-500 continuation: 500 updates from each fold's A3+count checkpoint,
  AdamW at `1e-4`, weight decay `0.01`, 100 warmup steps and the recorded
  2,000-step cosine horizon. It included internal partial six-class metrical
  supervision as well as the A3+count objective. The count gradient ratio was
  `0.1`; the saved per-fold count coefficients are `4208.4468` (fold 0) and
  `704.8692` (fold 5). The weighted metrical loss used the fold-specific
  train-derived class weights and normalization recorded by the original run.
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
available. Short parity inference used GPU 0; unrelated processes on GPUs 1 and
3 were left untouched.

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

### Frozen C0 outputs and Experiment 16 score

`tools/verify_cached_readout.py` recalculates the C0-I and C0-IE G marginals
from the preserved A5 feature caches on all 741 fold-0/5 cache records. The
maximum absolute difference against the stored per-recording references, which
are rounded to six decimal places, was `5.96e-7` for each head on each fold.

`tools/reproduce_experiment16.py /path/to/measure-this-research-checkout`
reconstructs the selected phase-E fusion on the same verified constant-meter
population. Results:

| Measure | Result |
| --- | ---: |
| Joint `(G,S)` accuracy | `0.94715` (738 recordings; reported as `0.9472`) |
| G accuracy | `0.94851` |
| Canonical numerator accuracy | `0.95799` |
| Composition-macro joint accuracy | `0.96607` (658 compositions) |

Joint class recalls: `(2,2)=0.6667`, `(3,2)=0.7313`, `(4,2)=0.9857`,
`(2,3)=0.8824`, `(3,3)` unavailable (zero support), and `(4,3)=0.0` (3
recordings). The joint score is not the numerator score.

### Verification still required before publishing

The configured Beat This spectrogram directory currently contains no
spectrogram archives. The saved feature caches include frame features and
selected posterior summaries but do not include the raw validation
spectrograms or all event logits. Consequently, this reconstruction could not
rerun the historical 738 recordings through the entire acoustic and stitching
pipeline or compare real-recording event metrics (beat/downbeat and SD F1).
Those checks are required before replacing the destination repository's public
`main`; no replacement push should occur until the original inputs are restored
and the end-to-end parity panel passes.
