<!-- skpv2-project-documentation: experiment-history -->

# Experiment History

This is the project's experiment registry. Keep it current as experiments are
launched, stopped, fail, or become selected baselines.

This document is complementary to [DECISION_LOG.md](DECISION_LOG.md), and some
overlap is expected:

- **Experiment History** emphasizes what was run, its configuration, its result,
  and its disposition.
- **Decision Log** contains the deeper analysis explaining why an experiment or
  direction was selected, rejected, revised, or deferred.

Template-framework decisions belong in the repository-root
[`DECISIONS.md`](../DECISIONS.md), not here.

## Selected results

| Experiment | Configuration | Result | Decision |
|---|---|---|---|
| K01 | MobileNetV4 Small, 192 | 94.19% official test AP | Fast |
| L02 | ConvNeXt Atto, 224 | 95.35% official test AP | Balanced |
| I07 | ConvNeXt Small, 320 | 96.80% official test AP | Large and distillation teacher |

See the [machine-readable ledger](ledger.csv) and [reproduction guide](REPRODUCE.md).

## Active experiments

Record the run ID, config, folds, launch date, and current status for work that
is still running.

## Completed experiments

For each interpretable run, record:

- objective or hypothesis;
- exact config and run ID;
- data version and split contract;
- primary and important secondary metrics;
- comparison with the relevant baseline;
- artifacts or checkpoint location; and
- disposition and link to a detailed decision-log entry when appropriate.

## Failed or interrupted runs

Distinguish infrastructure and data-contract failures from models that trained
successfully but underperformed. A failed launch is not architecture evidence.


## 2026-12-13 · TotalClassifier v1.0.0

SKPv2 base 5577958. The [decision log](DECISION_LOG.md) describes the split,
orientation, label matching, limitations and next comparisons.

### A00 · Published reference completed

Run `a00/20261213-144342` used 79,690 slices from 120 dev studies. Results are
equal-plane macro AP in percent on the 116 shared labels.

| Preprocessing | Mode | All | No exact v2 match | Long | >1,024 axial slices |
|---|---|---:|---:|---:|---:|
| Soft tissue, stretch | Single | 88.87 | 81.56 | 69.83 | 63.98 |
| Soft tissue, stretch | Series | 90.03 | 83.37 | 71.70 | 66.69 |
| Broad HU, fit | Single | 86.33 | 75.02 | 55.66 | 48.64 |
| Broad HU, fit | Series | 88.35 | 78.13 | 58.93 | 51.47 |

Reproduce with `bash scripts/tc_reference.sh` using locally cached weights.
Compute subgroup scores from the resulting exports with the command below.

```bash
./skp-env .venv/bin/python -m skp.tc.report experiments/a00/20261213-144342/*.npz --output artifacts/reports/a00.csv
```

### A01 and A02 · Training launched

Run IDs `a01/baseline-v100` and `a02/baseline-v100`. Use the corresponding
`experiments/<config>/baseline-v100/fixed_split/` for logs and checkpoints.
A01 varies windows, A02 fixes level 250 and width 2500. Both use ImageNet
initialized EfficientNetV2-B0, one 256×256 channel, average pooling, 0.1
dropout and 117 logits. Each batch has 64 slices per plane. Seed 42,
BF16, masked BCE, AdamW with peak LR 0.0005, 1,500 warmup updates from
0.00001 then cosine to 0.000001, weight decay 0.01 except biases and BN,
gradient clipping at 1.0, EMA decay 0.99 with 500-step warmup. Each run
has 15 epochs of 2,000 steps. Selection uses development macro AP across 117
classes. Compare the best EMA predictions with A00 via the report command.

The first temporary smoke required diagnostic file-store opt-in. A four-batch
rerun succeeded. The first production preflight rejected an inherited SQLite
URI before any training. Both production launchers now explicitly load the
project server URI from .env and passed served MLflow preflight. No local
tracking exception was used for production.

### A00 geometry sensitivity · Completed

Run `a00_geometry/20261213-145017`, reproducible with
`bash scripts/tc_geometry.sh`. Only the eight long development studies,
13,000 slices, contributed. Both windows use float32 bilinear warpAffine.
Fit preserves aspect ratio and pads with the window minimum. Stretch fills
the entire 256×256 canvas independently along each axis.

| Window | Resize | Single AP | Series AP | Sagittal series | Coronal series | Axial series |
|---|---|---:|---:|---:|---:|---:|
| Broad | Fit | 55.66 | 58.93 | 38.48 | 48.48 | 89.82 |
| Broad | Stretch | 68.25 | 69.15 | 52.12 | 65.68 | 89.67 |
| Soft | Fit | 59.54 | 62.92 | 41.67 | 56.56 | 90.53 |
| Soft | Stretch | 69.83 | 71.69 | 55.43 | 68.92 | 90.72 |

This diagnostic shared GPU 0 briefly with A02 in the first epoch. Discard
that interval for throughput comparisons.

### A01 and A02 · Epoch 1 of 15, provisional

Both step-2,000 EMA exports contain 79,690 unique dev rows. All 117 labels
and targets match the release by ID. Both wrote ranked and last checkpoints
and advanced to epoch 2. Current and best coincide after this first validation.

| Run | 117 AP | 116 AP | 116 no exact v2 match | 116 long | Validation BCE |
|---|---:|---:|---:|---:|---:|
| A01 | 91.42 | 92.14 | 90.60 | 90.48 | 0.06087 |
| A02 | 91.96 | 92.69 | 91.36 | 91.30 | 0.05741 |

Validation uses the broad input for both. The difference does not determine
robustness to other windows. No candidate inference speed measurement yet.

### A01 and A02 · Completed 2026-12-13

Both MLflow runs finished all 30,000 updates. Best and final EMA predictions
are in fixed_split/predictions. Best exports were checked against the 79,690
dev IDs and shared targets using skp.tc.report. Macro AP is in percent.

| Run | Best epoch | Best 117 | Final 117 | Best 116 | No exact v2 match | Long | Recorded ≥5 mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| A01 | 11 | 94.129 | 94.088 | 94.816 | 93.959 | 93.789 | 96.045 |
| A02 | 8 | 94.141 | 94.094 | 94.845 | 93.965 | 93.850 | 95.757 |

The 12 thick studies are resampled to 1.5 mm. Native anisotropy and missing
geometry remain untested. L6 averaged 14.48% and 12.47% AP respectively
with only three positive dev studies. Retain both checkpoints for window
and spacing stress tests. The broad-window difference alone is inconclusive.

## 2026-12-13 · A03–A06 acquisition experiments

All four use A01's random windows, ImageNet initialization, matched seed,
batching and 30,000-update schedule. Run IDs are `<config>/acq-v100`.
See the [decision log](DECISION_LOG.md) for sampling, target assumptions
and the A06 selection rule.

| Run | Change | Initial status |
|---|---|---|
| A03 | Square resize | Launched on GPU 0 |
| A04 | Simulate aspect ratios without slab degradation | Launched on GPU 1 |
| A05 | Slab and interval simulation with physical aspect preserved | Queued after A03 benchmark |
| A06 | Combined native-array simulation with selected resize | Queued after A03 and A04 benchmarks |

All four four-batch diagnostic runs succeeded. A subsequent boundary test
caught a kernel slice that exceeded the available superior edge by one
weight. Fixed before production launch and verified on first, interior and
last usable axial centers, including corrupt-neighbor exclusion.

The two independent tmux queues invoke `scripts/tc_acq_queue.sh a03` and
`scripts/tc_acq_queue.sh a04` after starting the corresponding first
training jobs via `scripts/tc_acq_train.sh`. The training completion marker
requires a successful exit and final prediction export. Each queue runs
`scripts/tc_spacing.sh <config>` on its two best EMA checkpoints in turn.
The same development benchmark launched separately on A01 and A02 during
early training. Exclude concurrent workloads from speed comparisons.
Scenario predictions follow validation_predictions_best.npz ID order.
Metrics are recorded under each run's spacing/summary.json and in MLflow.

The first A01/A02 spacing evaluations stopped at the clean logit parity
check. Aligning cuDNN benchmarking and high matmul precision with training
gave zero mean absolute logit error on all 79,690 slices for both baselines.
The evaluator logs that difference and checks probability MAE below 0.001
and absolute AP change below 0.001 on every plane before stress testing.
The repeat A05/A06 smoke runs after the edge correction passed, including
the A06 fit override. The full suite passed 231 tests.

## 2026-12-13 · RSNA development comparison

A03 and A06 final epoch 15 EMA checkpoints scored 379,221 views from 300
development studies on 116 common TotalSegmentator 2.11.0 labels. Native
equal-plane mAP was 94.228% and 94.245%. The paired difference was +0.016
points (95% bootstrap interval −0.089 to +0.115). Filtering 350 flagged
pairs gave +0.021 points. The comparison (historical local report)
includes source support, calibration and interpolation checks.

## 2026-12-13 · A07–A12

Two persistent single-GPU lanes started at 21:42:56 EST with 5 h 45 min
limits each including evaluation, reserving half a GPU-hour for checks.
A07 and A08 use seed 42 with half dose and half dose on reformats only.
A09 through A12 repeat none, full, half and half on reformats at seed 137.
The two controls at seed 42 are A03 and A06. Training uses v1.0.0 only.
All six passed a sampled BF16 forward and backward pass. Ten focused
tests passed. The full CUDA-visible suite had one forked CUDA initialization
failure in the two-process checkpoint export test. All 232 tests passed
with CUDA hidden. The analysis (historical local report)
includes native, ordered-series and disagreement checks.

All six runs completed with tracked final and best EMA exports. Two-seed
means for none, full, half and reformats-only were 94.276, 94.219, 94.208,
94.215 internally and 94.240, 94.232, 94.296, 94.243 on native RSNA.
Full simulation led at synthetic 8 mm. Complete-series cord adjustment
added 0.888 to 0.960 points on RSNA across eight checkpoints. Both lanes
and matched stress comparisons used about 9.5 GPU-hours together.

## 2026-12-14 · B01–B08

Queued at 05:28 EST after the inference screen (historical local report)
identified speed candidates. Each lane waits for the GPU benchmark, then
runs a BF16 full-batch smoke before each training job. Compare the final
EMA export to A03 (94.347% at epoch 15). The best export is secondary.
Only the backbone and its required constructor options vary.

| Run | Encoder | GPU |
|---|---|---:|
| B01 | ConvNeXt-Atto | 0 |
| B02 | MobileNetV4-Conv-Small | 1 |
| B03 | ConvNeXt-Zepto RMS | 0 |
| B04 | EfficientViT-M3 | 1 |
| B05 | EfficientViT-B0 | 0 |
| B06 | MobileNetV3-Small | 0 |
| B07 | ConvNeXt-Femto | 1 |
| B08 | MobileNetV3-Large | 1 |

All eight pretrained CPU sample, backward and optimizer checks passed.
The focused tests passed 12 cases and the CUDA-hidden full suite passed
240 tests. Keep the locked cohorts untouched. No training estimates are
derived from benchmark-only randomly initialized classifiers.

At 05:38 EST B01 and B02 each passed a 192-slice CUDA BF16 backward
and optimizer smoke. Both launched with MLflow tracking on separate
A6000s. Each later model is gated by its own smoke. The complete
compiled CT sweep returned 29 accepted conditions and one excluded
MobileNetV3-Small BF16 condition. The verification gate for 30/30
therefore returned nonzero. This did not affect training. All 234
eager CT conditions and 30 warm compiled batch conditions passed.

## 2026-12-14 — C01–C12 input and pooling ablations

Queued under inputs-v100 with the original curated v1.0.0 split and
117 slice labels derived from TotalSegmentator masks. All use pretrained
backbones, plane-balanced sampling, batch 192, BF16, AdamW, 15 epochs of
2,000 updates, and the matched parent schedule. Only internal data enter
training. Compare final EMA at 30,000 updates, reporting best separately.

| Control | Backbone | 192 square | Four channels | Mean and max |
|---|---|---|---|---|
| A03 | EfficientNetV2-B0 | C01 | C05 | C09 |
| B01 | ConvNeXt-Atto | C02 | C06 | C10 |
| B03 | ConvNeXt-Zepto RMS | C03 | C07 | C11 |
| B07 | ConvNeXt-Femto | C04 | C08 | C12 |

Each column changes only its indicated policy. Otherwise use one
channel, 256 square stretch and average pooling. The queue script
tc_next_queue.sh waits for successful control inference on its device.
Device 0 handles odd runs and device 1 handles even runs in order.
Each model must pass its full batch CUDA smoke before training.
After each lane finishes, tc_window_queue.sh checks C05–C08 on all
four channels together, each alone, and soft, lung, bone and brain
in the generic slot. Outputs go to fixed_split/window_metrics.json.
The CPU pretrained samples, forward, backward and optimizer passed for
all twelve. The focused tests passed 13 cases and the CUDA-hidden full
suite passed 253. MLflow passed preflight.

At 10:09 EST C01 and C02 passed the batch 192 CUDA optimizer check
and began training on separate RTX A6000 devices. Both logged finite
loss in MLflow. The ten remaining runs are queued. Control inference
completed on 300 RSNA development studies and ten internal conditions.
Independent RSNA agreement was 94.228, 94.176, 93.682 and 94.296 percent
in the table order. B07's paired difference from A03 included zero.
A03 led after the complete sagittal stack adjustment and across the
internal conditions. No locked studies were scored.

## 2026-12-14 — D01–D04 slot ablations

Queued via scripts/tc_slots_queue.sh under slots-v100. Each configuration
inherits C08's pretrained ConvNeXt-Femto, fixed v1.0.0 split, 117 targets,
seed 42, canonical four-channel 256 square validation and 15 epochs of
2,000 updates at batch 192. Each run starts from ImageNet initialization.

| Run | Four fixed | One fixed | One arbitrary | Random slots |
|---|---:|---:|---:|---|
| C08 | 40% | 40% | 20% | None |
| D01 | 40% | 40% | 20% | Single inputs |
| D02 | 40% | 40% | 20% | All inputs |
| D03 | 40% | 20% | 40% | None |
| D04 | 40% | 20% | 40% | Single inputs |

GPU 1 runs D01 then D03. GPU 0 runs D02 then D04 after its previous
window evaluation. Each lane requires its own C queue to exit
successfully and runs the full batch CUDA check before each launch.
After training, tc_window_eval.py --all-slots writes separate
fixed_split/slot_metrics.json files for the two models on each
lane and the C08 control on GPU 1. The existing C08 window_metrics.json
is preserved. CPU forward, backward and optimizer checks passed for
each arm and 15 focused tests passed.

Full CUDA-hidden suite passed 255 tests. D01 passed the CUDA smoke
and started at 17:04 EST with a finite batch loss and confirmed MLflow
parameters. The second lane is waiting on the prior C experiments.

## 2026-12-14 — D05 and development box comparison

D05 began at 20:35 EST on device 0 via tc_slots_queue.sh 0-d05 after
the previous lane exited successfully. MLflow recorded full shuffle
and arbitrary probability 0.4. The four-channel input mix is 40% all,
20% fixed single and 40% arbitrary single. This is a fresh C08 recipe
run with the same step budget. CPU and CUDA preflight passed. Queue
the 21-condition slot evaluation and the CPU box analysis on completion.

The native-grid box evaluator verified 120 development studies against
the inventory and scored A03, B07, C08 and D01 through D04. D03 gave
57.142% raw macro box IoU. The training-only mask head and temporal
residual in tc_context.py are development prototypes. No context or
auxiliary training was launched. The CPU probe used the D02 encoder
and a single original left gluteus maximus mask from training case
s0000. Nine slices per plane passed projection and backward checks.
The CUDA-hidden full suite passed 260 tests.

## 2026-12-15 — E01–E04 adjacent context and mask supervision

Use clips-v100 on the v1.0.0 fixed split. All runs share D03 inputs,
seed 42, 117 labels, the same clip sampler, BF16, single-device AdamW,
EMA and 15 epochs of 2,000 optimizer steps. The configured batch size
is 24 clips, containing 192 actual images. Validation uses complete
ordered development stacks with a bounded input window.

| Run | Context | Auxiliary masks | GPU | Order |
|---|---|---|---|---|
| E01 | No | No | 0 | First |
| E02 | Yes | No | 1 | First |
| E03 | No | Yes | 0 | Second |
| E04 | Yes | Yes | 1 | Second |

Run scripts/tc_clip_queue.sh with device 0 or 1. Each lane checks
the training batch, optimizer, gradients and validation crop, verifies
both endpoint exports and checkpoints, then scores final 3D boxes.
Monitor val/map_macro and val/single_map_macro for the context arms.
The paired comparisons are E02 against E01, E03 against E01 and E04
against each single intervention.

The training-only mask cache completed for 1,624 studies. A separate
source comparison recovered all 165,432 foreground voxels of the left
gluteus maximus in s0000 in each orientation. The four CUDA checks
matched input SHA-256 on the first 192-slice training batch. Peak
allocated memory was about 5.43 GiB without the decoder and 7.74 GiB
with it in these optimizer checks. E01 and E02 launched at 05:08 EST
on separate A6000s. E03 and E04 are pending their respective devices.

All 264 tests in the final CUDA-hidden suite passed. Both active runs
logged finite losses and gradient norms to MLflow.

## 2026-12-15 — E interrupted and F01–F02 launched

At user request, stopped both clip queues and workers. E01 and E02
were interrupted during validation, with last complete validation
epochs 13 and 11 respectively. MLflow recorded FAILED on interrupt.
Checkpoints and exports were preserved. E03 and E04 never started.

Launched triplet-v100 via scripts/tc_triplet_queue.sh on the two
A6000s at 06:39 EST. F01 uses stacked channels on device 0. F02 uses
the nonlinear 3D stem on device 1. Both use the D03 ConvNeXt-Femto
recipe, curated v1.0.0, the same 192 independently sampled centers,
seed 42, BF16 and 30,000 optimizer steps. Validation includes both
triplet and independent predictions. Final EMA triplet predictions
feed the same three-plane box evaluation.

Both optimizer probes matched all 192 center IDs, targets, validity
and rendered center inputs against D03. The input hashes matched
across runs. Initial predictions matched the original classifier
exactly on the eight GPU probe cases. All three depth positions had
nonzero gradients. Peak allocations were 6.40 and 6.82 GiB.

## 2026-12-15 — Mixed sampler CPU rehearsal

Simulated 15 epochs with the E02 seed and 2,000 updates of 192 centers
per epoch on curated v1.0.0. Verified contiguous, within-study tiles
and per-plane per-stream exposure spread of at most one after each epoch.
A rendered batch contained 64 slices per plane. Mean distinct studies per
update in epoch 15 was 102.29 (previous E batches approximately 24).
All 9,119 usable scan endpoints were seen over the simulation, averaging
5.20 visits versus 5.14 for interiors at least 31 usable ranks from an
end. The previous E schedule missed 47.1% of endpoints. This measures
sampling only. No post-F training was launched.

## 2026-12-15 — F03 queued

Queued f03/triplet-v100 in tmux tc-f03 at 10:18 EST on GPU 1 after
tc-triplet-1 exits and the GPU is free. The command is
`bash scripts/tc_triplet_queue.sh 1 f03`. The existing triplet smoke
test precedes training. The CPU scheduler check resolved 20,000 steps
with a 1,000-step warmup. The box scorer expects F03 final EMA metadata
at step 20,000 and retains the step 30,000 check for the prior runs.

## 2026-12-15 — Triplet endpoints and order tests

F01 and F02 completed 30,000 updates and F03 completed 20,000 updates.
Final EMA internal three-plane AP was 95.365%, 95.299% and 95.250%.
The F01 and F02 controllers logged a shell error after training. All
three final and best exports, checkpoints, and threshold 0.5 box
summaries were verified. The F03 regression suite passed 274 tests.
No training was performed for this follow-up.

Evaluated the three F checkpoints and D03 on the 300-study frozen
RSNA development set using all four windows. Independent, ordered and
reversed predictions use identical centers and label order. The
internal replay across 120 studies matched the original intact-order
scores within 0.003 percentage points in each plane. Measured the
effect of reducing through-plane resolution on 163 thin acquisitions.
See the benchmark report (historical local report)
for results, confidence intervals, acquisition details and limitations.

## 2026-12-15 — F04–F06 launch

Started tc-robust-0 (F04) and tc-robust-1 (F05 then F06) at 13:44 EST
using scripts/tc_triplet_queue.sh with the robust argument. Both initial
runs passed the 192-center GPU optimizer smoke test with zero initial
logit deviation from the reference for isolated and triplet inputs.
The same smoke test precedes F06. Training uses BF16, one GPU per run,
2,000 updates per epoch, 10 epochs and 1,000 warmup steps. All 278
tests passed. Face-value progress-bar losses are per-batch only.

Queued tc-robust-external using scripts/tc_robust_external.sh behind both
training lanes. Require completed exports for all three runs. Use GPU 1
for both development shards sequentially when free, then score on CPU.
Compare against cached F03 results and use D03 as a replay check.
The report destination is reports/external/triplet-robust in the
project root. No new training data or changes to the dataset release.

## 2026-12-15 — G and H queues

F04–F06 completed their 20,000-step budgets and external scoring.
Final and best ordered AP occurred at epoch 10 for all three, with
95.169%, 94.417% and 94.358% internally. On RSNA development the
respective ordered scores were 95.519%, 94.565% and 94.490% versus
95.509% for F03. See the paired comparisons (historical local report).

Started tc-g-0 (G01 then G03) and tc-g-1 (G02) at 19:42 EST. Queued
tc-h-0 (H02) and tc-h-1 (H01) at 19:44 EST after the G jobs on each
respective GPU. Use scripts/tc_context_queue.sh with the GPU index and
g or h. The run IDs are sequence-v100 and auxiliary-v100. The two
lanes are independent. Each checks final and best exports and runs
box evaluation. External inference is outside this queue.

All three G optimizer probes had identical first-batch input hashes
and loss 0.0155534. Each matched the F01 isolated and triplet logits
exactly on the tested validation core. G01 preserved the complete
parent state after the step. Both H probes matched control inputs,
initialization and labels and retained 2,675 of 2,678 positive targets
after warping. All heads received gradients. These are pipeline checks.

## 2026-12-15 — G04 and G05 queued

At 22:30 EST queued G04 then G05 in tmux tc-fusion using
scripts/tc_fusion_queue.sh. Wait for tc-h-1 and an idle GPU 1. Preserve
the existing G03 to H02 lane on GPU 0. Each run uses sequence-v100,
5 epochs of 2,000 updates, and the usual final and best exports and
box evaluation. No RSNA inference queued.

Each full-batch GPU probe reproduced G03's first-batch hash and
0.0155534 initial loss. Before the first optimizer step, isolated and
ordered logits matched F01 exactly on a validation core. The tests
exercise nonzero gradients after moving the zero-initialized projection,
sensitivity to order, single-slice bypass and long-stack chunking.

## 2026-12-16 — G and H follow-up and scaling queue

G01–G05 and H01–H02 finished. Launched a post-training
sequence audit (historical local report) and paired
RSNA development evaluation (historical local report).
The latter covers 300 studies including 135 with axial interval above 1.5 mm.
No RSNA training or locked evaluation was requested or performed.

Queued I01 (Femto 320) followed by I02 (Tiny 256) on GPU 0 and I03
(Tiny 320) on GPU 1 at 04:38 EST behind evaluation. Use
`bash scripts/tc_scale_queue.sh 0` and `bash scripts/tc_scale_queue.sh 1`
in persistent sessions for the scale-v100 runs. Compare to F03 at 20,000
updates. The full 192-center checks matched the corresponding four-channel
center model exactly at initialization, verified gradients to both neighbors
and ran one optimizer update and validation. Peak allocations were 10.0,
15.9 and 24.7 GiB respectively. Focused tests passed (12), then the full
CPU suite passed (287). No trained I-series outcomes are implied by these checks.

The G-series audit found nonzero gradients in all four temporal heads.
Shuffling the sequence of intact triplet features barely affected ranking.
G01 and G03 gained under 0.001 AP points over bypass. G04 and G05
lost 0.019 and 0.008 points. Continue with the triplet control.

Full 1.5 mm XYZ resampling followed by interpolation of logits back to
379,221 native centers gave 95.865% for F01 and 95.874% for H02. F01's
paired gain over native was 0.250 points (95% interval +0.220 to +0.293).
On the 135 coarser studies, the gain was 0.123 points (+0.081 to +0.168)
for 96 common labels. Use the full grid for subsequent ordered-series
comparisons with reliable spacing and retain a native control. All 13
studies above 5 mm were ICH and only three labels had ten positive cases.
This is a development recommendation subject to teacher bias.

The external single-window pass initially reused two C-series console
log names. Moved the new streams to rsna-iso-window logs and regenerated
the original 18 printed metric lines per lane in recorded run order from
the unchanged C05–C08 window_metrics.json files. The earlier raw console
streams are no longer available.

H01 beat D03 by 0.127 points with soft tissue alone and 0.094 with
lung alone on native RSNA. H02 gained 0.048 and 0.026 respectively
over F01, both intervals including zero. I01 and I03 launched on
GPUs 0 and 1 respectively after their evaluation lanes. I02 follows I01.

## 2026-12-16 — Completed I01–I03 and extension checks

All ten-epoch runs finished and exported both checkpoints, predictions
and box reports. Final validation metrics in percent follow.

| Run | Ordered AP | Isolated AP | Raw box IoU |
|---|---:|---:|---:|
| F03 | 95.250 | 94.433 | 65.835 |
| I01 | 95.509 | 94.619 | 67.036 |
| I02 | 95.758 | 95.006 | 67.798 |
| I03 | 96.022 | 95.278 | 69.035 |

I02 and I03 peaked on ordered AP at epoch 8. Validation BCE rose after
epochs 4 and 5 respectively. Use final EMA to match the previous grid.
Launched external scoring with rsna_scale.py and rsna_scale_score.py.
The first worker verified F03's native predictions against its earlier
cache and checked GPU rendering against CPU at both image sizes.
The first compilation attempt failed on the Triton import. A temporary
setuptools overlay restored the earlier benchmark environment without
changing the training lockfile. See the timings (historical local report).
The extension passed 15 focused and 288 full CPU tests.

All 15 precision and model pairs passed eager versus compiled probability
checks. For 1,857 views the best median times were 324 ms published,
342 ms F01, 472 ms I01, 771 ms I02 and 1,125 ms I03. None met the
1.5× speed target. See methods and timings (historical local report).

The full-batch GPU checks for I04, I05 and I06 peaked at 35.4, 37.8
and 27.6 GiB of allocated device memory. I06 matched I03 inputs and
initial classification logits and preserved 2,678 of 2,678 positive
center labels in the checked batch. At 12:14 EST queued
`bash scripts/tc_scale_queue.sh 0 extend` (I04 then I06) and
`bash scripts/tc_scale_queue.sh 1 extend` (I05) in tc-extend-0 and
tc-extend-1 behind the two RSNA inference workers. The CPU study
bootstrap can overlap training. Save results under scale-v100.

The first I04 and I05 attempts were killed during severe host memory
pressure while both CPU evaluations ran. Neither produced a checkpoint.
The first-attempt directories and console logs were preserved. Marked
both terminated MLflow runs KILLED. Reduced loader workers from eight
to four for I04–I06 and required the extension queue to wait for the
bootstrap process. Restarted I04 and I05 from their original seeds at
12:32 EST. The matched batch size, model, optimizer and epoch budget
are unchanged. The revised configurations passed 15 focused and 288
full CPU tests. I06 remains scheduled after I04.

The external evaluation (historical local report)
finished on 300 RSNA development studies. I03 scored 96.390% native,
95.560% isolated and 96.711% at 1.5 mm with prediction interpolation
back to the original centers. The 0.847-point gain over resampled F01
includes 0.396 points from two low-support kidney cyst labels. The
114 other labels gained 0.459 points on average. All 27 new per-plane
scores matched an independent scikit-learn computation.

## 2026-12-16 — I04–I06 external evaluation and speed queue

The restarted I04 and I05 runs completed, with final ordered AP of
96.143% and 96.267%, isolated AP of 95.359% and 95.505%, and raw
box IoU of 69.88% and 70.34%. I06 was training on GPU 0 at launch.

Queued the historical extension queue at 19:49 EST
in tmux tc-scale-eval on GPU 1. Process I04, I05 and I06 sequentially,
checking each training-complete marker. For each final EMA run the
300-study development evaluation, the same 1,857-view warm and eager
FP32, FP16 and BF16 benchmark, then the paired study bootstrap against
F01 and I03. Use the training directory as working directory. The queue
log is experiments/scale-eval.log. Timing JSON files go to
reports/scale/extension and per-model tables to reports/external/scale/extension.
The first ten I04 studies passed native shape and finiteness checks.
The chunked bootstrap matched the original calculation in an axial brain
smoke check. Full outcomes are pending.

## 2026-12-17 — I07–I08 launched and J01–J02 queued

Launched I07 (Small 320 with auxiliary masks) and I08 (Tiny 384 with
auxiliary masks) at 04:34 EST on GPUs 0 and 1 in tc-teacher-0 and
tc-teacher-1 using scripts/tc_scale_queue.sh with the teachers option.
Full 192-center checks matched the respective controls at initialization,
preserved 2,678 and 2,677 of 2,678 positives and peaked at 40.68 and
39.64 GiB respectively. The existing validity rule excludes an erased
positive from auxiliary loss. Both jobs passed MLflow preflight and
began optimizer steps.

Queued scripts/tc_distill_queue.sh in tc-distill at 04:37 EST. It waits
for the two training sessions including checkpoint export and box scoring.
It selects one teacher and runs the two students on separate GPUs under
distill-v100. Each lane checks a full GPU batch with the selected checkpoint
before training and scores raw and postprocessed boxes after export.
The CPU probe loaded I05 for J01 and I06 for J02, ran an actual sampled
batch, optimizer update and isolated and ordered predictions, and verified
student gradients, frozen teacher parameters and unchanged checkpoint keys.
The probes do not select the final teacher. Selection and training are
pending. See the distillation decision for the loss and selection rules.

The focused set passed 11 tests and the full CPU suite passed 292 with
16 warnings. Lint, formatting and whitespace checks passed. The training
CLI accepted the teacher JSON override. Both GPU runs were still in
their first training epoch at verification.

## 2026-12-18 — K01–K03 MobileNet students

| Run | Backbone | Side | Schedule |
|---|---|---:|---|
| K01 | MobileNetV4-Conv-Small | 192 | GPU 0 first |
| K02 | MobileNetV4-Conv-Small | 256 | GPU 0 after K01 |
| K03 | MobileNetV3-Large | 256 | GPU 1 first |

Use mobile-v100 and the v1.0.0 split. All use the pinned I07 teacher,
four windows, three slices, center segmentation, seed 42, BF16, AdamW,
1,000 warmup updates and 20,000 total updates. Each sampled batch has
64 centers per plane. Compare final EMA at 20,000 updates on all 79,690
development views, scoring isolated slices as well as ordered triplets.
The queue verifies checkpoint and prediction exports and runs the
development box evaluation after training.

All three 192-center CUDA probes passed forward, backward, optimizer and
single-slice inference checks. The selected teacher remained frozen.
Eleven focused tests passed. Started tc-mobile-0 and tc-mobile-1 at
05:00 EST. The early probes are implementation checks only.

All 295 CPU tests passed with 16 warnings. K01 and K03 entered epoch one
and MLflow reported both as running. K02 remains queued behind K01.

All three runs finished on December 18 by 10:14 EST with final EMA
exports and box scoring. Final epoch was best for ordered macro AP in
each run. Scores below are percentages on development, using raw boxes
at threshold 0.5. The first two AP columns include all 117 labels.

| Run | Series | Isolated | Series 116 | Isolated 116 | Box IoU |
|---|---:|---:|---:|---:|---:|
| K01 | 93.577 | 92.452 | 94.311 | 93.181 | 58.43 |
| K02 | 94.007 | 93.008 | 94.750 | 93.745 | 59.93 |
| K03 | 94.517 | 93.727 | 95.250 | 94.450 | 62.11 |

K01 remains the speed candidate from synthetic timing. K03 leads these
students but trails J02 by 0.61 points on series and 3.32 points on
box IoU. External agreement and trained inference speed are pending.

## 2026-12-18 — L01 and L02

L01 (Atto 192) and L02 (Atto 224) use mobile-v100, seed 42, batch 192,
10 epochs and the K-series recipe. The frozen teacher is I07. Both
passed real full-batch CUDA gradient and isolated prediction checks.
The focused CPU suite passed 13 tests and the full suite passed 297
with 16 warnings. L02 started on GPU 1 in tc-atto-1. L01 is queued in
tc-atto-0 behind trained MobileNet timing and external evaluation.
Validation exports and box scoring follow each successful run.

Trained K-series timing and RSNA scoring completed successfully on
December 18. All 300 development studies were scored in each mode and
all 1,857-view latency probes passed numerical checks. TensorRT and
TorchInductor times below are warm FP16 medians in milliseconds on the
same A6000, with one fixed CT. AP percentages measure agreement with
116 shared pseudo-labels. The locked cohort was not used.

| Run | TensorRT | Compiled | Native | Single | 1.5 mm |
|---|---:|---:|---:|---:|---:|
| Published | 223.9 | 299.0 | 93.03 | 92.60 | 93.74 |
| K01 | 133.6 | 146.7 | 93.70 | 92.61 | 93.94 |
| K02 | 184.5 | 209.8 | 94.14 | 93.02 | 94.41 |
| K03 | 260.0 | 316.3 | 94.53 | 93.64 | 94.90 |

K01 clears the speed and internal AP goals with little change in
external isolated-slice AP. K03 is the current MobileNet Balanced
candidate. L01 began training after scoring. L02 entered epoch two.

L01 and L02 both finished all 20,000 updates and exported predictions.
The final epoch gave the highest internal ordered macro AP in both.
L01 scored 94.773% ordered, 93.846% isolated, 63.62% raw box IoU.
L02 scored 95.019% ordered, 94.110% isolated, 64.69% raw box IoU.

## 2026-12-18 — L03 and L04 matched mask ablations

Both 256 students passed a real 192-center CUDA training step with the
selected teacher checkpoint. Seventeen focused tests passed, including
checks against J02 and J01. Launched L04 (Femto) in tc-matched-1.
Queued L03 (Atto) in tc-matched-0 behind RSNA evaluation and GPU 0
timings for L01 and L02. Both use mobile-v100, BF16 and seed 42.

All 301 CPU tests passed with 16 warnings. RSNA development and the
A6000 level comparison completed. L01 and L02 achieved 95.04 and
95.33 native AP, 94.05 and 94.39 isolated AP, and 95.29 and 95.55
isotropic AP on 116 shared labels. TensorRT level 5 reduced warmed
series medians from 219.1 to 196.8 ms for L01 and 273.0 to 239.3 ms
for L02. The published reference stayed at 224.0 ms. L03 started
after timing and L04 finished its first epoch. Both were still training.

L03 and L04 completed all ten epochs. Final and best EMA coincided at
20,000 steps. Ordered / isolated 117-label development AP and raw box
IoU in percent were 95.217 / 94.331 / 65.51 for L03 and 95.421 /
94.587 / 66.58 for L04. On all 300 RSNA development studies, L03 vs
J02 gained 0.038 native, 0.068 isolated and 0.034 isotropic AP points.
L04 vs J01 gained 0.068, 0.034 and 0.072 respectively. These are
116-label pseudo-mask agreement comparisons. Three of six paired
95% intervals included zero. No locked cases were scored.

## 2026-12-19 — v2 release evaluation

I07, K01 and L02 were frozen at final EMA, step 20,000. The development-only classification cutoffs were 0.4, 0.4 and 0.3 respectively, and box thresholds were all 0.4. Recomputed ordered macro AP agreed with the original development exports within 0.001 percentage points. The 80-study reserve gave 96.15%, 93.24% and 94.91% on 116 labels. The 109-study official test gave 96.80%, 94.19% and 95.35% on 117 labels. The corresponding unpadded mean box IoUs were 72.96%, 60.41% and 66.74%. See [aggregate results](results/internal.csv) and [the frozen protocol](EVALUATION.md). Inference times during concurrent reference generation are unsuitable for speed comparisons.

## 2026-12-20 — Locked RSNA results

All 200 reference masks and nine evaluations completed. See the [combined table](results/evaluation.csv). Native / isolated / isotropic AP percentages were 94.00 / 92.92 / 94.29 for Fast, 95.43 / 94.57 / 95.68 for Balanced and 96.66 / 95.85 / 96.92 for Large. These are teacher agreement estimates over 116 labels. No operating points were adjusted.
