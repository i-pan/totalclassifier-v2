<!-- skpv2-project-documentation: decision-log -->

# Project Decision Log

This file records detailed, project-specific decisions and analysis. Each
material decision should capture its context, evidence, alternatives,
tradeoffs, conclusion, and consequences.

> **This file is not `DECISIONS.md`.**
>
> The repository-root [`DECISIONS.md`](../DECISIONS.md) records decisions about
> developing and maintaining the reusable **SKPv2 template/framework**.
> `docs/DECISION_LOG.md` records decisions about the **experiment or product
> being built from that template**. Do not put modeling, dataset, evaluation, or
> release decisions for the current project into the template decision history.

This document is complementary to
[EXPERIMENT_HISTORY.md](EXPERIMENT_HISTORY.md), and intentional overlap is
expected:

- **Experiment History** is primarily an experiment tracker: what ran, how it
  was configured, what happened, and whether it was retained.
- **Decision Log** provides the more detailed reasoning and analysis: why the
  experiment was run, how evidence was interpreted, which alternatives were
  considered, and what the result changes downstream.

An important experiment will often have a concise row or section in Experiment
History and a fuller entry here.

## Decision-entry template

### YYYY-MM-DD: Decision title

#### Context

What problem or uncertainty prompted the decision?

#### Evidence

What measurements, qualitative review, failure analysis, or external references
informed it? Clearly distinguish preliminary, cross-validation, holdout, and
external-test evidence.

#### Alternatives considered

What other viable options were considered, and what were their tradeoffs?

#### Decision

What was selected, rejected, deferred, or left conditional?

#### Consequences and follow-up

What changes in the training, evaluation, inference, documentation, or release
contract? What still needs to be tested?


## 2026-12-13 · First TotalClassifier experiments

Use only TotalSegmentator CT v3.0.0 for supervised training. The frozen local
v1.0.0 release fingerprint is
`17aa50b1084eb0ff43555a37df2308f0bb254c88b710964ff78e368a03de2d52`.
The reader and storage utilities in `src/skp/tc` are a local snapshot. The
release fixes native slice order, projection targets, exclusions and validity
bits. The 1,624 training studies supply segmentation-derived slice presence.
Skip unusable slices, ignore uncertain label pairs in BCE and replace the
corrupt row with air on orthogonal views. Use the 120 development studies
only for model selection. Leave 80 reserve, 109 official test and six held
studies out. Development raw and modeled labels match exactly, all valid.

A00 loads the published checkpoint at revision
`7c00963bf5d7a5d290f150862689e2e6c6b83e98` strictly and maps by label name.
S1 and L6 cannot be equated. Report 116 common labels for cross-version
comparisons and 117 for candidate selection. For each plane pool slices
across studies, compute per-class AP, then average classes and weight planes
equally. In subgroups exclude classes without both outcomes and record support.
A00 uses training-only orientation checks, reverses image columns and reverses
nonaxial sequences for the recurrent layer, restoring the input IDs afterward.
It batches the encoder at 128 and uses identical features for length-one and
full sequence GRU passes. It is a local reconstruction. Captured timings omit
cache reads and have no controlled warmup, so the speed gate is still open.

Only 64 development scans lack an exact v2.0.1 image match. This flag does
not establish independent patients or prove exposure of matched scans.
Report this subset and the long-scan strata separately. Eight long studies
meet the one-meter and brain, heart, liver and femur coverage criteria. Four
studies exceed 1,024 axial slices. Their estimates are exploratory.

A01 and A02 isolate window augmentation. Both use matched seeded plane
permutations, spatial draws and identical broad validation preprocessing.
Vary the window via a separate RNG in A01. The initial independent-slice
models measure whether this tradeoff helps before adding temporal context
or an auxiliary pixel loss. A00 soft and broad paths change geometry and
quantization as well as windowing. Separate these factors before attributing
the long-study deficit to intensity or shape. In particular measure whether
preserving aspect ratio at 256 pixels leaves enough horizontal resolution on
sagittal and coronal images. Retain single-slice evaluation for all future
sequence models. Require a 1 percentage point gain in macro AP and 1.5×
single-GPU complete-series speedup with robustness checks before replacement.

### Long-study geometry check

Changing fit to stretch in A00 raised series macro AP by 10.22 points with
the broad window and 8.77 with the soft window. At fixed geometry, changing
broad to soft raised it by 3.99 and 2.54 points respectively. The effect
concentrates in the two nonaxial planes. This could reflect the published
model's training distribution, available transverse pixels, or both. Keep
A01/A02 paired and fixed. Prioritize a matched training comparison with
stretch or rectangular inputs before selecting the geometry for the sequence
model. Continue to measure single-slice and complete-series performance.

## 2026-12-13 · Acquisition geometry and resolution

Keep the v1.0.0 release, all 117 labels and seeded A01 independent-slice
recipe unchanged. Physical acquisition is simulated before windowing.
Profiles use a separate RNG keyed by seed, epoch, draw and index. Draw
40% unchanged, 15% thin/overlapping, 20% routine, 20% thick and 5% extreme.
See `src/skp/tc/acquisition.py` for the exact joint distribution. The ratio
of interval to pixel spacing is capped at 16 for training. The extreme
development scenario deliberately extends to 20. No spacing is passed to
the model. Uniform scaling of an axial image disappears under fit, so A04
perturbs apparent aspect only in nonaxial planes. A03 fills the square before
rotation and zoom. Validation uses each run's inference resize.

A05 and A06 average HU across a centered slab using fractional overlap with
1.5 mm voxels. Axial edges renormalize the available weights and omit corrupt
frames. Reformat filtering uses replicated boundaries and the release's
air replacement for corrupted rows. A05 resamples through-plane rows then
restores the original extent. A06 resizes to simulated native pixel counts.
Independent slices keep their original centers, validity bits and targets,
including at organ boundaries where slab supervision may be ambiguous.
Every scenario preserves the native ID list for paired comparisons. These
are appearance tests. They cannot create genuine submillimeter anatomy,
reconstruct scanner physics or test sequence stride. The recorded source
thickness may already have blurred some cases.

### Predeclared A06 selection

Rank A03 and A04 by the equal-weighted mean of 117-label plane-balanced
development AP across clean, thin, routine, thick, head and extreme arrays.
Take the winner's inference resize (stretch on a tie). This compares training
recipes, so it cannot isolate a causal effect of resizing alone. Apply it
to both A06 training and validation. The head profile means 0.45 mm pixels
and a 5 mm interval and thickness applied to all dev anatomy. Its paired
control restores the physical aspect ratio of the same samples using known
spacing. Stretch ignores aspect correction by construction. Exclude this
control from selection. Locked partitions remain unused.

## 2026-12-13 · External development interpretation

Retain A03 as the reference pending adjudication. A06's head CT advantage
shrinks from 6.18 points to 0.98 when restricted to the six labels present
in at least ten head CT studies. Review cervical boundaries and CTA
disagreements before selecting acquisition augmentation. Both networks
stretch inputs, so extra interpolation measures only one aspect of spacing
robustness. Teacher agreement cannot resolve the injured spleen discrepancy.
No locked evaluation or release decision was made.

## 2026-12-13 · Acquisition dose and sagittal context

Compare no simulated acquisition, full combined simulation (60%), half
dose (30%) and half dose on reformats only. Use a separate deterministic
gate to subsample A06 draws without changing their profiles, sampler or
window seeds. Seeds 42 and 137 provide matched comparisons. A03 and A06
supply the first seed controls. Keep the original 15 epochs, 2,000 steps
per epoch, stretch, EMA and random windows. These choices isolate dose
and the contribution of axial simulation. Compare native development
predictions at the final step. The external development set informs
hypotheses and contains teacher errors. Keep the locked set sealed.

Compare complete-series position and local smoothing on stored logits.
The 32 left/right pairs have a large sagittal deficit. Test a fixed
center and a predicted cord center using native order. Keep independent
slice predictions for incomplete or unordered inputs. Neither procedure
requires training on external CT data. Explicitly stress reversed order
and unilateral truncation before recommending use. No hardware, storage
or dependency settings changed.

## 2026-12-14 · Post-ablation recommendation

Retain A03 for independent slices. Half dose leads native RSNA by 0.057
points on average with a paired interval crossing zero. Keep it as a
candidate. Prioritize verified-direction position context for complete
sagittal stacks. Incorrect direction dropped A03 sagittal AP to 64.69%.
Unknown orientation should retain independent outputs. See the linked
ablation report in Experiment History for subgroup and window sensitivity.

## 2026-12-14 · Backbone screen

Compare B01–B08 to the seed-42 A03 control. Keep the baseline broad
validation window, training window distribution, native single slices,
stretch, 117 targets, v1.0.0 split, equal plane sampling, optimizer,
30,000 steps, 192 images per step and EMA. Use pretrained timm weights
with specific tags. Pretraining recipes differ, so compare candidate
packages and avoid attributing small differences purely to architecture.
Use a common last-map mean and linear head. EfficientViT-M3 needs an
explicit 256 input and has a 4 by 4 final feature map. EfficientViT-B0
requires the native pooling constructor defaults before timm extracts
features. Pass the backbone constructor overrides only in the B configs.
A configs retain their previous construction.

Pick speed candidates using 256 single-channel inference and include
ConvNeXt-Atto and Femto for single-image speed and accuracy comparisons.
The hybrid MaxViT, MaxxViT and CoAtNet group was materially slower than
A03 at batch 128. Timing throughput on RTX A6000 does not establish
accuracy or the ranking on T4. Compile inference only. Triton 3.2 needs
setuptools, supplied by a temporary uv overlay with --no-sync for the
benchmark. Keep the training dependencies, caches and storage unchanged.

## 2026-12-14 — Matched resolution, window and pooling screen

Keep A03, B01, B03 and B07. A03 leads internal clean AP, B03 had the
fastest compiled series inference of these four, and B01 and B07 are
close on validation with different speed and capacity. Carry each control
through the same three changes separately. This estimates each change
relative to its own parent at seed 42. It cannot identify interactions
or estimate seed variance.

Test 192 square to reduce spatial work, with particular attention to
small structures. Test concatenated average and max pooling to see
whether small focal features help despite a larger linear head. For
multiple inputs use broad HU clipping (level 250, width 2500), soft
tissue (50, 400), lung (-600, 1500) and bone (400, 1800). This retains
the original broad intensity range. Deliberately preserve single-window
use by sampling all four on 40% of draws, a uniformly chosen fixed
window in its slot on 40%, and the original window augmentation in
slot zero on 20%. Missing channels are 0.5 before normalization and zero
afterwards. Geometry and noise use the same draws across present slots.
The multi-window arm changes both the input representation and the
distribution of training windows. Its result measures that combined policy.

Evaluate on the internal development split at the same step. Check
single-window degradation explicitly before selecting a multi-window
model. Compare throughput including preprocessing on complete CTs before
claiming a speed improvement. Treat RSNA development scores as exploratory
teacher agreement. Keep locked data out of model selection.

## 2026-12-14 — Single-window slot dependence

On the generic brain window C08 scored 92.838% versus 93.445% for
B07. Compare slot assignment separately from the probability of using
the original stochastic window policy. D01 and D02 isolate whether
permuting a complete input helps beyond shuffling single inputs.
D03 and D04 increase arbitrary draws from 20% to 40% while preserving
the overall 60% single-window rate. Arbitrary draws still use the
existing mixture of standard, jittered and random windows. They do
not specifically oversample brain windows.

Reuse C08's selection stream and draw slots from an independent stream
so corresponding images retain their augmentation and window choices
within each probability setting. Validate in canonical order. Evaluate
the final EMA in all four slots for each of broad, soft, lung, bone
and brain. Report mean and worst slot per window as well as canonical
four-window and generic slot-zero results. Slot invariance is useful
only if absolute AP holds up.

## 2026-12-14 — D05, 3D localization and adjacent slices

D05 combines D02's full shuffle with D04's 40% arbitrary exposure.
Compare against D02 for the change in window mixture and D04 for the
change in complete-input order. Use the same holdout and final EMA
step as the other D runs.

For boxes, keep all raw positive extents at probability 0.50. Report
macro IoU with present misses scored zero, recall at IoU 0.50 and false
boxes on absent structures. Filtering isolated slices and averaging
neighboring logits each increased mean IoU on seven development runs
while increasing misses. Keep both as separate baselines.

The next controlled comparison should use matched clips in four arms
with neither head, only temporal context, only auxiliary masks and both.
Use identical clip draws and shared geometry across each clip and its
targets. Include singleton examples and vary ordered clip lengths.
Measure independent-slice and ordered-stack AP, localization, and
whole-study latency. Do not select the new baseline solely on slice AP.

The experimental temporal residual uses dilations 1, 2, 4 and a seven
slice halo per side. It starts at zero and bypasses singletons. Keep
clips unpadded and separate across studies and planes. Cache pooled
features so chunk overlap does not require repeating the backbone.
The training-only auxiliary head fuses four scales at stride four.
Use independent sigmoid targets for overlapping labels and apply the
validity mask per slice and class. A full training reader must still
implement aligned masks and shared augmentation. Test peak memory with
all slices supervised before choosing a training clip budget.

## 2026-12-15 — Controlled clip training

Use D03's ConvNeXt-Femto recipe and the same ImageNet initialization for
all four arms. D03 is the reference for changing the sampler. E01 is the
matched clip control for causal comparisons. Use the primary equal-plane
macro AP at step 30,000, with separate single-slice AP and 3D box scores.
Do not use external or held-out studies for training or selection here.

Per update, draw eight contiguous clips in each plane with lengths
1, 1, 1, 1, 4, 8, 16, 32. This maintains 192 slices per optimizer step,
including 12 singletons, with fewer distinct scans than D03. Map each
permuted plane index to a valid start rank for the selected length.
Each clip stays in one study and avoids skipped slices. Reuse the same
channel plan, window, geometry and intensity draws within a clip. Noise
realizations vary by slice. No image padding or cross-study context.
Validation chunks emit at most 128 core slices with up to seven neighboring
inputs on either side. Each native dev ID is scored once. The temporal
branch applies a zero-initialized residual with a 15-slice receptive
field. Equal independent and context BCE weights keep direct pressure
on single-slice outputs. Singletons bypass the temporal correction.

Pack only training mask data under SKP_GENERATED_DATA_DIR in tc_masks_v1.
Verify compressed source hashes for nonempty masks and use value 1 as
foreground. Check every valid training target against its projection.
Use parallel uint8 layers for overlapping labels. LZ4 frames use the
same RAS orientation as HU frames. Cache creation uses scripts/tc_pack.py
and scripts/tc_pack.cpp with libdeflate. Never substitute a different
release for the pinned source or reuse this cache after a release change.

Apply each affine by nearest neighbor to all mask layers at 256 square.
Pool each label by any foreground in its 4 by 4 cell, allowing several
classes per cell. Distinct voxels may become indistinguishable at this
resolution. Every valid training slice receives auxiliary supervision
in E03 and E04. Use an initial 0.25 loss weight and positive BCE weight
10 to compensate for sparse foreground. The decoder stays out of
validation and inference. Checkpoints contain the auxiliary weights.

The initial augmented batch retained 4,029 of 4,031 valid positive
slice–label masks. Skip auxiliary supervision when rasterization
disagrees with slice presence, preserving the original classification
validity. Otherwise a lost tiny target would teach false background.
Optional heads initialize in isolated RNG scopes to keep shared
initialization and dropout streams matched across arms.

## 2026-12-15 — Independently sampled centers with native neighbors

D03 used four window slots from one slice. The E sampler produced
23.8 distinct studies per 192 images on average in epoch one, compared
with 179.5 for independent sampling. Restore the D03 plane permutations
and center-only labels. Follow ICH's slice-major triplets and PE's rule
of constructing neighbors on the native stack before sampling centers.
Fetch one immediate neighbor per side, never crossing a gap, study or
plane. Replicate the center on a missing side. Train with the center
repeated in both neighboring slots on 25% of examples. This choice
retains standalone inputs. Test independent and triplet AP separately.
Keep D03's 40% all windows, 20% single fixed, 40% arbitrary policy.
Shared geometry and window choices keep the triplet aligned. Draw
independent noise for each real neighboring slice.

F01 flattens three groups of four slots into a 12-channel Conv2d.
The reference depth-collapsing Conv3d is equivalent under a weight
permutation, including input gradients. F02 instead applies a shared
spatial Conv3d with depth one, GELU and a three-slice learned projection
added to the center features. Both arms preserve the pretrained
four-channel center stem at initialization and start the neighbor
contribution at zero. The control is D03's ImageNet initialization and
training recipe. Neither arm loads a trained D03 checkpoint.

For stack inference, call skp.tc.triplet.stack_logits with one ordered
contiguous stack of shape [T,4,H,W]. The two-slice case uses AAB then
ABB, even when inference chunks contain one center. Direct model.predict
on a 4D batch treats each sample independently. A missing window remains
0.5 before normalization. No test of native thick-slice generalization
is implied by the internal 1.5 mm setup.

## 2026-12-15 — Proposed context and mask comparisons after F

Hold launches for final F01/F02 EMA evaluation. Use D03 as the reference.
Consider a triplet parent only with improved series AP, preserved isolated
performance and acceptable full-series throughput. Compare all sequence
arms from the same trained encoder and classifier, with fresh optimizers.
Verify that initial logits match the parent before training.

- Freeze encoder and classifier in eval mode and fit only the zero-initialized
  residual head (zero output projection, peak LR 1e-4). Length one bypasses
  the head. The unchanged parent provides the frozen control. Cache detached
  clip features or skip independent draws with no gradients in this arm.
- Unfreeze the encoder at peak LR 1e-5, keeping the classifier fixed. Compare
  context on and off with identical batches, augmentation, LR schedules and
  budgets. Retain the direct independent classification loss alongside the
  contextual objective. Proposed budget is five epochs of 2,000 updates,
  scaling both LR schedules proportionally through warmup and decay.
- Use mixed_sampling on a single GPU. Each plane contributes 32 independent
  centers and 32 frames from randomized tiles with nominal widths 8, 16 and
  32. Keep short ends. Each stream visits each usable slice once per full
  pass within its plane. Epochs may end mid-pass. Two streams can overlap.
  Equal inclusion does not guarantee equal available context at boundaries.
  Triplet adaptation must repeat the center for independent samples and
  respect true study boundaries and missing slices for neighbors.
- Separately add training-only 117-label stride-four mask supervision to
  D03, then optionally to F01 with stacked neighbors. Reproduce each original
  initialization, center sampler, schedule and window policy. Supervise every
  labeled center using aligned valid masks, starting with auxiliary weight
  0.25. Keep neighbor dropout in F01. Omit sequence heads in both comparisons.

Report final EMA macro AP over all three equally weighted planes, per-plane
AP and paired study bootstrap uncertainty. Evaluate true isolated slices
(repeat center for triplets), two slices, short clips and complete studies.
For triplets also evaluate neighbors alone with the sequence head bypassed.
Provisional screen for isolated performance is at most 0.10 percentage point
loss versus D03 overall, with per-plane review. Check common and unknown
windows, thickness and spacing stress, box IoU and end-to-end GPU speed.
Keep external pseudo-label checks separate from internal selection.

## 2026-12-15 — Short F01 schedule

F03 changes only the epoch budget and proportional warmup of F01.
Use 10 epochs of 2,000 optimizer updates with 1,000 warmup steps, then
cosine decay to the original minimum LR. This reduces sampled centers
and optimizer updates by one third. Compare final EMA at F03 epoch 10
against F01 epoch 15. F01 epoch 10 provides a matched-update comparison
at a different LR phase. Check isolated and triplet AP and box overlap
before adopting the shorter recipe. External validation remains separate.

## 2026-12-15 — Acquisition and reversal on top of F03

Use a matched two-by-two comparison. F03 is native and ordered, F04
varies the acquisition, F05 swaps the outer views with 50% probability
and F06 applies both. Keep F03's 25% independent neighbor dropout, seed,
center permutations, windows and schedule. Use separate deterministic
draws for acquisition, restoration and reversal. Reverse the fully
rendered triplet to preserve the exact center and neighbor noise.

For F04/F06 leave 40% native. Simulate contiguous 2–3 mm on 25% and
4–5 mm on 20%. On 10% use 3–5 mm slabs spaced at 50–85% of thickness.
On 5% use 3–5 mm spacing with 1.5 mm to 85% of interval thickness.
Axial views integrate HU by fractional overlap with the 1.5 mm grid.
Never read through a gap. Repeat the center for unavailable neighbors.
Keep native center targets and validity even when part of an adjacent
structure enters the slab. This may introduce boundary label noise.

For reformats blur vertically with the thickness kernel and downsample
at the selected interval. Restore the height by interpolation half the
time. Neighbor separation along x or y uses a 0.4–1.0 mm draw via
linear interpolation. This cannot recover fine detail from 1.5 mm
data. The simulation approximates resolution and partial volume only.

Use ordered validation AP for checkpoint selection and log both
repeated-center and reversed AP on each validation. Evaluate final EMA
on the frozen RSNA development cohort, with paired comparisons against
F03. Keep the locked cohort untouched. Reversal is a stress test. The
canonical RAS direction remains the intended input convention.

## 2026-12-15 — F01 continuation and independent auxiliary supervision

The 10-epoch robustness screen favored keeping ordered triplets and
the original training augmentation. For the G experiments use the
15-epoch F01 final EMA at step 30,000 as G00. Check the SHA-256 digest,
release, target order and endpoint before strict loading. Start a fresh
optimizer. Preserve F01's classifier and disable classifier dropout.
G01 freezes the backbone in evaluation mode and fits only the residual
sequence head. G02 updates only the encoder as a matched continuation
control. G03 updates encoder and head together with equal weights for
the pre-context and corrected classification losses. The target of the
direct loss is the same center label. For a singleton its input contains
only repeated copies of the center. For a clip the direct logits also
have the immediate neighbors available.

Use 500 warmup updates and cosine decay over 10,000 updates. Start at
2% of each peak LR and finish at 0.2%. The backbone peaks at 1e-5 and
the context head at 1e-4. Each batch uses 96 independent centers and 96
frames from the coverage sampler's ordered stream. All three arms keep
the identical input schedule, including the singleton examples that
provide no gradient in G01. Triplets at clip boundaries read one extra
native frame per available side, stopping at gaps. Each 128-center
validation core has a temporal radius of seven plus one extra frame for
the stem. Validate sequence, triplet-only and repeated-center predictions
on the same 79,690 centers. G02 has identical primary and triplet logits.

H01 and H02 use the 15-epoch D03 and F01 training recipes respectively
with ImageNet initialization. Keep the original independent-center
sampler and F01's 25% neighbor dropout. Add the lightweight multiscale
117-channel stride-four mask head for training only. Use all labeled
centers, aligned overlapping masks, positive weight 10 and auxiliary
loss coefficient 0.25. Exclude inconsistent warped masks from mask loss.
The classification targets remain unchanged. Neither H arm uses a
sequence head. H02 also reports isolated-slice AP.

## 2026-12-15 — Bidirectional GRU and Transformer feature fusion

G04 and G05 use G03's final F01 EMA initialization, mixed sampling,
direct loss, frozen classifier, encoder LR 1e-5 and context LR 1e-4.
Both modulate the 384 pooled features before classification. A
zero-initialized projection supplies an additive shift and a bounded
multiplicative change to each feature. Length one bypasses fusion.

G04 uses one bidirectional GRU with 96 hidden units per direction.
G05 uses two pre-normalized Transformer encoder layers with width 128,
four heads, feed-forward width 256, GELU and centered sinusoidal
positions. Positions measure relative slice order within the window
without requiring scan length or spacing. Context computation is FP32
within the BF16 recipe. The heads share a 128-wide input projection.

For longer inputs average feature changes over windows of up to 32
slices spaced 16 centers apart. Each 128-center validation core includes
16 context centers on each available side plus the triplet stem halo.
Tests match whole-stack execution and chunked execution for aligned
cores including the final incomplete window. This limits context to
the training range. A gain over G03 may involve both the architecture
and fusion method. Directly compare G04 and G05 to isolate head choice.

## 2026-12-16 — Native-grid evaluation and F01 scaling

Preserve all native RSNA development labels. Compare native inference, the
existing thin-only axial policy, axial resampling extended to coarse series,
and 1.5 mm resampling along all three acquisition axes. Interpolate logits
back to original slice centers before scoring. Retain native shear and
report results without sheared studies separately. Also compare H01 to D03
and H02 to F01 on soft-tissue and lung windows. Pseudo-labels are for
development evaluation only. Keep the locked partition closed.

For G01–G05 check historical gradient norms and learning rates. Use matched
backward probes at the final EMA for module gradients. Keep triplet order
fixed while perturbing only the sequence of pooled features and undo each
permutation before evaluation. Bypassing the head within each model isolates
its contribution from encoder fine-tuning.

Use F03 as the matched ten-epoch implementation of F01 for a two-by-two
screen. Vary side length (256 or 320) and ImageNet-1k pretrained ConvNeXt
(Femto d1 or Tiny fb). Keep 192 centers per update, 64 per plane, the
four-window policy, triplet order, 25% center repetition and schedule fixed.
This compares pretrained packages, so effects include pretraining recipe
differences. Check isolated AP and native 3D boxes alongside ordered AP.
Require separate speed measurements before selecting a larger model.

## 2026-12-16 — Resolution, depth and auxiliary supervision after I03

Use I03 as the ten-epoch anchor. I04 increases only the image side to
384, I05 switches only the pretrained package to ConvNeXt-Small fb
ImageNet-1k at 320, and I06 adds the H02 auxiliary segmentation objective
at 320. Preserve F03's warmup and optimizer schedule, the 192 sampled
centers per step, ordered triplets, center repetition and four windows.
I06 learns from all sampled center masks with foreground occupancy at
one-quarter spatial resolution and loss weight 0.25. Its decoder is absent
from the prediction path. All training uses the same pinned TotalSegmentator
release. Compare ordered and isolated macro AP and raw 3D box IoU at 0.5.

Measure actual trained checkpoints against the published model and F01.
Use a complete three-plane 1.5 mm exam, GPU preprocessing, host transfers,
eager and warm fixed-shape compiled inference at FP32, FP16 and BF16.
Compare the same native targets for the I-series RSNA development runs,
both directly and after full 1.5 mm resampling. Include a repeated-center
native comparison and both F03 (matched schedule) and F01 (previous
reference). Keep the 200 locked cases closed.

## 2026-12-16 — External comparison for I04–I06

Preserve the original grid and interpolation rules, including repeated
center on native input and full XYZ on ordered input. Match I04 at 384
and I05/I06 at 320. Load I06 strictly with its auxiliary module and use
only its classification path for prediction. Keep evaluation on GPU 1
while training occupies GPU 0. Limit scoring to three processes with
160 bootstrap columns per block to limit temporary memory. Reuse the
pinned matched study draws and report the ten-positive-study sensitivity
analysis because the two sparse cyst labels materially affected I03.

## 2026-12-17 — Teacher selection and online distillation

Use I07 and I08 to test the same center mask loss as I06 on Small
320 and Tiny 384. Hold the respective I05 and I04 settings fixed,
including four workers and the 20,000-step schedule. Masks come only
from the versioned TotalSegmentator training split.

Wait for both exports and rank I03 through I08 by equal-plane macro AP
on the same 79,690 ordered internal development slices and 117 labels
using final EMA predictions. Resolve exact ties by candidate order. Record
the internal scores, release fingerprint and winning checkpoint SHA-256
in distill-v100-teacher.json. No external data enters selection or training.

Train J01 (ConvNeXt-Femto 256) and J02 (ConvNeXt-Atto 256) using F03's
ten-epoch four-window triplet recipe. Use four data workers and the same
192 centers per step. Keep the frozen teacher outside the Lightning
parameter tree, optimizer, EMA and saved model. Supply the identical
augmented student input, including neighbor dropout, to the teacher in
chunks of 48, resizing bilinearly to its configured input size. Upsampling
does not recover detail lost at the student resolution.

Combine masked ground-truth BCE and the mean of independent Bernoulli
KL divergences from teacher to student with weights 0.5 each. Soften
both logits at temperature 2 and multiply KL by temperature squared.
Validation, isolated-slice scoring and exported inference use only the
student. Compare J01 to F03 for the distillation effect. J02 tests
student capacity relative to J01. Without a separate Atto control it
cannot isolate the effect of distillation on Atto.

## 2026-12-18 — MobileNet students with online distillation and mask supervision

The T4 synthetic benchmark put MobileNetV4-Small 192 at 449 ms versus
786 ms for the published architecture with the best measured TensorRT
batch for each. The 256 variant reached 610 ms. MobileNetV3-Large 256
reached 906 ms, about 15% slower than the reference. These are timing
proxies. Accuracy for this recipe is unknown. Evaluate the two V4 sizes
as a resolution comparison and V3 as a Balanced candidate.

Combine the J-series classification objective and the I07 mask objective.
Use half masked hard-label BCE and half temperature-2 binary KL multiplied
by temperature squared, then add 0.25 times center-mask BCE with positive
weight 10. Keeping the mask term outside the classification mixture
preserves the original mask weight. I07 final EMA remains frozen with
the existing dataset, target order and checkpoint hash checks. Predict
in chunks of 48 from the same augmented triplets as the student, resized
to 320. The mobile stem keeps pretrained four-window weights for the
center and starts the neighbors at zero. Select stride 4/8/16/32 maps
for the decoder, omitting MobileNet's stride-two map. Train with aligned
masks on every sampled center. Neither decoder nor teacher is used to
classify at inference.

Retain the native triplet and window policies including 25% neighbor
dropout, the 10-epoch schedule and validation on isolated and ordered
slices. Use equal-plane macro AP over 117 classes and derived box IoU.
These runs assess the combined package and do not isolate an effect of
distillation or auxiliary supervision. Keep RSNA and locked data out of
training. Use SKP_SOURCE_DATA_DIR for the release, SKP_GENERATED_DATA_DIR
for masks and SKP_EXPERIMENTS_DIR for checkpoints, logs and teacher pin.

## 2026-12-18 — Matched Atto students and trained MobileNet evaluation

Keep K01's combined center-mask and I07 distillation losses, sampling,
augmentation, fixed split, warmup and EMA endpoint. L01 uses Atto at
192 for a direct comparison against K01. L02 tests 224 as a Balanced
candidate. J02 differs in both supervision and resolution. ConvNeXt
supplies the four target scales directly, with a 12-channel stacked
stem initialized from the center slice. Do not request the MobileNet
feature indices from Atto.

Evaluate trained K01–K03 separately from the synthetic T4 study. Time
the same full 1,857-view CT and published reference on GPU 0, FP16 with
seven timed repetitions, at batch 128. Compare warm TorchInductor and
TensorRT after validating probabilities against eager FP16. Use the
300 RSNA development studies for native, isolated and 1.5 mm predictions
mapped to native centers. Report 116-label pseudo-mask agreement with
paired whole-study resampling. Keep the locked cohort untouched.

## 2026-12-18 — Matched 256 students and TensorRT builder comparison

Compare L03 to J02 (Atto 256) and L04 to J01 (Femto 256). Preserve the
published K-series combination of the I07 frozen teacher, masked binary
distillation at temperature two and the center-mask loss at weight 0.25.
Both J controls already use distillation. This estimates the incremental
value of mask supervision within that recipe at one seed. Neither model
uses the decoder for inference. Keep seed 42, fixed development split,
aligned four-window triplets, 25% neighbor dropout, 64 centers per plane,
10 epochs and the same final EMA evaluation policy. Read masks from
SKP_GENERATED_DATA_DIR and write runs under SKP_EXPERIMENTS_DIR.

For L01 and L02, score native, isolated and 1.5 mm policies against
the same 300 RSNA development pseudo-masks. Compare TRT builder levels
3 and 5 with independent engine builds, and repeat the published
reference at each level. Record the configured level and benchmark
hash with each measurement. Hold resolution, batch size, GPU, fixed
input, FP16 and 4 GiB workspace constant for each pair. Seven warmed
series timings characterize a single build. Small differences may
reflect tactic selection variability.

## 2026-12-19 — Portable v2 recipe and release contract

Preserve the SKPv2 checkout as the public source root. Freeze minimal policies under src/skp/tc/prepare/policy so the final recipe requires only CT v3.0.0. Validate v1 semantics separately from provenance. Preserve the historical fingerprint for old artifacts and bind new caches and teachers to the actual rebuilt manifest. Keep historical scripts as research records. The selected path starts with scripts/tc_prepare.sh, followed by scripts/tc_final.sh. I07 is the explicit teacher. Use final EMA, including I07 even though the best monitored epoch was earlier.

Fit global F1 and box thresholds on development only. Freeze the three candidates before running separate reserve and test evaluations. The external holdout measures teacher agreement. Exclude external data, private manifests and raw runs from both release candidates. See [the evaluation protocol](EVALUATION.md).

## 2026-12-20 — Separate historical measurements from local reruns

Run names alone can link new predictions to unrelated historic scores. Preserve the original 71-row ledger as a fixed record. Compute local development metrics from each verified export, with dataset and prediction hashes. Combine the locked results only after checking release and cohort identity. Keep the scoring protocol and evaluated weights unchanged.

## 2026-12-20 — Licensing for v2

The three trained weight files use Apache 2.0. The source and inference wheel retain the MIT license. RC3 preserves the evaluated model files, calibration, protocol and aggregate measurements.

## 2026-12-20 — Evaluating an independent RSNA cohort

Document the path from downloaded DICOMs through local conversion, reference generation and scoring without the private study catalog. The optional converter uses a separate uv environment, accepts one regular series per case, and reslices tilted acquisitions. Preserve the original benchmark protocol and distinguish the converted grid from the historical native reference grid.
