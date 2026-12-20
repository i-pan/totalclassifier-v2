# Inference and cropping cookbook

## Install and load

Install the wheel supplied next to the weights with `python -m pip install totalclassifier-2.0.0-py3-none-any.whl` or run `python -m pip install ./inference` from the source checkout. Install a compatible PyTorch and torchvision pair for your device first. Only one variant is loaded. No SKPv2 checkout, segmentation teacher, remote Python code or training data is needed.

```python
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from totalclassifier import canonical, crop, load_model, predict

device = "cuda" if torch.cuda.is_available() else "cpu"
root = Path("artifacts/models/v2-local")  # default SKPv2 export. Use Path(".") inside a downloaded model folder.
model = load_model("balanced", root=root, device=device)
print(model.labels, model.thresholds)
```

Omit `root` for targeted Hub loading. Pin the release commit with `revision`. To fetch the entire repository, use `huggingface_hub.snapshot_download(repo_id="ianpan/totalclassifier-v2", revision="v2.0.0")` and pass the returned directory as `root`. To download only Fast, add `allow_patterns=["release.json", "fast/*"]`. The loader verifies the two variant files against the manifest. Obtain that manifest from a trusted revision.

## A complete exam

```python
img = canonical(nib.load("ct.nii.gz"))
hu = img.get_fdata(dtype=np.float32)
spacing = img.header.get_zooms()  # XYZ millimeters
probs = predict(model, hu, spacing=spacing, batch_size=64)
liver = model.labels.index("liver")
axial_indices = np.flatnonzero(
    probs["axial"][:, liver] >= model.thresholds["classification"]
)
```

An array uses anatomical RAS order, with axis 0 increasing toward the patient's right, axis 1 toward anterior and axis 2 toward superior. The output keys `sagittal`, `coronal` and `axial` have shapes [X,117], [Y,117] and [Z,117]. Each score is a sigmoid for one structure on one slice. Multiple structures can coexist. Use `logits=True` for raw scores. Pass probabilities to `crop`.

The three output arrays index the original **canonical** grid, even after resampling. `canonical` permutes and flips near-axis-aligned NIfTI images and preserves physical coordinates. Check the header spatial unit is millimeters. For a substantially oblique or sheared series, reslice onto an orthogonal RAS grid first. Map all eight box corners through world coordinates when moving a box between different grids. Round outwards and clip. For exact voxel support use boundary coordinates half a voxel beyond the outermost centers. The canonical crop affine is usually sufficient for downstream tools.

### Spacing and orientation

| Input | Recommended handling |
|---|---|
| Known spacing, thin CT | Pass spacing. Reduction toward 1.5 mm averages overlapping voxels. |
| 5 mm head CT with small in-plane pixels | Pass measured center spacing. Coarse axes use linear interpolation. Missing anatomy between slices cannot be recovered. Compare the native path for the intended scanner. |
| Missing spacing | Omit spacing to work directly on native slices. Keep direction and axis order. Use voxel or relative buffers. |
| Single frame | Supply an oriented 2-D array. No resampling or neighbor assumptions are needed. |
| Two frames | Endpoints repeat their nearest center where a neighbor is absent. A two-frame slab may contain too little anatomy for reliable 3-D localization. |
| Very long series | Reduce `batch_size` to limit activation memory. Neighbor context extends across batch boundaries. The source volume, any resampled volume and plane buffers still require memory. |

Spacing means the distance between voxel centers. For DICOM, group by series and compatible reconstruction, sort by the dot product of ImagePositionPatient with the orientation normal, check for duplicates, irregular gaps and gantry tilt, and apply the correct per-frame HU calibration once. Avoid using SliceThickness as a substitute for center spacing. For standard classic DICOM a converter such as dcm2niix can produce the NIfTI and affine. For example, use `dcm2niix -z y -o output series_directory` after creating `output`. Verify the converted orientation, units and calibration before inference.

The model was trained on 1.5 mm isotropic data. When spacing is supplied, `predict` uses a centered 1.5 mm grid and interpolates **logits** back to each native center before applying sigmoid. Crop the original array, preserving its native detail. On the 300-study RSNA development benchmark, resampling improved agreement by 0.22–0.29 AP percentage points across the three models.

### Isolated slices and exported windows

```python
k = hu.shape[2] // 2
frame = hu[:, :, k].T[::-1]  # axial, anterior at top
one = predict(model, frame)  # [117]
soft = np.clip((frame + 150) / 400, 0, 1)
one_soft = predict(model, soft, slot=1)
# A windowed volume still uses RAS XYZ indexing
soft_volume = np.clip((hu + 150) / 400, 0, 1)
soft_scores = predict(model, soft_volume, slot=1, spacing=spacing)
independent = predict(model, hu, single=True)
```

A 2-D array is one display-oriented image, height by width. From a canonical array use `hu[i,:,:].T[::-1]` for sagittal and `hu[:,j,:].T[::-1]` for coronal. Superior is at the top of reformats. Sagittal columns run posterior to anterior. Axial and coronal columns run patient left to patient right. A single image repeats the center in all three context positions. `single=True` applies this per slice to each stack. Missing laterality cues, especially on isolated sagittal images, can lead to side errors.

Use raw HU when available. Window slots require floating intensities in [0,1] with brighter pixels representing higher attenuation. Divide a conventional 8-bit grayscale export by 255, remove overlays and check inversion. The slots are broad (0, level 250 width 2500), soft (1, 50/400), lung (2, −600/1500) and bone (3, 400/1800). Use slot 0 for an arbitrary window. Missing channels are filled with 0.5, which becomes zero after normalization. Do not infer HU from a clipped export.

## Boxes and regions

```python
result = crop(model, hu, probs, "liver", spacing=spacing, margin_mm=15)
if result is not None:
    liver_hu, xyz = result
    print([(s.start, s.stop) for s in xyz])
    nib.save(img.slicer[xyz], "liver.nii.gz")  # updates the affine
```

Each interval is half-open, with zero-based bounds [start,stop). The return value is a NumPy view and a tuple of slices. Use `.copy()` before editing the crop. This is an axis-aligned box from three slice-presence curves. It includes other tissue and provides no voxel segmentation. An isolated frame cannot determine a full 3-D box.

```python
kidneys = ["kidney_left", "kidney_right"]
separate = {k: crop(model, hu, probs, k, margin_vox=5) for k in kidneys}
together = crop(model, hu, probs, kidneys, margin_fraction=0.1)
lungs = [name for name in model.labels if name.startswith("lung_")]
thoracic_slab = crop(model, hu, probs, lungs, axes=("axial",),
                     spacing=spacing, margin_mm=(0, 0, 20))
landmarks = ["vertebrae_T12", "vertebrae_L5"]
ends = [crop(model, hu, probs, x, axes=("axial",)) for x in landmarks]
if all(x is not None for x in ends):
    spine_slab = crop(model, hu, probs, landmarks, axes=("axial",))
```

For multiple organs, the union uses only labels with a valid interval on every requested axis. If no label qualifies, the result is `None`. Check each separately when all are required, as in the landmark example. For missing evidence, explicitly choose whether to skip the study, retain the full volume, request review or restrict localization to the reliable axes. Unrequested axes keep their entire extent. Never use an empty detection to conclude surgical absence.

### Buffers and tolerances

```python
conservative = crop(model, hu, probs, "liver",
    threshold=0.5, low=0.2, gap=2, minimum=2, component="all",
    spacing=spacing, margin_mm=((10, 10, 15), (10, 10, 25)))
focal = crop(model, hu, probs, "spleen", threshold=0.6,
             minimum=2, component="strongest", margin_fraction=0.15)
```

These are examples, not validated operating points. Change one setting at a time on representative validation scans.

| Control | Behavior and tradeoff |
|---|---|
| `threshold` | At least one slice per interval must meet this seed probability. The released box default is 0.4 for all variants. |
| `low` | Grow around a seed through lower-confidence slices. Defaults to the seed threshold. |
| `gap` | Bridge up to this many consecutive below-low slices, in native indices. A gap of two spans 10 mm at 5 mm spacing. |
| `minimum` | Require this many above-low samples per bridged run. Large values discard tiny or edge-truncated targets. |
| `component` | `all` spans all surviving runs. `strongest` takes the run with largest summed supported probability per axis. Disconnected structures or multiple lesions may be lost. |
| `margin_mm` | Physical expansion per side divided by XYZ spacing. Requires reliable spacing. |
| `margin_vox` | Expansion in native voxels per side. |
| `margin_fraction` | Multiply by the unpadded union length on each axis. A value of 0.1 adds 10% at each end. |

Each margin accepts a scalar, XYZ triple or a pair of triples for low and high sides. Low corresponds to left, posterior and inferior. High corresponds to right, anterior and superior. Margins add, then round up and clip to the image. Buffering a missed box cannot rescue it.

For Balanced on the 109 official test CTs, complete reference-box containment was 11.46% with tight boxes, 75.55% with five extra voxels per side and 89.66% with ten. Mean box IoU moved from 66.74% to 46.64% to 31.45%. These measurements include misses and use 1.5 mm voxels. Tight overlap and complete coverage serve different purposes. Verify critical boundaries before relying on a crop.

## Fine-tuning

The model is an ordinary PyTorch module. `predict` runs in inference mode. For training, call the module directly. Prepare inputs with the same four windows, stretching each plane to the model size. The triplet layout is previous, center, next in increasing RAS index order. A [B,4,H,W] tensor repeats the center. Only the center determines the target.

```python
from totalclassifier import render
model.backbone.requires_grad_(False)
model.train()
model.backbone.eval()  # freeze normalization statistics too
opt = torch.optim.AdamW(model.linear.parameters(), lr=1e-4)
x = torch.from_numpy(render(frame, model.size))[None].to(device)
# y and valid are user-supplied [1,117] tensors in model.labels order
z = model(x)
loss = torch.nn.functional.binary_cross_entropy_with_logits(
    z, y.to(z), reduction="none")
mask = valid.to(device=device, dtype=torch.bool)
if mask.any():
    opt.zero_grad()
    loss[mask].mean().backward()
    opt.step()
model.eval()
```

The wheel contains the inference backbone and classification layer. For auxiliary masks, distillation, full training or optimizer state, use the SKPv2 reproduction guide. Refit thresholds after changing weights.
