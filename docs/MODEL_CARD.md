---
license: apache-2.0
library_name: timm
pipeline_tag: image-classification
tags:
- pytorch
- medical-imaging
- multi-label-classification
- ct
- safetensors
base_model:
- timm/mobilenetv4_conv_small.e3600_r256_in1k
- timm/convnext_atto.d2_in1k
- timm/convnext_small.fb_in1k
---

# TotalClassifier v2

[GitHub repository](https://github.com/i-pan/totalclassifier-v2) · [Experiment ledger](https://github.com/i-pan/totalclassifier-v2/blob/v2.0.0/docs/ledger.csv) · [Reproduction instructions](https://github.com/i-pan/totalclassifier-v2/blob/v2.0.0/docs/REPRODUCE.md) · [Training details](#training-details) · [Source notices](NOTICES.md)

Choose Fast, Balanced or Large and load one variant at a time. This package implements a custom PyTorch interface and does not provide hosted inference.

Each frame receives 117 independent scores for CT anatomy. Use a 2-D image, an ordered stack of adjacent images, or all three views of a CT volume. The model has no recurrent state. For research use only. Validate the operating point and orientation on representative data before using a crop. The output cannot establish that an organ is absent or exclude pathology.

| Variant | Checkpoint | Input | Backbone | Official test macro AP | Test mean box IoU |
|---|---|---:|---|---:|---:|
| Fast | K01 | 192 | MobileNetV4 Conv Small | 94.19% | 60.41% |
| Balanced (default) | L02 | 224 | ConvNeXt Atto | 95.35% | 66.74% |
| Large | I07 | 320 | ConvNeXt Small | 96.80% | 72.96% |

The 109 official test studies were scored on the original 1.5 mm grid, using all labels, adjacent frames and CUDA BF16 autocast. Macro AP averages labels within each anatomical plane, then the three planes equally. Mean IoU averages positive studies per label and labels equally. Boxes use no padding and threshold 0.4. See [aggregate results](results/evaluation.csv), [verification](VERIFICATION.md) and [evaluation protocol](EVALUATION.md).

## Locked external evaluation

[Evaluate your downloaded RSNA scans](RSNA.md) with a worked DICOM-to-results example.

The 200 held-out RSNA series cover head CT, aneurysm CTA, cervical spine, pulmonary embolism and abdominal trauma. Scores measure agreement with TotalSegmentator 2.11.0 pseudo-labels across 116 shared structures. The reference omits L6. Teacher errors can affect these results.

| Variant | Native AP | Isolated AP | 1.5 mm AP | 1.5 mm box IoU |
|---|---:|---:|---:|---:|
| Fast | 94.00% | 92.92% | 94.29% | 59.37% |
| Balanced | 95.43% | 94.57% | 95.68% | 66.33% |
| Large | 96.66% | 95.85% | 96.92% | 72.86% |

Native inference uses ordered slices without spacing information. Isolated inference repeats the native center slice. The 1.5 mm protocol resamples the CT and interpolates logits back to native centers before scoring. Box IoU uses the development-selected threshold of 0.4 and no padding. The public source includes a workflow for a new external cohort. Replaying the original cohort requires the private study catalog and reference files.

## Quick start

Install the wheel from the model directory after installing PyTorch and torchvision for your hardware.

```bash
python -m pip install "https://huggingface.co/ianpan/totalclassifier-v2/resolve/v2.0.0/totalclassifier-2.0.0-py3-none-any.whl"
```

```python
import nibabel as nib
import numpy as np
from totalclassifier import load_model, predict, canonical, crop

model = load_model("balanced", revision="v2.0.0", device="cpu")
img = canonical(nib.load("ct.nii.gz"))
volume = img.get_fdata(dtype=np.float32)
spacing = img.header.get_zooms()
probs = predict(model, volume, spacing=spacing)
result = crop(model, volume, probs, "liver", spacing=spacing, margin_mm=15)
if result is not None:
    _, xyz = result
    nib.save(img.slicer[xyz], "liver.nii.gz")
```

See the [cookbook](INFERENCE.md) for individual slices, windowed exports, DICOM and NIfTI preparation, resampling, memory limits, multi-organ crops, landmarks, gap tolerance, asymmetric buffers, offline loading and fine-tuning. `config.json` gives the authoritative class order for each model. Index 104 is vertebrae_L6. Never map it to the older S1 class.

## Training details

Training used only [TotalSegmentator CT v3.0.0](https://zenodo.org/records/22688904) for CT examples and mask supervision. We used 1,624 training studies, 120 development studies, 80 reserve studies, 109 official test studies and six held for overlap risk. Grouping reduced known duplicate risk but does not guarantee patient independence. The reserve metric excludes L6 due to lack of positive examples. The optional RSNA benchmark measures agreement with segmentation pseudo-labels. It provides no independent expert ground truth. Large lesions, postoperative changes, metallic artifacts, oblique acquisitions, truncated scans and atypical anatomy can impair performance.

The model consumes three frames in increasing RAS order, each with four intensity slots. An ImageNet stem initializes the center channels, with zero initial neighboring weights. Training randomly replaces both neighbors with the center 25% of the time. Endpoints replicate missing neighbors. Inputs use all four windows 40% of the time, a single standard window 20% and an arbitrary single window 40%. Slots have fixed semantics. We use the same spatial augmentation across frames, stretch to a square, normalize to [−1,1] and pool final features spatially for the linear multi-label classifier.

All three models train for 20,000 steps across 10 epochs with batches of 192 centers sampled equally over three planes. Seed 42, AdamW, learning rate 0.0005, weight decay 0.01, 1,000 warmup updates, cosine decay to 0.000001, gradient clipping at 1.0 and mixed BF16. The I07 loss combines masked BCE and a stride-four center-mask loss weighted by 0.25. K01 and L02 replace half of the classification loss with temperature-2 binary distillation from frozen final EMA I07. Their mask loss retains weight 0.25. All exports use the final EMA and omit the auxiliary decoder, teacher and optimizer states.

The classification thresholds maximize development macro F1 and the independent box thresholds maximize development mean IoU. Scores are not clinically calibrated probabilities. The common 1.5 mm spacing recommendation reflects the training grid and RSNA development comparisons. Resampling does not restore unavailable detail.

## Distribution

Inspect the included runtime source and verify the file inventory before installation. The manifest contains SHA-256 values for the configuration and weights. The Fast, Balanced and Large weights use [Apache 2.0](LICENSE-WEIGHTS.txt). The training and inference code uses [MIT](../LICENSE). Datasets and dependencies retain their own terms. See [source notices](NOTICES.md).
