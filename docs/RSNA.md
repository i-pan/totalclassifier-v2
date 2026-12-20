# Evaluate TotalClassifier on downloaded RSNA CT scans

Start with one pulmonary embolism (PE) series to check the pipeline. Then repeat conversion for a predetermined cohort and evaluate all cases together. You need the [TotalClassifier source checkout](https://github.com/i-pan/totalclassifier-v2) and exported model files. You can skip training and the TotalSegmentator training dataset entirely.

This creates an independent benchmark. The original 200-series holdout used a private catalog and native-grid reference restoration. Downloading the same competitions does not recreate its membership or guarantee identical scores.

## 1. Set up once

Run from the GitHub checkout root in Bash on Linux with uv. Use only data you have permission to access. Keep images, generated masks and identifiers local.

```bash
./skp-init                     # first setup only
./skp-init --check
umask 077
export PE=/absolute/path/to/rsna-str-pulmonary-embolism-detection
export CASES="$PWD/data/processed/rsna-pe-v1"
export WEIGHTS="$PWD/artifacts/models/v2-local"
export REPORTS="$PWD/artifacts/reports/rsna-pe-v1"
```

Use a new CASES folder outside the downloaded files. Set WEIGHTS to an exported model folder containing `release.json` and at least `balanced/{config.json,model.safetensors}`. To use a downloaded Hugging Face snapshot, point WEIGHTS at its root. You can also fetch just Balanced into an empty WEIGHTS folder:

```bash
./skp-env .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
import os
snapshot_download("ianpan/totalclassifier-v2", revision="v2.0.0",
                  allow_patterns=["release.json", "balanced/*"],
                  local_dir=os.environ["WEIGHTS"])
PY
```

## 2. Select and convert CT series

Use complete diagnostic CT reconstructions, one per patient where possible. Exclude scouts, duplicate reconstructions, mixed phases and incomplete stacks. Group by patient before dividing data into development and held-out sets. Keep a local list of the chosen series, exclusions and conversion flags. Avoid tuning thresholds on the holdout.

For PE, find a series and replace the example IDs below. The directory passed to the converter should contain the individual .dcm files for exactly one series.

```bash
find "$PE/train" -mindepth 2 -maxdepth 2 -type d | head
SERIES="$PE/train/STUDY_ID/SERIES_ID"
./skp-env uv run --no-project scripts/tc_rsna_ct.py "$SERIES" "$CASES/case001"
```

The converter declares its own uv dependencies, including a decoder for compressed pixel data. It sorts slices by position along the acquisition normal, checks spacing and geometry, applies the per-frame HU transform once and writes a RAS NIfTI with millimeter units. It refuses to overwrite existing cases. Inspect orientation, field of view and HU in a viewer before generating masks. Check that lung air is dark and soft tissue appears plausible with a soft-tissue window. Review images for burned-in identifiers.

| Download | Typical folder within the extracted archive | Considerations |
|---|---|---|
| [Pulmonary embolism](https://www.kaggle.com/competitions/rsna-str-pulmonary-embolism-detection/data) | `train/<study>/<series>` | Select one contrast-enhanced chest CT reconstruction. |
| [Abdominal trauma](https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection/data) | `train_images/<patient>/<series>` | Keep phases from one patient together. |
| [Cervical spine](https://www.kaggle.com/competitions/rsna-2022-cervical-spine-fracture-detection/data) | `train_images/<study>` | Check for one consistent series and retain the slope/intercept. |
| [Intracranial aneurysm](https://www.kaggle.com/competitions/rsna-intracranial-aneurysm-detection/data) | `series/<series>` | Select CT angiography only. Exclude MR. Verify the defacing and HU handling described below. |
| [Intracranial hemorrhage](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection/data) | `stage_2_train` | Group flat files by StudyInstanceUID and SeriesInstanceUID first. |

* **Missing Modality.** Some trauma and spine files omit this tag. Append `--assume-ct` only after verifying CT provenance. An explicit non-CT modality is rejected.
* **Defaced aneurysm CTA.** The historical benchmark applied slope/intercept to series listed in `no_facial_anonymization.txt`. It used stored HU directly on the other, defaced CTAs. Check your archive version and pixel values before adding `--stored-hu` to skip rescaling. Exclude uncertain cases.
* **Oblique or tilted scans.** The helper reslices onto an orthogonal grid with air padding. All subsequent scoring uses that converted grid. This differs from the historical method for sheared series. For an existing manual mask, transform it onto exactly the same grid using nearest-neighbor interpolation.
* **Flat ICH files.** For example, select one file as a seed and collect matching slices via local symlinks. The example scans headers once. For a large cohort, index the headers once for all series.

```bash
export ICH=/absolute/path/to/stage_2_train
export SEED="$ICH/REPLACE_WITH_ONE_SLICE.dcm"
export ONE="$PWD/data/processed/ich-series-001"
./skp-env uv run --no-project --with pydicom python - <<'PY'
import os, pydicom
from pathlib import Path
def key(path):
    ds = pydicom.dcmread(path, stop_before_pixels=True,
                         specific_tags=["StudyInstanceUID", "SeriesInstanceUID"])
    return ds.StudyInstanceUID, ds.SeriesInstanceUID
target = key(os.environ["SEED"])
out = Path(os.environ["ONE"])
out.mkdir(parents=True, exist_ok=False)
for f in Path(os.environ["ICH"]).glob("*.dcm"):
    if key(f) == target:
        (out / f.name).symlink_to(f.resolve())
PY
./skp-env uv run --no-project scripts/tc_rsna_ct.py "$ONE" "$PWD/data/processed/rsna-ich-v1/case001"
```

For a PE cohort, repeat the PE command with each new series and a distinct case directory. For other datasets use separate CASES and REPORTS roots. The helper supports regular single-frame monochrome CT. If geometry checks fail, inspect the series or exclude it with a reason.

## 3. Supply anatomy references

The RSNA diagnosis CSVs do not supply the slice-wise anatomy targets needed here. Choose one reference source per cohort.

**TotalSegmentator pseudo-labels.** Use a separate Python environment with TotalSegmentator 2.11.0, a GPU and the full total-task weights. Allow the first run to obtain those weights if needed. Keep the SKPv2 environment unchanged.

```bash
./skp-env uv venv --python 3.11 .state/teacher
./skp-env uv pip install --python .state/teacher/bin/python 'TotalSegmentator==2.11.0'
CUDA_VISIBLE_DEVICES=0 .state/teacher/bin/python scripts/tc_pseudolabel.py "$CASES"
```

This creates one merged integer mask per CT and a shared code map. It skips existing masks, so keep the CTs and teacher version fixed when resuming. Review representative overlays and record failures. Generated masks measure teacher agreement and can be wrong, especially for distorted anatomy.

**Manual reference masks.** Skip the teacher step. Provide a nonnegative integer mask for each CT with identical shape and affine. Use zero for background. Write a single `codes.json` mapping names to the actual positive integer values in your masks, for example `{"liver": 1, "spleen": 2}`. Only list structures exhaustively annotated across the cohort. An omitted class is unscored. A mapped class missing from a case means absent. Verify any competition-provided masks and class semantics before use.

```text
$CASES/
  codes.json
  case001/ct.nii.gz
  case001/mask.nii.gz
  case002/ct.nii.gz
  case002/mask.nii.gz
```

## 4. Score the cohort

Run the following in the same shell. The model folder is selected from WEIGHTS. The external evaluator reads every case under CASES. For a CPU check replace `--device cuda` with `--device cpu`.

```bash
for mode in iso native single; do
  ./skp-env env PYTHONPATH=inference \
    SKP_MODELS_DIR="$(dirname "$WEIGHTS")" SKP_REPORTS_DIR="$REPORTS" \
    .venv/bin/python scripts/tc_evaluate.py "$(basename "$WEIGHTS")" balanced external \
      --folder "$CASES" --mode "$mode" --device cuda || break
done
```

Use `fast` or `large` in place of `balanced` if those files are present. For a one-study smoke test use a separate REPORTS path. The scorer refuses to overwrite prior reports. Set a fresh REPORTS path when changing the cohort, weights or masks.

* `iso` uses adjacent slices at 1.5 mm and interpolates logits back to the supplied CT grid for scoring.
* `native` uses ordered slices on the supplied grid without spacing correction.
* `single` repeats each native center slice without neighbor information.

## 5. Read the results

```bash
./skp-env .venv/bin/python - <<'PY'
import json, os
from pathlib import Path
folder = Path(os.environ["REPORTS"]) / Path(os.environ["WEIGHTS"]).name
for path in sorted(folder.glob("balanced-external-*.json")):
    r = json.loads(path.read_text())
    print(r["mode"], r["studies"], "series", r["supported"], "mapped labels",
          f'mAP {100*r["map"]:.2f}%', f'box IoU {100*r["boxes"]["0"]["iou"]:.2f}%')
    for plane in ("sagittal", "coronal", "axial"):
        print(plane, len(r[plane]["labels"]), "scorable labels")
PY
```

AP is averaged over evaluable labels within each plane, then equally across planes. Each label needs both positive and negative slices. A small cohort may have few scorable labels or none on one plane. If scoring fails for that reason, expand the cohort or check the class map. The full teacher supports 116 shared labels. S1 cannot substitute for L6. Box padding keys 0, 5 and 10 denote voxels per side on the supplied grid. Save the JSON reports, model manifest, cohort definition and reference version together. Compare methods on the same cases and supported labels. A one-study score only checks that the workflow runs.
