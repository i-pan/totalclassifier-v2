# Reproducing TotalClassifier v2

Use this guide for the three selected recipes. The [ledger](ledger.csv) and [decision log](DECISION_LOG.md) record the broader search. Historical queue scripts include workstation scheduling and dependencies on prior experiments. The commands below bypass them.

## 1. Start in the SKPv2 checkout

Use Linux, uv, Python 3.11, g++ with C++17, libdeflate.so.0 and an NVIDIA GPU compatible with the locked PyTorch CUDA 12.4 environment. Training used a 48 GB RTX A6000, BF16 and one GPU per run. For custom disks, copy `.env.example` to `.env` before initialization and set the roots in [storage](STORAGE.md). Keep the default project `.venv` for the shell wrappers. Reserve space for the download, extracted files, about 98 GiB of CT objects, 4.3 GiB of masks and separate experiments. Allow extra room for staging, predictions and checkpoints.

```bash
./skp-init --plan
./skp-init
./skp-init --check
./skp-env --show-paths
./skp-env .venv/bin/python -m pytest -q tests/test_tc_release.py
```

## 2. Build the training data

Obtain [TotalSegmentator CT v3.0.0 from Zenodo](https://zenodo.org/records/22688904) under its terms. Download `Totalsegmentator_dataset_v300.zip`, check its archive MD5 and extract it under SKP_SOURCE_DATA_DIR. The example uses the default source directory. Expect `meta.csv`, then `s0000/ct.nii.gz` and `s0000/segmentations/*.nii.gz` inside the dataset directory. Preserve the original compressed files.

```bash
echo '0728beea76475e92cdb3160e228265d1  Totalsegmentator_dataset_v300.zip' | md5sum -c -
unzip -n Totalsegmentator_dataset_v300.zip -d data/raw
bash scripts/tc_prepare.sh 4
```

The argument controls CPU workers. Use one for limited RAM. Do not run two preparers or train during repairs. The [policy](../src/skp/tc/prepare/policy/) supplies the ordered vocabulary, CT shapes and content hashes, grouped splits, 512 ignored study-label pairs, 8,711 ignored slice targets and 4,589 skipped training slices. Keys are the public dataset directories. Clinical metadata and RSNA identifiers are excluded. These files freeze the results of manual review and cross-version duplicate analysis. No v2 download, legacy classifier, private audit reports or external teacher is needed.

1. `skp.tc.prepare.cache` checks voxel hashes and RAS orientation, then compresses all three display orientations with lossless round-trip checks.
2. `skp.tc.prepare.project` reads all 117 masks in every study and pins the source bytes and projections. Any nonzero voxel defines raw presence. Training positives use value 1. Nonbinary exceptions retain distinct raw and training targets.
3. `skp.tc.prepare.release` validates the complete index including groups, geometry, decoded CT hashes, role assignments, ordered labels, projections and packed arrays. It rejects duplicates across active rows, preserves the official test membership and publishes by rename. Training uses 1,624 studies, development 120, reserve 80, official test 109 and hold 6. Known group separation cannot guarantee patient independence.
4. `skp.tc.prepare.verify --full` checks every output and shared image object. `scripts/tc_pack.py` reads training masks only, preserves overlapping labels and verifies consistency with valid targets. Its completion marker must match the release.
5. Outputs live under SKP_GENERATED_DATA_DIR in `totalclassifier` and `tc_masks_v1`. A build has its own manifest SHA-256 including source provenance. [Semantic checks](../src/skp/tc/identity.py) accept equivalent v1 builds. The historical source-root cache is accepted only at its original fingerprint if no generated release exists. Do not mix masks, teachers or checkpoints from different builds.

An interrupted projection leaves an incomplete staging directory. Move that directory aside before retrying. An interrupted image cache is checked on reuse. Completed releases are immutable. Use separate generated and experiment roots for a new policy, and define new audited pins when intentionally changing labels or assignments. Do not disable verification. Never run these commands with assertions disabled.

## 3. Train final recipes

After data preparation, prefetch the ImageNet weights online. The launch wrapper uses offline mode during training. Configure a reachable MLflow server in `.env` for normal runs. For local tracking set `MLFLOW_TRACKING_URI` to a local tracking store and explicitly pass `--allow_local_mlflow` to each launch. Use a clean experiment root. Commands run serially.

```bash
./skp-env .venv/bin/python scripts/tc_recipe.py prefetch i07 k01 l02
./skp-env .venv/bin/python scripts/tc_recipe.py smoke i07
export CUDA_VISIBLE_DEVICES=0
bash scripts/tc_final.sh i07
./skp-env .venv/bin/python scripts/tc_recipe.py smoke k01 l02
bash scripts/tc_final.sh k01
bash scripts/tc_final.sh l02
```

Smoke checks take one CPU optimizer step in memory, including auxiliary gradients. Training calls the native `skp-train` entrypoint with the named [configs](../src/skp/configs/), one device, BF16 mixed precision, no synchronized batch normalization and gradient clipping at 1.0. Each run uses seed 42, 10 epochs of 2,000 updates, 192 centers per batch balanced equally over three planes, AdamW at 0.0005, weight decay 0.01, 1,000 warmup updates and cosine decay to 0.000001. A new run can yield different weights and metrics.

I07 trains at 320 pixels with masked BCE plus 0.25 times the stride-four segmentation loss. The launcher selects the final EMA at step 20,000 from `i07/scale-v100/fixed_split/checkpoints/last.ckpt`. It checks the development exports and writes `distill-v100-teacher.json` in SKP_EXPERIMENTS_DIR. K01 at 192 and L02 at 224 use the same training targets, half hard classification loss and half independent binary distillation loss at temperature 2. The segmentation weight remains 0.25. The frozen teacher sees the same triplets resized to 320. Students use `mobile-v100`. Best-checkpoint files are retained for analysis. Selection for deployment always uses final EMA.

## 4. Evaluate and export

Use trusted locally produced checkpoints only. Full training checkpoints use Python serialization. Public model loading uses SafeTensors. The export destination must be new. Pass `--variant large` for I07 alone, or `fast` or `balanced` for one student.

```bash
./skp-env env PYTHONPATH=inference .venv/bin/python scripts/tc_export.py v2-local
./skp-env .venv/bin/python scripts/tc_boxes.py i07 k01 l02
bash scripts/tc_suite.sh v2-local
```

The exporter fits development thresholds, checks CPU parity with training and saves a release in SKP_MODELS_DIR. Reports go under SKP_REPORTS_DIR. The suite checks development HU, isolated slices, soft and lung windows for all variants. For a single model, substitute one command below with `dev` and the desired `--mode`. The box script separately evaluates raw, smoothed and paired rules on saved development logits. It obtains ground truth from verified projections.

Review and freeze the [protocol](EVALUATION.md) before opening reserve or test. Do not select settings from those results. Each evaluation writes a new report and refuses to replace an existing one.

```bash
for model in fast balanced large; do
    for split in reserve test; do
        ./skp-env env PYTHONPATH=inference .venv/bin/python scripts/tc_evaluate.py v2-local "$model" "$split"
    done
done
./skp-env env PYTHONPATH=inference .venv/bin/python scripts/tc_benchmark.py v2-local fast data/raw/Totalsegmentator_dataset_v300/s0002/ct.nii.gz --precision fp16 --batch 128
```

The benchmark measures one full in-memory exam across three planes with three warmups and seven timed trials. Add `--iso` or `--compile` independently. Historical [MobileNet](results/mobile/README.md) and [Atto](results/atto/README.md) reports used a separate optimized implementation. Rebenchmark your hardware and use an idle GPU.

## 5. Optional external evaluation

Follow the [RSNA download-to-evaluation guide](RSNA.md) for DICOM conversion, HU handling, reference masks, scoring and reading reports. You can use exported weights directly without preparing TotalSegmentator training data or training SKPv2. The historical holdout additionally requires the original private catalog, reference masks and `scripts/tc_catalog_eval.py`.

## 6. Aggregate results

After all development, reserve and official test reports have been written, run the following command. Use the optional variants argument to limit the summary to a model whose full suite is complete.

```bash
./skp-env .venv/bin/python scripts/tc_summary.py v2-local internal-results.csv
```

Rows contain proportions in [0,1] except counts, margins and excess volume, which can exceed 1. The historical experiment ledger uses percentages. The summary validates cohort sizes and rejects a mixture of different release manifests. The [combined table](results/evaluation.csv) contains 54 internal rows and 27 locked RSNA rows. For each model and mode the three rows describe padding of 0, 5 or 10 native voxels. AP is repeated for convenience. Use one padding value when comparing AP. A complete replay of the historical catalog can add `--rsna` to the summary command. The script checks the frozen cohort hash and supported label count.

### Local reruns

```bash
./skp-env .venv/bin/python scripts/tc_ledger.py --output ledger-local.csv
```

This creates one row per local fixed-split final prediction export. Each row identifies the recipe, dataset fingerprint and prediction file SHA-256. It verifies the full set of development slice IDs, labels and targets, then computes ordered macro AP and unpadded box IoU at probability 0.5 in percent. This threshold matches the historical ledger. Release tables use 0.4. An empty experiment directory yields only a header.

The [historical ledger](ledger.csv) is a separate record of the original experiments. Local reruns never inherit historical timing or external scores. Use the benchmark and evaluation commands above for fresh measurements.

The ledger's latency fields retain different historical screens on an RTX A6000. K and L measurements use matched FP16 timed runs. The decision table reports the fastest observed screening precision for the other families. Use the same method and precision for deployment comparisons. The training command column covers the three selected runs. See the [experiment history](EXPERIMENT_HISTORY.md) for historical launch context and failed runs.
