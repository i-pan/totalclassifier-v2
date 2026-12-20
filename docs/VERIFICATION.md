# Candidate verification

The complete internal suite used a Linux SKPv2 checkout, Python 3.11, timm 1.0.27 and PyTorch 2.6.0. The independent wheel check used a new CPU-only environment with PyTorch 2.6.0 and torchvision 0.21.0.

* A separate source snapshot initialized through skp-init. Four synthetic checks passed without CT data. The checks exercised the compiled mask projector, HU cache, orientation, crops, endpoints, single-label scoring and missing labels.
* Using the existing image objects and projection stage, a fresh release assembly reproduced the audited index, all 1,335,002 slice rows and 156,195,234 validity flags. The verifier checked all 1,936 distinct compressed CT hashes. One original CT and all its masks went through fresh caching, projection and auxiliary packing. The training recipe ran one CPU optimizer step per selected model, including distillation for both students.
* All three final EMA state dicts loaded strictly. After dropping only the auxiliary head, CPU outputs matched the original model for ordered and isolated inputs on all planes. A clean offline wheel load scored real CT samples with each model and the classification head completed a backward pass. The complete CUDA ordered development evaluations agreed with stored macro AP within 0.001 percentage points.
* Development-only threshold selection preceded reserve and test evaluation. Concurrent reference generation makes these runtimes unsuitable for comparative benchmarking. RSNA locked evaluation is separate.
* No full repeat of dataset conversion, training, or historical architecture sweeps was performed. No remote Hub load has been tested. Check the included manifest and inventory against a trusted source before use.

The locked RSNA reference generation and all nine predictions completed. The 81 aggregate rows reproduced the combined summary exactly. Only aggregate measurements are included. The local ledger also reproduced the historical development AP and box IoU at threshold 0.5 for all three selected models.

The RC2 suite passed 307 tests. A new SKPv2 initialization passed nine focused tests with no CT data. Running the local ledger on its empty experiment directory produced only the CSV header. Synthetic checks distinguished two exports with the same experiment name, rejected incorrect target joins and rejected a mismatched RSNA cohort.

The RSNA guide was checked with one development DICOM series from each of the five sources. For the four axis-aligned examples, image shape and affine agreed with the existing references. The oblique ICH example was resliced. One PE series with its existing teacher mask completed all three Balanced scoring commands and the JSON reader. This check used an existing reference and did not repeat teacher generation.
