# Trained MobileNet evaluation

[Combined results](summary.csv) · [Paired AP differences](paired.csv) · [Timing](timing.csv)

All AP columns are percentages averaged equally across three planes on the 116 shared labels. Internal series116 and single116 use the 120-study development split. Box IoU uses all 117 targets and a threshold of 0.5. Native, single and iso measure agreement with TotalSegmentator pseudo-labels from 300 RSNA development studies. Iso interpolates logits back to the original slice centers after 1.5 mm resampling. Differences and 95% intervals are in AP percentage points over 1,000 paired study bootstrap draws stratified by source. These intervals omit teacher errors and training variance.

The same A6000 ran all four models with FP16, fixed padded batches of 128 and seven warm timings per backend. Speed is relative to the published model on the same backend. Each run includes pinned host HU through CPU probabilities for a single 1,857-view CT. DICOM decoding, resampling, compilation and engine building are excluded. The published GRU and input preparation stay in PyTorch. Timing precision checks compare against eager FP16 on this CT. AP uses the separate validation and external scoring paths.

K01 reached 2.04× with TorchInductor and 1.68× with TensorRT. Its isolated external AP change was +0.01 points with a 95% interval of −0.23 to +0.21. K03 gained 1.49 points on native series and 1.04 points on isolated slices. See the subsequent [Atto comparison](../atto/README.md).
