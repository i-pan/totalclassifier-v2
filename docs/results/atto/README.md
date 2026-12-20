# Atto 192 and 224 development review

[RSNA scores by plane](external.csv) · [Paired differences](paired.csv) · [Latency and engine build times](timing.csv)

| Model | Native AP | Isolated AP | 1.5 mm AP | Compiled ms | TRT 3 ms | TRT 5 ms |
|---|---:|---:|---:|---:|---:|---:|
| Published | 93.03 | 92.60 | 93.74 | 299.5 | 224.0 | 224.0 |
| L01 Atto 192 | 95.04 | 94.05 | 95.29 | 195.8 | 219.1 | 196.8 |
| L02 Atto 224 | 95.33 | 94.39 | 95.55 | 243.5 | 273.0 | 239.3 |

L01 provides a 1.53× speedup with TorchInductor and 1.14× with TensorRT level 5. L02 is 6.8% slower than the published TensorRT reference at level 5 and 1.23× faster with TorchInductor. The L02 native gain over L01 is 0.29 AP points (paired 95% interval 0.21 to 0.41). The isolated gain is 0.34 points (0.25 to 0.47). L02 trails J02 at 256 by 0.10 points on native series.

The 300 RSNA development studies use TotalSegmentator pseudo-masks. Scores are macro AP percentages over 116 shared structures, weighted equally across planes. The common columns restrict labels to at least ten positive studies. The 1.5 mm variant maps logits back to native centers. Intervals use 1,000 matched study bootstrap draws stratified by source. They omit training and teacher uncertainty.

Each engine was built once per level with TensorRT 10.9 and FP16 on the same A6000. Each timing is the median of seven warm measurements from pinned HU input to host probabilities for 1,857 views of one development CT, batch 128. The compile column averages the two warm PyTorch medians. Compilation, engine building, DICOM decoding and resampling are excluded. The published GRU stays in PyTorch. Level 5 increased Atto build time by about 2.7×. Numerical checks used eager FP16 on the timed study. Development AP comes from the separate validation path. No level-5 T4 measurement was made.
