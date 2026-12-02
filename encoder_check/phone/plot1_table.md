# Encoder accuracy by chip on iPhone 17 Pro (run 20261202-150555)

61 objects (first frames of DAVIS 2017 val, box prompts). mIoU = mask IoU against the hand-drawn outline; agreement = mask IoU against PyTorch FP32 on the same input (100 = identical).

| Encoder, chip | mIoU vs ground truth | agreement with FP32 | encoder p50 / p90 ms | thermal | error |
|---|---|---|---|---|---|
| PyTorch FP32 (Mac) | 74.5 | 100 | | | |
| Stock, GPU | 63.45 | 70.86 | 15.19 / 15.29 | nominal -> nominal |  |
| Stock, Neural Engine | 14.16 | 16.27 | 9.94 / 10.26 | nominal -> nominal |  |
| Stock, all (Core ML picks) | 14.16 | 16.27 | 9.92 / 10.16 | nominal -> nominal |  |
| Stock, CPU | 72.95 | 86.74 | 36.59 / 41.97 | nominal -> nominal |  |
| ANE-safe, Neural Engine | 74.62 | 99.06 | 17.56 / 17.86 | nominal -> nominal |  |
| ANE-safe, GPU | 74.48 | 99.10 | 15.67 / 15.82 | nominal -> nominal |  |
