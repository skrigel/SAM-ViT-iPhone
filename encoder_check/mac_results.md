# Encoder accuracy check on this Mac (coremltools)

30 DAVIS val first frames, 61 objects, box prompts, decoder `SAMPromptDecoderFixed` on GPU.

| Encoder, chip | mIoU vs ground truth | agreement with FP32 | encoder p50 ms |
|---|---|---|---|
| PyTorch FP32 | 74.5 | 100.0 | |
| Stock, GPU | 74.6 | 99.0 | 42.3 |
| Stock, Neural Engine | 43.7 | 44.9 | 18.7 |
| Stock, all (Core ML picks) | 43.4 | 44.7 | 14.8 |
| Stock, CPU | 70.9 | 84.8 | 53.3 |
| ANE-safe, Neural Engine | 74.6 | 99.0 | 33.3 |
| ANE-safe, GPU | 74.6 | 99.0 | 41.3 |
