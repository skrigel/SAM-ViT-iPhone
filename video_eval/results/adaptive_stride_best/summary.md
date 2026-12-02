# DAVIS 2017 val: adaptive_stride_best

encoder `SAMImageEncoderANE.mlpackage` on ane, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) | realized stride |
|---|---|---|---|---|---|
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 59.5 | 54.9 | 64.2 | 39.0% | 1.00 |
| old+motion+reid/s2/argmax/m0.02/tau0.8 | 51.7 | 47.3 | 56.2 | 49.0% | 1.99 |
| old+motion+reid/s4/argmax/m0.02/tau0.8 | 41.4 | 37.5 | 45.4 | 61.1% | 3.92 |
| old+motion+reid/sa1-4/argmax/m0.02/tau0.8 | 53.1 | 48.4 | 57.7 | 46.7% | 1.35 |

Mac timing (informational): encode p50 30.0 ms, decode p50 8.2 ms
