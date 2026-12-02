# DAVIS 2017 val: adaptive_stride

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) | realized stride |
|---|---|---|---|---|---|
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 58.9 | 54.6 | 63.1 | 40.2% | 1.00 |
| old+motion+reid/s2/argmax/m0.02/tau0.8 | 51.3 | 46.8 | 55.7 | 49.2% | 1.99 |
| old+motion+reid/s4/argmax/m0.02/tau0.8 | 41.7 | 37.5 | 45.9 | 60.4% | 3.92 |
| old+motion+reid/sa1-4/argmax/m0.02/tau0.8 | 51.9 | 47.1 | 56.8 | 48.6% | 1.36 |
| old+motion+reid/sa1-8/argmax/m0.02/tau0.8 | 51.2 | 46.5 | 55.9 | 49.7% | 1.36 |

Mac timing (informational): encode p50 40.8 ms, decode p50 8.3 ms
