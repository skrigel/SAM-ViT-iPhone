# DAVIS 2017 val: reid

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion+reid/s1/argmax/m0.02/tau0.7 | 58.1 | 53.7 | 62.5 | 41.2% |
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 59.7 | 55.4 | 64.1 | 39.6% |
| old+motion+reid/s1/argmax/m0.02/tau0.9 | 59.1 | 54.6 | 63.6 | 40.6% |
| old+motion+reid/s4/argmax/m0.02/tau0.7 | 41.1 | 36.9 | 45.3 | 61.1% |
| old+motion+reid/s4/argmax/m0.02/tau0.8 | 42.4 | 38.2 | 46.7 | 60.0% |
| old+motion+reid/s4/argmax/m0.02/tau0.9 | 41.3 | 37.2 | 45.3 | 61.1% |

Mac timing (informational): encode p50 98.2 ms, decode p50 25.5 ms
