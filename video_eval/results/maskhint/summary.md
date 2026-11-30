# DAVIS 2017 val: maskhint

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderMask.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion/s4/argmax/m0.02 | 37.7 | 33.5 | 41.9 | 64.1% |
| old+motion+maskhint/s1/argmax/m0.02 | 46.3 | 42.1 | 50.4 | 54.9% |
| old+motion+maskhint/s4/argmax/m0.02 | 35.3 | 31.0 | 39.6 | 67.8% |

Mac timing (informational): encode p50 170.9 ms, decode p50 21.0 ms
