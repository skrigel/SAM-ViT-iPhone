# DAVIS 2017 val: small_margin_motion

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0 | 36.2 | 31.2 | 41.2 | 68.3% |
| old+motion/s1/argmax/m0.01 | 47.6 | 43.0 | 52.3 | 54.2% |
| old+motion/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion/s4/argmax/m0 | 31.4 | 26.3 | 36.6 | 74.8% |
| old+motion/s4/argmax/m0.01 | 34.7 | 30.2 | 39.2 | 69.2% |
| old+motion/s4/argmax/m0.02 | 37.7 | 33.5 | 41.9 | 64.1% |

Mac timing (informational): encode p50 41.6 ms, decode p50 11.9 ms
