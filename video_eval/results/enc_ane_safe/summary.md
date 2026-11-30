# DAVIS 2017 val: enc_ane_safe

encoder `SAMImageEncoderANE.mlpackage` on ane, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0.02 | 55.9 | 51.3 | 60.4 | 43.0% |
| old+motion/s4/argmax/m0.02 | 37.5 | 33.1 | 41.9 | 65.0% |

Mac timing (informational): encode p50 35.0 ms, decode p50 14.2 ms
