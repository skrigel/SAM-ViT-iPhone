# DAVIS 2017 val: enc_stock_on_ane

encoder `SAMImageEncoder.mlpackage` on ane, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0.02 | 7.7 | 9.5 | 5.9 | 99.4% |
| old+motion/s4/argmax/m0.02 | 9.5 | 11.4 | 7.6 | 99.2% |

Mac timing (informational): encode p50 23.1 ms, decode p50 37.7 ms
