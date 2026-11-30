# DAVIS 2017 val: reid_final

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 58.9 | 54.6 | 63.1 | 40.2% |
| old+motion+reid/s2/argmax/m0.02/tau0.8 | 51.3 | 46.8 | 55.7 | 49.2% |
| old+motion+reid/s4/argmax/m0.02/tau0.8 | 41.7 | 37.5 | 45.9 | 60.4% |

Mac timing (informational): encode p50 40.6 ms, decode p50 8.1 ms
