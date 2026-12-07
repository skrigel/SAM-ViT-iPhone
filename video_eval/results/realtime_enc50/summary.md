# DAVIS 2017 val: realtime_enc50

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos, real-time sim 24.0 fps / enc 50.0 ms / dec 5.0 ms

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax/m0.02 | 33.0 | 29.4 | 36.5 | 70.8% |
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 37.4 | 33.9 | 40.9 | 66.7% |

Mac timing (informational): encode p50 41.0 ms, decode p50 8.4 ms
