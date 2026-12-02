# DAVIS 2017 val: realtime_enc100

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos, real-time sim 24.0 fps / enc 100.0 ms / dec 5.0 ms

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax/m0.02 | 27.7 | 24.7 | 30.7 | 76.2% |
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 30.4 | 27.9 | 33.0 | 73.2% |

Mac timing (informational): encode p50 40.9 ms, decode p50 8.4 ms
