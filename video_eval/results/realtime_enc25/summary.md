# DAVIS 2017 val: realtime_enc25

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos, real-time sim 24.0 fps / enc 25.0 ms / dec 5.0 ms

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax/m0.02 | 45.3 | 40.6 | 50.0 | 55.3% |
| old+motion+reid/s1/argmax/m0.02/tau0.8 | 52.9 | 48.8 | 57.1 | 45.6% |

Mac timing (informational): encode p50 41.2 ms, decode p50 8.7 ms
