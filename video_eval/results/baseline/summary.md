# DAVIS 2017 val: baseline

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax | 49.4 | 44.5 | 54.3 | 52.2% |
| old/s1/mask0 | 45.5 | 39.8 | 51.3 | 58.4% |
| old/s2/argmax | 44.4 | 39.4 | 49.4 | 57.6% |
| old/s2/mask0 | 40.7 | 35.2 | 46.3 | 62.5% |
| old/s4/argmax | 36.1 | 31.4 | 40.7 | 67.5% |
| old/s4/mask0 | 34.0 | 28.7 | 39.3 | 70.6% |
| guarded/s1/argmax | 44.6 | 39.7 | 49.6 | 57.4% |
| guarded/s1/mask0 | 39.9 | 33.7 | 46.1 | 65.6% |
| guarded/s2/argmax | 40.2 | 34.6 | 45.8 | 63.9% |
| guarded/s2/mask0 | 37.3 | 30.5 | 44.0 | 69.1% |
| guarded/s4/argmax | 35.4 | 29.9 | 40.9 | 70.0% |
| guarded/s4/mask0 | 33.3 | 26.7 | 39.8 | 73.7% |

Mac timing (informational): encode p50 41.0 ms, decode p50 8.3 ms
