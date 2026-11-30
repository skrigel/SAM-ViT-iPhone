# DAVIS 2017 val: ablation_specks_enconly

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax | 49.4 | 44.5 | 54.3 | 52.2% |
| old/s2/argmax | 44.4 | 39.4 | 49.4 | 57.6% |
| old/s4/argmax | 36.1 | 31.4 | 40.7 | 67.5% |
| old+specks/s1/argmax | 45.8 | 40.9 | 50.8 | 56.8% |
| old+specks/s2/argmax | 40.0 | 34.9 | 45.0 | 63.4% |
| old+specks/s4/argmax | 34.5 | 29.7 | 39.2 | 69.7% |
| old+enconly/s1/argmax | 49.4 | 44.5 | 54.3 | 52.2% |
| old+enconly/s2/argmax | 41.0 | 35.6 | 46.4 | 62.0% |
| old+enconly/s4/argmax | 34.8 | 29.5 | 40.1 | 70.7% |

Mac timing (informational): encode p50 40.8 ms, decode p50 8.3 ms
