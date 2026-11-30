# DAVIS 2017 val: ablation_s1

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax | 49.4 | 44.5 | 54.3 | 52.2% |
| guarded/s1/argmax | 44.6 | 39.7 | 49.6 | 57.4% |
| guarded-noanchor/s1/argmax | 44.8 | 39.8 | 49.8 | 57.4% |
| guarded-nojump/s1/argmax | 44.6 | 39.7 | 49.6 | 57.4% |
| guarded-noblob/s1/argmax | 47.7 | 42.9 | 52.5 | 53.8% |
| old+blob/s1/argmax | 44.8 | 39.8 | 49.8 | 57.4% |
| old+anchor/s1/argmax | 47.7 | 42.9 | 52.5 | 53.8% |
| old+jump/s1/argmax | 49.4 | 44.5 | 54.3 | 52.2% |

Mac timing (informational): encode p50 41.4 ms, decode p50 9.3 ms
