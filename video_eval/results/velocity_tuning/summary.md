# DAVIS 2017 val: velocity_tuning

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0.02/vs0.3/vd0.5 | 55.7 | 50.8 | 60.6 | 44.2% |
| old+motion/s1/argmax/m0.02/vs0.3/vd0.7 | 55.3 | 50.6 | 60.1 | 44.2% |
| old+motion/s1/argmax/m0.02/vs0.3/vd1 | 51.6 | 47.0 | 56.3 | 48.2% |
| old+motion/s1/argmax/m0.02/vs0.5/vd0.5 | 56.0 | 51.5 | 60.5 | 43.6% |
| old+motion/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion/s1/argmax/m0.02/vs0.5/vd1 | 53.7 | 49.4 | 58.0 | 45.9% |
| old+motion/s1/argmax/m0.02/vs0.8/vd0.5 | 55.8 | 51.5 | 60.0 | 43.5% |
| old+motion/s1/argmax/m0.02/vs0.8/vd0.7 | 54.8 | 50.7 | 58.9 | 44.4% |
| old+motion/s1/argmax/m0.02/vs0.8/vd1 | 52.2 | 48.2 | 56.3 | 47.2% |
| old+motion/s1/argmax/m0.02/vs1/vd0.5 | 55.3 | 50.9 | 59.7 | 43.9% |
| old+motion/s1/argmax/m0.02/vs1/vd0.7 | 53.6 | 49.6 | 57.7 | 46.2% |
| old+motion/s1/argmax/m0.02/vs1/vd1 | 50.4 | 46.5 | 54.3 | 49.1% |

Mac timing (informational): encode p50 93.4 ms, decode p50 17.0 ms
