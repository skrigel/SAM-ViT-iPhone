# DAVIS 2017 val: margin_motion

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old/s1/argmax/m0.02 | 49.4 | 44.5 | 54.3 | 52.2% |
| old/s1/argmax/m0.05 | 47.6 | 42.4 | 52.9 | 56.1% |
| old/s1/argmax/m0.1 | 37.8 | 32.3 | 43.2 | 66.7% |
| old/s1/argmax/m0.2 | 30.9 | 25.3 | 36.6 | 75.0% |
| old/s4/argmax/m0.02 | 36.1 | 31.4 | 40.7 | 67.5% |
| old/s4/argmax/m0.05 | 36.7 | 32.4 | 41.0 | 67.2% |
| old/s4/argmax/m0.1 | 32.9 | 28.5 | 37.4 | 71.4% |
| old/s4/argmax/m0.2 | 28.6 | 24.6 | 32.6 | 76.9% |
| old+motion/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion/s1/argmax/m0.05 | 49.1 | 44.6 | 53.7 | 52.0% |
| old+motion/s1/argmax/m0.1 | 36.0 | 30.1 | 41.9 | 68.8% |
| old+motion/s1/argmax/m0.2 | 30.4 | 25.1 | 35.7 | 74.8% |
| old+motion/s4/argmax/m0.02 | 37.7 | 33.5 | 41.9 | 64.1% |
| old+motion/s4/argmax/m0.05 | 37.1 | 33.0 | 41.2 | 66.7% |
| old+motion/s4/argmax/m0.1 | 32.7 | 28.5 | 36.8 | 71.6% |
| old+motion/s4/argmax/m0.2 | 28.5 | 24.5 | 32.4 | 76.7% |

Mac timing (informational): encode p50 41.8 ms, decode p50 8.3 ms
