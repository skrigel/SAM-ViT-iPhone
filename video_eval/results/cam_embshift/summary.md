# DAVIS 2017 val: cam_embshift

encoder `SAMImageEncoder.mlpackage` on gpu, decoder `SAMPromptDecoderFixed.mlpackage` on gpu, 30 videos

| config (tracker/stride/mask/margin) | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| old+motion/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion/s2/argmax/m0.02 | 47.7 | 43.6 | 51.8 | 52.6% |
| old+motion/s4/argmax/m0.02 | 37.7 | 33.5 | 41.9 | 64.1% |
| old+motion+cam/s1/argmax/m0.02 | 50.8 | 46.8 | 54.7 | 47.7% |
| old+motion+cam/s2/argmax/m0.02 | 44.4 | 40.4 | 48.3 | 54.6% |
| old+motion+cam/s4/argmax/m0.02 | 35.7 | 32.3 | 39.1 | 64.1% |
| old+motion+embshift/s1/argmax/m0.02 | 56.0 | 51.4 | 60.6 | 43.5% |
| old+motion+embshift/s2/argmax/m0.02 | 47.5 | 42.9 | 52.1 | 52.3% |
| old+motion+embshift/s4/argmax/m0.02 | 37.3 | 33.0 | 41.7 | 65.2% |
| old+motion+cam+embshift/s1/argmax/m0.02 | 50.8 | 46.8 | 54.7 | 47.7% |
| old+motion+cam+embshift/s2/argmax/m0.02 | 43.3 | 39.3 | 47.3 | 55.7% |
| old+motion+cam+embshift/s4/argmax/m0.02 | 35.6 | 32.2 | 38.9 | 63.9% |

Mac timing (informational): encode p50 84.6 ms, decode p50 18.4 ms
