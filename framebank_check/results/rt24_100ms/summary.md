# DAVIS 2017 val: frame bank in the app (rt24_100ms)

30 videos, 61 objects, real-time sim 24 fps / 100 ms per processed frame

| tracker | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| frame bank (Core ML, Swift) | 39.9 | 39.6 | 40.3 | 59.6% |

Worst objects: dogs-jump/2 5.5, car-roundabout/1 6.7, motocross-jump/2 6.9, car-shadow/1 8.2, shooting/1 11.6

Mac (1286 tracked frames, median ms): encoder 74.7, preprocess 0.4, maskbox 0.5, decoder 6.7, memory_encoder 11.2, memory_attention 62.5; total 156.2. Wall time 389 s.
