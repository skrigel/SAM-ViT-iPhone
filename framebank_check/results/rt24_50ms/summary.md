# DAVIS 2017 val: frame bank in the app (rt24_50ms)

30 videos, 61 objects, real-time sim 24 fps / 50 ms per processed frame

| tracker | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| frame bank (Core ML, Swift) | 47.8 | 46.7 | 48.9 | 48.2% |

Worst objects: car-roundabout/1 4.6, dogs-jump/2 5.4, car-shadow/1 6.4, kite-surf/2 9.6, shooting/1 13.0

Mac (1942 tracked frames, median ms): memory_encoder 10.9, preprocess 0.3, memory_attention 61.6, encoder 73.8, decoder 6.1, maskbox 0.4; total 153.1. Wall time 2226 s.
