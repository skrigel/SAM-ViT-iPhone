# DAVIS 2017 val: frame bank in the app (rt24_150ms)

30 videos, 61 objects, real-time sim 24 fps / 150 ms per processed frame

| tracker | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| frame bank (Core ML, Swift) | 34.2 | 34.2 | 34.3 | 68.0% |

Worst objects: motocross-jump/2 3.2, dogs-jump/2 4.1, lab-coat/1 8.6, car-roundabout/1 8.7, car-shadow/1 9.9

Mac (955 tracked frames, median ms): memory_attention 63.6, memory_encoder 11.3, encoder 75.9, decoder 7.3, maskbox 0.4, preprocess 0.4; total 158.9. Wall time 1282 s.
