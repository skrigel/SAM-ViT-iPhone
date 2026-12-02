# DAVIS 2017 val: frame bank in the app (offline)

30 videos, 61 objects, offline

| tracker | J&F | J | F | frames lost (IoU<0.5) |
|---|---|---|---|---|
| frame bank (Core ML, Swift) | 70.0 | 65.8 | 74.2 | 26.7% |

Worst objects: car-roundabout/1 1.3, car-shadow/1 2.6, motocross-jump/1 6.4, dogs-jump/2 7.1, scooter-black/1 8.3

Mac (3923 tracked frames, median ms): decoder 6.2, encoder 74.0, memory_encoder 10.9, preprocess 0.3, memory_attention 61.8, maskbox 0.4; total 153.7. Wall time 2593 s.
