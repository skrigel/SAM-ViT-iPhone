# Tracking quality vs encoder stride (adaptive_stride_best)

DAVIS 2017 val, 61 objects, box start, app tracker (motion + re-ID), offline. Realized stride = camera frames per encoder run; Hz at 24 fps camera.

| policy | realized stride | encoder Hz | J&F | frames lost |
|---|---|---|---|---|
| fixed 1 | 1.00 | 24.0 | 59.5 | 39.0% |
| adaptive 1–4 | 1.35 | 17.8 | 53.1 | 46.7% |
| fixed 2 | 1.99 | 12.1 | 51.7 | 49.0% |
| fixed 4 | 3.92 | 6.1 | 41.4 | 61.1% |

Per sequence, a1-4 (best 4, worst 3):

| DAVIS sequence | J&F |
|---|---|
| car-roundabout | 95.3 |
| car-shadow | 95.1 |
| blackswan | 94.8 |
| dog | 90.5 |
| drift-straight | 28.1 |
| scooter-black | 14.5 |
| motocross-jump | 12.9 |
