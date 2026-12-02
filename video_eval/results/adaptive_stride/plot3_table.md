# Tracking quality vs encoder stride (adaptive_stride)

DAVIS 2017 val, 61 objects, box start, app tracker (motion + re-ID), offline. Realized stride = camera frames per encoder run; Hz at 24 fps camera.

| policy | realized stride | encoder Hz | J&F | frames lost |
|---|---|---|---|---|
| fixed 1 | 1.00 | 24.0 | 58.9 | 40.2% |
| adaptive 1–4 | 1.36 | 17.7 | 51.9 | 48.6% |
| fixed 2 | 1.99 | 12.1 | 51.3 | 49.2% |
| fixed 4 | 3.92 | 6.1 | 41.7 | 60.4% |

Per sequence, a1-4 (best 4, worst 3):

| DAVIS sequence | J&F |
|---|---|
| car-roundabout | 95.3 |
| car-shadow | 95.0 |
| blackswan | 94.7 |
| cows | 89.2 |
| scooter-black | 16.4 |
| motocross-jump | 14.8 |
| drift-chicane | 2.4 |
