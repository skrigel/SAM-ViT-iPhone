# Plain tracker vs frame bank

## DAVIS 2017 val J&F by camera frames per encoder run

| tracker | frames per encoder run | J&F |
|---|---|---|
| plain, fixed 1 | 1.00 | 59.5 |
| plain, fixed 2 | 1.99 | 51.7 |
| plain, fixed 4 | 3.92 | 41.4 |
| plain, adaptive 1–4 | 1.35 | 53.1 |
| frame bank, offline | 1.00 | 70.0 |
| frame bank, real-time sim 50 ms/frame | 2.00 | 47.8 |
| frame bank, real-time sim 100 ms/frame | 2.99 | 39.9 |
| frame bank, real-time sim 150 ms/frame | 4.00 | 34.2 |

## iPhone 17 Pro, 30 Hz camera (medians over frames where the encoder ran; per second = summed over active video)

| tracker | encoder chip | frames per encoder run | frames handled/s | ms per frame: encoder / decoder (+memory) / other | ms of compute per second of video: encoder / decoder / other |
|---|---|---|---|---|---|
| fixed 1 | Neural Engine | 1.15 | 26.2 | 26.7 / 9.1 / 1.8 | 696 / 241 / 64 |
| fixed 2 | Neural Engine | 1.97 | 30.1 | 24.8 / 8.8 / 2.0 | 393 / 270 / 41 |
| fixed 4 | Neural Engine | 3.95 | 29.6 | 35.2 / 15.3 / 2.8 | 264 / 401 / 35 |
| adaptive 1–4 | Neural Engine | 1.40 | 27.0 | 27.5 / 9.3 / 1.8 | 587 / 275 / 53 |
| frame bank | GPU | 3.00 | 10.0 | 53.5 / 36.8 / 0.9 | 572 / 429 / 13 |
