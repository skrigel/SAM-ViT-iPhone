# Stride policies on the iPhone 17 Pro (ANE-safe encoder on the Neural Engine, 30 Hz camera)

Pauses over 0.3 s left out. Realized stride = camera frames per encoder run. J&F is the offline DAVIS value from plot 3 (the phone has no ground truth).

| policy | realized stride (phone) | realized stride (DAVIS) | DAVIS J&F | encoder runs/s | encoder ms p50 (p10–p90) | decoder ms p50 | frames handled/s | frames dropped |
|---|---|---|---|---|---|---|---|---|
| fixed 1 | 1.15 | 1.00 | 59.5 | 26.2 | 26.7 (22.6–31.4) | 9.1 | 26.2 | 217 |
| fixed 2 | 1.97 | 1.99 | 51.7 | 15.2 | 24.8 (23.5–29.5) | 8.9 | 30.1 | 10 |
| fixed 4 | 3.95 | 3.92 | 41.4 | 7.6 | 35.2 (32.4–37.3) | 12.5 | 29.6 | 14 |
| adaptive 1–4 | 1.40 | 1.35 | 53.1 | 21.4 | 27.5 (23.2–32.2) | 9.5 | 27.0 | 167 |
