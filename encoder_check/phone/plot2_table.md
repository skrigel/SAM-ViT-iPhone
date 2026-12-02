# Energy per encoder pass on iPhone 17 Pro

Trace PowerProfiler_26-12-02_154547_to_26-12-02_160031_001.atrc; benchmark energy_benchmark-20261202-154550.csv. Idle baseline 2.48 %/hr (409 mW); battery 16.45 Wh. Energy = whole-phone power above idle x time / passes, so it includes the CPU and memory work of each pass, not only the chip.

| Encoder, chip | rounds | power %/hr | added W | passes/s | mean ms | mJ per pass | mIoU |
|---|---|---|---|---|---|---|---|
| Stock, GPU | 2 | 60.1 / 43.8 | 9.48 / 6.80 | 61 / 51 | 17.9 | 155 / 133 (mean 144) | 63.5 |
| Stock, Neural Engine | 2 | 41.3 / 39.2 | 6.38 / 6.04 | 101 / 100 | 9.9 | 63 / 60 (mean 62) | 14.2 |
| ANE-safe, Neural Engine | 2 | 39.5 / 37.5 | 6.09 / 5.77 | 59 / 58 | 17.1 | 104 / 100 (mean 102) | 74.6 |
| ANE-safe, GPU | 2 | 49.1 / 50.8 | 7.67 / 7.95 | 55 / 53 | 18.5 | 140 / 149 (mean 145) | 74.5 |

The corrected Neural Engine encoder uses 1.4x less energy per pass than the stock GPU encoder (102 vs 144 mJ, 29% less), at 74.6 vs 63.5 mIoU.
