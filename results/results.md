# Results

Mean over the two training seeds, averaged per patient, on the 49 validation patients.
Free-running forecasts: the model sees the state history once and then feeds itself.
The held-out test patients have never been scored.

## BIS error (points, lower is better)

| Model | 10 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| Nothing changes (last value) | 2.686 | 3.705 | 4.140 | 6.600 |
| Average of the last 30 s | 2.875 | 3.460 | 3.917 | 6.363 |
| Supervised, no EEG spectra | 3.060 | 3.628 | 4.038 | 5.344 |
| Supervised, with EEG | 2.993 | 3.640 | 3.941 | 5.078 |
| Autoencoder | 2.746 | 3.643 | 3.961 | 5.051 |
| JEPA, no EEG spectra | 2.981 | 3.562 | 3.944 | 5.267 |
| JEPA, no planned doses | 3.016 | 3.623 | 3.916 | 5.287 |
| JEPA | 3.027 | 3.642 | 3.937 | 5.097 |
| JEPA + pump equation | 3.020 | 3.644 | 3.939 | 5.080 |

## EEG spectral distance (dB, lower is better)

| Model | 10 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| Nothing changes (last value) | 2.841 | 2.888 | 2.904 | 3.177 |
| Average of the last 30 s | 2.350 | 2.366 | 2.404 | 2.700 |
| Supervised, no EEG spectra | 3.273 | 3.313 | 3.347 | 3.547 |
| Supervised, with EEG | 2.295 | 2.298 | 2.325 | 2.601 |
| Autoencoder | 2.243 | 2.262 | 2.294 | 2.557 |
| JEPA, no EEG spectra | 3.158 | 3.158 | 3.174 | 3.366 |
| JEPA, no planned doses | 2.283 | 2.283 | 2.311 | 2.566 |
| JEPA | 2.284 | 2.283 | 2.310 | 2.572 |
| JEPA + pump equation | 2.283 | 2.282 | 2.310 | 2.573 |

## Agreement with the observed BIS (CCC, higher is better)

| Model | 10 s | 30 s | 60 s | 300 s |
|---|---|---|---|---|
| Nothing changes (last value) | 0.721 | 0.568 | 0.493 | 0.283 |
| Average of the last 30 s | 0.674 | 0.582 | 0.492 | 0.300 |
| Supervised, no EEG spectra | 0.652 | 0.554 | 0.467 | 0.404 |
| Supervised, with EEG | 0.673 | 0.559 | 0.489 | 0.430 |
| Autoencoder | 0.720 | 0.562 | 0.491 | 0.428 |
| JEPA, no EEG spectra | 0.660 | 0.563 | 0.474 | 0.406 |
| JEPA, no planned doses | 0.660 | 0.559 | 0.490 | 0.410 |
| JEPA | 0.663 | 0.557 | 0.489 | 0.435 |
| JEPA + pump equation | 0.665 | 0.557 | 0.489 | 0.437 |

Per-seed values are in `seed_summary.csv`, every patient-level score in `metrics.csv`,
and the comparison family with its intervals in `paired_comparisons.csv`.
