# Approved rectangular Alternative A — frozen preparation

**Approved true disturbances: w_v=+0.45 native length units/s, w_omega=−0.005 rad/s, constant from t=0 through 20 s. Only dataset preparation is approved. Stage 2 has not been executed.**

## Frozen configuration and trajectory

The initial pose `[180,50,0]`, original eight landmarks, rectangular RTR commands/turn schedule, 20 s duration, 0.1 s scans, 0.025 s RK4 grid, native length units and seed 7 are unchanged. The original prior is `1e-3 I_3`; range/bearing noise standard deviations are 10 native units and 10°. The original squared alpha coefficients and validated per-phase increment-to-Qc mapping are retained. The original unlimited-range, 180° sensor, zero extrinsics, no occlusion/missed-detection model, cap of two observations, and legacy selection order are preserved. True disturbances are deterministic mean inputs, separately from the mapped stochastic process-noise assumption; no stochastic process noise is injected into truth.

Position departure from the original reconstructed rectangle: maximum **18.089391** and final **11.627421 native units**. Maximum heading departure is 5.729578° (0.1 rad). RK4 versus independent exact held-input flow has max absolute `[x,y,heading]` error `[1.946362090166076e-06, 3.8721983628420276e-06, 1.7763568394002505e-15]`, within the unchanged 1e-4 Stage 1 truth-validation threshold. The original noise-free sampled reference and reconstructed nominal path are preserved exactly.

![Alternative A trajectory](trajectory.png)

*Original rectangular reference, approved disturbed truth, original eight landmarks, and accumulated position departure. No EKF or MHE estimate is shown.*

## Visibility and measurement coverage

| Diagnostic | Alternative A |
| --- | --- |
| Scheduled scans | 200 |
| Selected visible IDs per scan, min–max | [2, 2] |
| Geometrically visible IDs before cap, min–max | [2, 6] |
| Empty scans | 0 |
| Total supplied observations / distinct IDs | 400 / 8 |
| First-ID births / repeated-ID correction opportunities | 8 / 392 |
| Selected bearing separation: min / median / max | 4.511° / 39.022° / 114.830° |
| Bearing separation: mean / p05 / p95 | 45.057° / 6.070° / 97.727° |
| Weak-bearing scans | 36 |
| Minimum distinct IDs / repeated-ID observations per five-second window | 4 / 94 |
| Worst window empty-scan count | 0 |

Weak-geometry intervals (inclusive scan times) are `[[4.1000000000000005, 5.0], [9.1, 9.8], [14.100000000000001, 15.0], [19.1, 19.8]]`. The unchanged diagnostic is fewer than two selected IDs or selected bearing separation below 10°. Birth/correction counts are deterministic known-ID opportunities, not executed EKF update statuses. All **151/151 windows** contain usable observations and repeated-ID opportunities: **True**. Window observations range 100–100; repeated-ID coverage ranges 0.940–1.000. This is a data-availability gate, not a proof of disturbance identifiability, valid optimizer trial regions or estimator success. Weak geometry is retained without altering the sensor, layout, disturbances or scan schedule. Every scan and window is recorded in [visibility.json](visibility.json).

![Visibility](visibility.png)

*Selected and geometric counts, first/repeated-ID opportunities, recorded IDs, and bearing separation. Shading marks the first five seconds; all scans remain in the dataset.*

![Window coverage](window_coverage.png)

*All five-second look-back windows ending at 5.0–20.0 s, with distinct IDs, empty scans, births, repeated IDs and weak geometry. No coefficient fit is run.*

## Determinism and estimator information boundary

The existing measurement recorder generates true-pose visibility and the original selection order, draws the same full eight-ID seed-7 Gaussian noise array at every scan, and records noisy range/bearing only for selected IDs. Alternative A visibility/selection is recomputed from its approved trajectory; the old scenario’s observation IDs are not substituted. The noise policy and covariance are unchanged. Repeated generation produces bitwise-identical arrays, configuration, diagnostics, per-array hashes, serialized compressed NPZ bytes and archive SHA-256 values. See [reproducibility.json](reproducibility.json).

[dataset.npz](dataset.npz) contains truth/map reference data for audit and plotting. **Future estimators must consume only [estimator_inputs.npz](estimator_inputs.npz)**, whose explicit allowlist contains commanded inputs/stages, times, process/measurement noise, noisy measurements, association IDs/masks/schedule and the robot prior. It contains no true landmark coordinates, true disturbances or truth poses. Creating this archive adds no estimator functionality.

## Projected runtime and remaining Stage 2 requirements

At the unchanged cadence, the experiment requires **151 full-window MHE fits**: 5.0 through 20.0 s inclusive. The previous continuous-visibility benchmark measured 21.233 s for its first update including cold preparation and 13.886 s for subsequent mean execution. The unscaled projection is **35.07 minutes** (first update + 150 subsequent means). Using its subsequent p95 of 20.105 s as a planning rate gives **50.62 minutes**, not a confidence interval or upper bound. No new optimization timing was collected. Eight slots with two selected observations differ from the previous 14-slot, 4–6-observation case; changed conditioning and optimizer iterations can change runtime. First-update time is not pure compilation, and all estimates exclude unmeasured rectangular execution costs. Checkpointing/resumability remains proposed work for the separately approved execution task.

The dataset passes its measurement-availability gate, but Stage 2 is **not execution-ready** until separately authorized adapter work and validation address:

1. **Phase-aware commands:** feed the saved interval-local stages to the existing prepared JAX path. A global right-continuous callback otherwise leaks the next phase into the previous RK4 endpoint. `rk4_slam_step` and `prepare_slam_window` support explicit stages; current arrival/moving-horizon wrappers do not yet expose all required wiring.
2. **Per-window Qc:** slice the saved per-interval intensity array consistently with each arrival/window. Retain the validated RTR increment-variance/phase-duration mapping; do not substitute a constant Qc or pass the full-run array unchanged into a shorter window.
3. **Independent arrivals and covariance:** preserve the zero-disturbance forward EKF and every robot–landmark/landmark–landmark cross-covariance, with no optimized MHE feedback into that filter.
4. **Boundary and birth accounting:** arrivals include observations through the boundary; replay consumes only strictly later rows. A birth initializes once without also contributing a correction innovation. Known IDs and slot/birth/update decisions remain fixed during each future fit.

No estimator equation, optimizer option, coefficient bound, arrival policy or warm-start implementation was changed or newly implemented in this preparation task.

## Validation and reproduction

Tests: `{'tests': 8, 'failures': 0, 'errors': 0, 'skipped': 0}`. All 1255 captured prior tracked/untracked files are unchanged, including the original Stage 1 and sensitivity outputs. Frozen hashes, saved-array trajectory metrics, the estimator-input allowlist and every visibility window are verified. Source revision: `b686ef72c329108f46aae439569952fc9ab0b79c`; source/input hashes are in [frozen_inputs.json](frozen_inputs.json). [Configuration](configuration.json), [trajectory metrics](trajectory_metrics.json), [runtime projection](runtime_projection.json), [validation](validation.json). All three figures have PNG and vector PDF versions.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.rectangular_alternative_a
python3 -B -m pytest -q tests/test_rectangular_alternative_a.py --junitxml=artifacts/rectangular_baseline/alternative_a/pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.rectangular_alternative_a --report-only
```

Completed/frozen inputs are verified and reused. For independent regeneration in a new directory, use `python3 -B -m benchmarks.rectangular_alternative_a --output /tmp/rectangular_alternative_a_reproduction`. Neither invocation has a Stage 2 execution path.

**STOPPED after Alternative A dataset preparation. Stage 2 and all MHE coefficient optimizations remain unapproved.**
