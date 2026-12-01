# Continuous-visibility EKF versus moving-window MHE

Seed 7; one frozen static layout; **38 full-window fits**, projected starts only. Position RMSE is 0.20589 m (EKF) and 0.30875 m (MHE). All accuracy metrics use the same 38 scheduled scans from 5.0 through 8.7 s. MHE improves both current-disturbance RMSEs but worsens position, heading, and matched-landmark RMSE. This is one deterministic comparison, not Monte Carlo evidence.

## Geometry and configuration

The 14 static landmarks form seven pairs at ±1.8 m from stations along the driven arc. The layout and immutable dataset were frozen before either estimator ran. All 87 scans have 4–6 visible IDs; empty scans: 0. Minimum bearing span: 79.05°; minimum best-triple adjacent separation: 25.58°. Visible ranges: 1.80–5.93 m. The pre-fit geometry thresholds were ≥3 visible IDs, ≥60° bearing span, and ≥20° best-triple adjacent separation. Every comparison scan has at least 4 previously observed IDs.

The unchanged sensor covers 0.2–6 m and 180°, with zero extrinsics, no occlusion or probabilistic missed detections. Visibility uses simulator truth before full-slot seeded measurement noise. Commands are [1 m/s, 0.2 rad/s], and injected disturbances [+0.15 m/s, −0.05 rad/s] start at t=0. Duration 8.75 s; cubic splines, M=4, L=5 s; RK4 0.025 s; scans every 0.1 s; capacity 16. The pose prior is diag(0.05², 0.05², (2°)²); range/bearing noise is diag(0.05², (1°)²); Qc=diag(0.01, 0.0025), with no stochastic truth process-noise injection. These match the prior window-policy constant case. [Configuration](configuration.json), [frozen input hashes/revision](frozen_inputs.json), [per-scan audit](visibility.json).

## Paired results

| Metric · common interval 5.0–8.7 s | EKF (B) | MHE (C) |
| --- | ---: | ---: |
| Position RMSE (m) | 0.20589 | 0.30875 |
| Wrapped heading RMSE (rad) | 0.02465 | 0.03738 |
| Matched landmark RMSE (m) | 0.19957 | 0.29665 |
| Current linear disturbance RMSE (m/s) | 0.15000 | 0.06141 |
| Current angular disturbance RMSE (rad/s) | 0.05000 | 0.03752 |
| Matched map IDs / 14; pooled coverage | 11–14; 89.3% | 11–14; 89.3% |
| Known-association correctness / consumed | 100% / 100% | 100% / 100% |
| Optimizer success; projected gtol met | — | 38/38; 0/38 |
| Optimizer iterations / function calls | — | 2433 / 2691 |
| Steady update mean / p95 (s) | 0.00042 / 0.00043 | 13.886 / 20.105 |
| First MHE update incl. cold preparation (s) | — | 21.233 |

Landmark RMSE pools matched active ID/time pairs in the original prior-anchored frame, without fitted alignment. Map coverage divides matched pairs by 14 layout IDs × 38 scans. Known-ID updates consume 195 corrections and 3 births from 198 supplied observations in the comparison interval; correction coverage is 98.48% and total consumption is 100%. IDs convey association only; truth coordinates and disturbances never enter the estimator interfaces.

The zero-disturbance forward EKF supplies full independent arrivals, including cross-covariances. Boundary observations belong to the arrival; replay uses only strictly later rows. Birth observations are consumed once and excluded from innovation cost. Only terminal optimized states and terminal spline evaluations enter causal plots and metrics. Before 5 s only the forward EKF is reported. All numerical equations, the innovation quadratic, bounds ±0.5, optimizer DEFAULT_OPTIONS, validity checks, and arrival policy are unchanged.

![Trajectory and landmark map](trajectory_map.png)

**A.** True/estimated trajectories and final maps at 8.7 s; dotted startup precedes MHE. The second panel enlarges the common trajectory interval with equal spatial scaling. Landmark crosses are truth; blue triangles/orange circles are EKF/MHE estimates. No uncertainty ellipses are shown.

![Position and heading errors](pose_errors.png)

**B.** Position norm and signed wrapped heading error at identical physical timestamps; RMSE excludes startup.

![Current disturbance estimates](current_disturbances.png)

**C.** Injected truth, EKF zero-input assumption, and the current MHE estimate from each window endpoint. No retrospective interior reconstruction is substituted.

![Visibility and corrections](visibility_corrections.png)

**D.** Distinct visible IDs, actual current-scan corrections, and births. Orange markers start at 5 s; they count endpoint-scan observations, not all corrections replayed in each window.

![Compact metrics](metrics_table.png)

**E.** Compact meeting table. All five figures also have vector PDF versions with matching basenames.

## Runtime, validation, and limits

The first MHE update costs 21.233 s including cold program preparation. The remaining 37 updates average 13.886 s (p95 20.105 s). Explicit trace/lower/compile totals are 2.641 / 1.305 / 3.722 s, nested inside these totals. Total MHE update computation is 535.033 s. The forward history takes 0.826 s including compilation and validation; the separate dynamic-scan profile explicitly compiles in 0.506 s. Its warm synchronized update timing excludes data preparation and history copies; MHE update timing includes window/basis/program preparation, checks, optimization, and final replay. Dataset generation, diagnostic profiling, covariance-summary audits, checkpoint writes, and plotting are excluded from MHE update timing. The host projection/clipping operation is outside the existing engine timer. These different timing boundaries are retained.

Fits report SciPy success in 38/38 windows; projected-gradient gtol is met in 0/38; invalid trials: 0; clipped starts: 35/38. Termination reasons: ['CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH']. All reference-gradient and candidate-validity checks remain active. The 0.1 s scan deadline is met in 0/38 fits. A serial solve queue accumulates up to 531.33 s of lag, even ignoring forward-filter latency. These estimates are causal in measurement timestamps, not available online by their scan deadlines. The first window starts at zero coefficients; later starts use the preserved projection and clipping. Programs are compiled cold on the first fit and reused; shifted coefficients are a separate warm-start mechanism.

Continuous visibility removes observation gaps but does not prove input identifiability or guarantee improved accuracy. Lower innovation cost and solver success do not prove truth accuracy, first-order stationarity, or a global optimum. Any EKF covariance is conditional on fitted coefficients and excludes their uncertainty. This single in-family constant-disturbance run has overlapping windows and no statistical confidence intervals. No additional policy, seed, zero-start comparison, tuning, or runtime refactor was performed.

Saved-array verification passes for terminal states, current inputs, matched metrics, masks, births, arrivals, frozen inputs, and unchanged optimizer settings. Tests: `{'tests': 54, 'failures': 1, 'errors': 0, 'skipped': 0, 'known_legacy_failure': 'test_recorded_visibility_precedes_noise_and_regression_is_preserved', 'diagnosis': 'legacy_regeneration_diagnostic.json', 'final_focused_tests': {'tests': 8, 'failures': 0, 'errors': 0, 'skipped': 0}}`. All 1094 captured prior tracked files remain unchanged. The final full suite was not rerun: this task adds layout/reporting code only, and focused plus relevant existing estimator/accounting regressions were run. See [stdout](pytest_stdout.txt), [XML](pytest.xml), [validation](validation.json), and [summary](summary.json).

One unchanged legacy regression fails its exact equality assertion when regenerating the archived **smooth** Stage 4C dataset: truth differs by at most 1.78e-15 and measurements by 5.33e-15. Constant data reproduce bit for bit, current repeated generation is exact, and masks/maps/covariances are unchanged. The same failure occurs in isolation. Historical records use macOS 14.7.6; this run uses macOS 27.2.1. A changed math/runtime environment is plausible, but its cause has not been isolated further. The legacy assertion, tolerances, source, and archived data were not changed. The other 52 tests in the combined run passed; the final eight scenario/reporting tests also pass. See [roundoff diagnosis](legacy_regeneration_diagnostic.json), [isolated failure](legacy_isolated_stdout.txt), and [final focused output](focused_stdout.txt).

## Reproduction

Starting source revision: `b686ef72c329108f46aae439569952fc9ab0b79c`. Numerical-run source hashes and environment are in [run.json](run.json); the final reporting-source hash is in [summary.json](summary.json). The sibling uniform_development spline library is unchanged. Run from the repository root with the existing built extension:

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.continuous_visibility --prepare-only
python3 -B -m pytest -q tests/test_continuous_visibility.py tests/test_moving_horizon.py tests/test_prepared_slam.py tests/test_slam_visibility.py tests/test_window_policies.py --junitxml=artifacts/continuous_visibility/pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.continuous_visibility
python3 -B -m benchmarks.continuous_visibility --report-only
```

The final command reads checkpoints and never reruns optimization. A completed run is reused by default; partial fits are preserved and require inspection before resumption. For a fresh reproduction, pass `--output /tmp/continuous_visibility_reproduction` to the preparation/run commands. No previous artifact directory is overwritten. Final Monte Carlo, broader scenarios, nearest-neighbor comparisons and Victoria Park remain separate validation gates.
