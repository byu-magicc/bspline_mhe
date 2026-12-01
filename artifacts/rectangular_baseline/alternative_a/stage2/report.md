# Rectangular Alternative A — single paired Stage 2 comparison

**151/151 fits completed. Frozen seed-7 inputs and all approved experimental settings are unchanged. This is one deterministic known-association B/C experiment, not statistical evidence of superiority.**

## Configuration and validation gate

Alternative A uses constant true `[w_v,w_omega]=[+0.45,−0.005]` in native length units/s and rad/s over 20 s. Initial pose `[180,50,0]`, original eight landmarks, RTR commands, unlimited-range 180° sensor capped at two observations, 0.1 s scans, 0.025 s RK4, original prior and noise mapping are retained. The spline is uniform/unclamped cubic, M=4, L=5 s, 14 coefficients bounded by ±0.5. The innovation quadratic, L-BFGS-B options, validity/reference-gradient checks and projected warm-start policy are unchanged. First coefficients start at zero; subsequent starts use the existing overlap projection and clipping.

Source revision: `b686ef72c329108f46aae439569952fc9ab0b79c` plus the hashed working-tree sources in [execution_identity.json](execution_identity.json). The later explicit Stage 2 approval supersedes the historical preparation-only approval metadata without rewriting any frozen input. Both estimators consume only the original [estimator_inputs.npz](../estimator_inputs.npz) and non-truth algorithm settings. True poses, map coordinates and disturbances are used only in the isolated required propagation diagnostic and post-estimation metrics/plots; they never set priors, coefficients or associations.

Adapters add explicit interval-local command stages to the existing filter/arrival/moving-window path and allow/slice per-interval Qc through the prepared objective. Shared-Qc/callback behavior is preserved. Explicit interval inputs require boundaries on the saved grid; no interpolation across a command jump is invented. Every intensity uses the unchanged covariance validity checks. The structural preservation regression normalizes only the two exact new intensity-access/validation calls, while still comparing all EKF and objective arithmetic.

The mandatory no-optimization gate passed **51 tests**, with no failures/errors/skips. Nominal propagation matches the saved reference exactly; disturbed propagation differs by at most 2.711e-20. All 151 windows were checked for exact timestamps, observations, masks, stages and Qc slices. Zero-coefficient replays at 5, 10, 15 and 20 s match the independent forward history including full covariance and metadata. Future-measurement perturbations leave earlier arrivals unchanged. Boundary posterior observations are excluded from replay, first-ID births initialize once without correction cost, and nonzero candidate replay leaves the forward arrivals unchanged. Float64 gradients for all 14 coefficients at t=10 s agree with central differences (step 1e-5, rtol=2e-5, atol=2e-6). [Gate record](preoptimization_validation.json), [test output](preoptimization_pytest_stdout.txt).

## Accuracy at identical causal scan timestamps

All primary accuracy metrics use the same **151 timestamps from 5.0 through 20.0 s inclusive**. MHE uses only each optimized window’s terminal posterior and right-endpoint spline evaluation. There is no retrospective interior-window substitution or post-hoc frame alignment. Before 5 s only the forward EKF is reported. Map RMSE pools the same matched active landmark/time pairs equally; coverage uses eight true IDs per timestamp.

| Metric | Forward EKF B | Causal MHE C |
| --- | ---: | ---: |
| Position RMSE [native units] | 7.05900 | 23.77206 |
| Wrapped heading RMSE [deg] | 2.09121 | 5.46927 |
| Matched map RMSE [native units] | 9.44669 | 21.86973 |
| Matched map coverage [landmark × time] | 97.3% | 97.3% |
| Current linear bias RMSE [native units/s] | 0.45000 | 0.58900 |
| Current angular bias RMSE [rad/s] | 0.005000 | 0.157104 |
| Known correction-ID correctness / consumption | 100% / 400 of 400 | 100% / 302 of 302 current |
| SciPy success | — | 151 / 151 |
| Projected gradient ≤ 1e−6 | — | 25 / 151 |
| Iterations: total / mean | — | 6157 / 40.8 |
| Function calls: total / mean | — | 6833 / 45.3 |
| First prepared update [s] | 1.0647 | 16.625 |
| Subsequent update mean / p95 [s] | 0.0022 / 0.0023 | 6.252 / 8.998 |
| 0.1 s update deadlines met | 199 / 200 | 0 / 151 |

Matched map coverage is 1175/1208 landmark/time pairs (97.27%); both final maps contain all eight IDs. Final map RMSE is 6.42268 / 6.52396 native units (B/C).

![Trajectory and final maps](trajectory_map.png)

*Equal spatial scales. Dotted blue marks EKF-only startup; the MHE line connects causal terminal reports.*

![Position and wrapped heading errors](pose_errors.png)

![Current disturbances](current_disturbances.png)

*Current estimates use b(4) at sigma=L=5 s, independently checked by the cubic endpoint stencil [1/6, 2/3, 1/6]. They are not interior reconstructions.*

## Observation consumption and optimizer diagnostics

The original sensor supplies 400 noisy observations over 200 scans, with two IDs per scan, no empty scans, eight births and 392 corrections in B. Every known-ID correction is correct and every requested record is consumed. C consumes 15100 observations in its 151 overlapping window replays (214 birth terms and 14886 correction terms). At its 151 current output scans it consumes 302 observations: 2 births and 300 corrections. Window totals deliberately repeat records across separate fits and must not be interpreted as additional independent measurements. All birth terms are excluded from J. Weak selected-bearing intervals remain 4.1–5.0 s, 9.1–9.8 s, 14.1–15.0 s, 19.1–19.8 s; the <10° diagnostic labels geometry, not observability.

![Visibility and actual correction/birth accounting](observation_accounting.png)

*Gray background marks startup; pale orange marks weak bearings. Supplied records and actual consumed birth/correction statuses are distinct series. MHE accounting shows current rows, not pooled overlap totals.*

SciPy reports success for **151/151** fits; **25/151** meet the existing projected-gradient threshold of 1e-6. These are separate criteria. Projected-gradient infinity norms range 1.149e-07–2.526e-04. Termination messages: `{'CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL': 25, 'CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH': 126}`. There are no invalid trials. 139 initial projections require clipping; 1351 fitted coefficient entries lie at a bound across all fits. Full trial histories, reference-gradient errors, function counts and termination details are saved in each checkpoint’s `fit.json`.

## Runtime and availability

The sum of measured MHE updates is **15.91 minutes**, versus the Stage 1 **35.07-minute** mean-rate projection (ratio 0.454). The first update takes 16.625 s; subsequent mean/p95 is 6.252/8.998 s. Explicit pure compilation totals 3.757 s; trace+lower+compile by program kind is `{'evaluation': 0.8853460820246255, 'value_gradient': 3.3710169999976642, 'reference': 3.548728542009485}`. Host window preparation totals 0.726 s. Optimizer execution totals 719.266 s; checked separate value/gradient calls total 542.495 s for initial and optimization bridge calls; separately timed reference checks and pair warmups are excluded from that subtotal. First update time includes more than compilation. Update latency includes preparation, solver checks/solve and terminal replay, and excludes checkpoint I/O, full-history covariance audit and report generation. The execution session including checkpoints and validation costs takes 16.03 minutes.

Baseline B’s independent full replay, including cold compilation/checks, takes 0.840 s. Its chronological prepared single-scan profile has first latency 1.0647 s and subsequent mean/p95 0.0022/0.0023 s; 199/200 scan budgets are met. This is a replay latency measurement, not an end-to-end deployed system guarantee.

MHE meets **0/151** 0.1 s deadlines. Causality in measurement timestamps does not imply availability at those timestamps. A hypothetical serial queue starting the first solve at t=5 s and using measured update costs would finish the t=20 s result at approximately 959.5 s, excluding checkpoint/report overhead. The experiment ran offline; this queue is an availability illustration, not a measured online schedule.

## Motion, geometry and interpretation

| Scan group on common interval | Scans | B/C position RMSE [native units] | B/C heading RMSE [deg] |
| --- | ---: | ---: | ---: |
| straight-command endpoints | 145 | 7.0394 / 23.9197 | 2.1020 / 5.5266 |
| turn-command endpoints | 6 | 7.5166 / 19.8734 | 1.8119 / 3.8320 |
| weak selected bearings | 27 | 6.1905 / 10.4756 | 2.1982 / 4.5646 |

Turn labels refer to scans ending an original mixed RTR command; straight labels include weak-bearing scans, so the weak group overlaps the motion groups. C has higher errors in all three groups; its weak-bearing position RMSE is lower than its all-straight RMSE in this realization, so instantaneous bearing weakness alone does not predict the largest errors. Each five-second optimization spans multiple command phases, and weak instantaneous bearings do not summarize the full window. Angular mismatch accumulates into position/heading, while the prior sensitivity analysis found weak linear-bias information. Unknown-map and arrival uncertainty can absorb the mismatch. These associations between error, turns and bearing geometry do not identify a causal mechanism or prove coefficient identifiability.

For this fixed realization, C has higher position RMSE and higher heading RMSE than B. Its current linear/angular disturbance RMSE is 0.58900 native units/s / 0.157104 rad/s, compared with the zero assumption’s 0.45 / 0.005. Objective minimization and SciPy success do not establish disturbance accuracy. Active bounds and frequent clipping are observed. Weak disturbance information, terminal spline directions and state/map coupling are possible contributors; this run does not isolate the cause. Conditional EKF covariances exclude coefficient uncertainty; covariance validity does not establish calibration. No statistical superiority, Monte Carlo reliability, NN-association result or real-time MHE capability is claimed.

![Compact metrics](metrics_table.png)

## Artifacts, validation and reproduction

All 151 checkpoints verify their original input/source hashes. All posterior histories satisfy the existing 1e-10 covariance symmetry/PSD validity checks. 1274 prior files remain byte-for-byte unchanged; the four authorized adapter/structural-test source edits are listed in [validation.json](validation.json). Post-estimation focused tests: `{'tests': 6, 'failures': 0, 'errors': 0, 'skipped': 0}`. The legacy floating-point regression is unchanged. [Metrics](summary.json), [plot arrays](plot_data.npz), [forward EKF](forward.npz), [per-fit checkpoints](checkpoints/), [baseline latency profile](baseline_profile.json), [runtime sessions](sessions.json), [execution identity](execution_identity.json). Every figure has PNG and vector PDF versions. Reporting uses saved arrays and never refits.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.rectangular_stage2_validation
python3 -B -m pytest -q tests/test_rectangular_stage2.py tests/test_prepared_slam.py tests/test_slam.py tests/test_slam_window_b.py tests/test_moving_horizon.py -k 'not scheduled_empty_scan_is_optimized_and_reported_deterministically and not seed7_truth_visibility_and_schedule_are_reproducible' --junitxml=artifacts/rectangular_baseline/alternative_a/stage2/preoptimization_pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.rectangular_stage2
python3 -B -m pytest -q tests/test_rectangular_stage2_reporting.py --junitxml=artifacts/rectangular_baseline/alternative_a/stage2/postvalidation_pytest.xml -o junit_family=legacy
# An interrupted run requires explicit --resume; completed fits are verified and skipped.
python3 -B -m benchmarks.rectangular_stage2 --report-only
```

Completed execution is idempotent: the run command verifies completed checkpoints without rerunning fits. A source/input mismatch or recorded numerical failure stops execution. Checkpoints are committed atomically; a partial write is preserved for inspection.

**STOPPED after this single paired experiment. No tuning, extra scenarios, Monte Carlo, nearest-neighbor comparison, or new estimator method was started.**
