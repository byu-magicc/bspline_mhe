# Window policies and optimization runtime

Seed 7, paired forward-sensor constant/smooth simulations; deterministic, not Monte Carlo. All prior artifacts and the reference estimator remain unchanged. The benchmark uses the JAX 0.4.35 Stage 5C cache adapter; production timings are recorded separately.

The two knot policies reduce solve count from 38 to four per case and total estimator computation by roughly four to five times. The existing policy has the lowest smooth-case position RMSE (0.06854 m versus 0.08926/0.10246 m). In the constant case, reserved interval improves position RMSE (0.66738 versus 0.79447 m), while knot time worsens it (1.29960 m); both knot policies have worse current-disturbance reconstruction. None meets its measured deadlines.

Recommendation: retain existing as the reference and default for this dataset-level accuracy comparison. Treat knot scheduling as a computational tradeoff, and do not promote reserved interval as a general endpoint fix. Prioritize measured preparation/compilation and replay duplication before changing solver stopping rules. A larger paired validation is the next research gate; this deterministic two-case result does not establish population performance.

## Experiment

d=3, M=4, L=5 s, physical knot spacing 1.25 s, float64 RK4 step 0.025 s; scans every 0.1 s. Duration 8.75 s is the shortest covering solves at 5, 6.25, 7.5 and 8.75 s. Existing solves at 38 scans, 5–8.7 s; the two knot policies solve four times each, including two boundaries between scans. The last knot solve has no later scan in this bounded run. Common causal metrics use all 38 scheduled scan times, including empty scans.

| Policy | Fit interval | Representation | Variables | Warm start / continuation |
|---|---|---|---:|---|
| existing | [t−5,t] | [t−5,t] | 14 | preserved fractional projection and clipping |
| knot_time | [t−5,t] | fitted [t−5,t], prediction through t+1.25 | 14 | exact shift; append repeated terminal coefficient per channel |
| reserved_interval | (t−3.75,t] | [t−3.75,t+1.25] | 12 fitted, 14 stored | exact shift; repeat last fitted coefficient into unsupported slot |

The reserved policy changes measured history from 5 to 3.75 seconds as well as representation. Accuracy differences cannot be assigned solely to endpoint location. Full knot spacing is preserved; all basis evaluations use C++ within its supported domain. Repetition does not make an unclamped spline immediately constant. The final coefficient per channel has exactly zero influence through the solve time; only those structurally unsupported future slots are excluded. Other weak or locally zero innovation-sensitivity directions remain optimized. Bounds ±0.5, DEFAULT_OPTIONS, validity checks, failure behavior and innovation-quadratic objective are unchanged.

Independent zero-disturbance forward posteriors supply all arrivals, including full cross-covariances. Arrival boundary observations are consumed once there; replays use only strictly later rows. Between fits, a separate live MHE state processes every scan with the last fitted spline and declared continuation. Optimized states/maps never enter the arrival filter. Known IDs supply associations, never landmark coordinates. No observation is moved or interpolated at non-scan boundaries. The reserved last observed node has elapsed time 3.75 s (s=3), not 5 s.

## Paired accuracy

RMSEs use the anchored simulation frame, wrapped heading differences and the intersection of active landmark IDs at each scan. Current input errors compare identical physical scan times. Lower innovation cost is not a truth-accuracy criterion.

| Case | Policy | Position m | Heading rad | Matched map m | Current w_v m/s / w_omega rad/s |
|---|---|---:|---:|---:|---|
| constant | existing | 0.79447 | 0.40342 | 0.06235 | 0.15161 / 0.19295 |
| constant | knot_time | 1.29960 | 0.84634 | 0.05062 | 0.30038 / 0.46410 |
| constant | reserved_interval | 0.66738 | 0.38686 | 0.06317 | 0.29927 / 0.44748 |
| smooth | existing | 0.06854 | 0.02583 | 0.07951 | 0.14463 / 0.06393 |
| smooth | knot_time | 0.08926 | 0.03989 | 0.08096 | 0.22507 / 0.20992 |
| smooth | reserved_interval | 0.10246 | 0.04318 | 0.08956 | 0.23156 / 0.21188 |

Solve-scan versus between-solve RMSE, sample counts, matched-map coverage, age-bin filtered/open-loop errors, and retrospective input RMSE over identical [t−3.75,t] histories at t=5,7.5 are in summary.json. Open-loop forecasts use no observations after the last fit; live filtered estimates do. Retrospective window histories are stored only in replay files and history plots, never substituted into causal metrics.

| Case | Policy | All solve count | Solve position m / heading rad / map m | Between scan count | Between position m / heading rad / map m |
|---|---|---:|---|---:|---|
| constant | existing | 38 | 0.79447 / 0.40342 / 0.06235 | 0 | — |
| constant | knot_time | 4 | 0.77497 / 0.55526 / 0.05522 | 36 | 1.31849 / 0.85506 / 0.05083 |
| constant | reserved_interval | 4 | 0.56679 / 0.31198 / 0.08289 | 36 | 0.67325 / 0.39658 / 0.06319 |
| smooth | existing | 38 | 0.06854 / 0.02583 / 0.07951 | 0 | — |
| smooth | knot_time | 4 | 0.07383 / 0.03120 / 0.07346 | 36 | 0.09126 / 0.04030 / 0.08144 |
| smooth | reserved_interval | 4 | 0.07642 / 0.03188 / 0.08510 | 36 | 0.10474 / 0.04356 / 0.08971 |

The all-solve subsets include off-scan knot boundaries and the final 8.75 s solve, so those subset rows have different physical times; the first table remains the paired comparison.

![Constant causal errors](constant_causal.png)
![Smooth causal errors](smooth_causal.png)
![Constant current inputs](constant_inputs.png)
![Smooth current inputs](smooth_inputs.png)
![Constant prediction age](constant_age.png)
![Smooth prediction age](smooth_age.png)
![Constant retrospective inputs](constant_history.png)
![Smooth retrospective inputs](smooth_history.png)

## Optimizer outcomes

| Case | Policy | SciPy success | Projected gtol met | Within-fit J reduction range | Max projected gradient | Full active-bound count range | Fitted sensitivity rank range |
|---|---|---:|---:|---:|---:|---:|---|
| constant | existing | 38/38 | 4/38 | 0.008261–15.2 | 0.0001433 | 3–7 | [8, 14] |
| constant | knot_time | 4/4 | 1/4 | 0.2938–15.2 | 3.768e-05 | 3–10 | [8, 14] |
| constant | reserved_interval | 4/4 | 2/4 | 0–12.59 | 3.868e-05 | 6–10 | [0, 12] |
| smooth | existing | 38/38 | 0/38 | 0.09385–6.668 | 0.0001988 | 2–4 | [14, 14] |
| smooth | knot_time | 4/4 | 0/4 | 6.668–41.1 | 0.0001429 | 2–4 | [14, 14] |
| smooth | reserved_interval | 4/4 | 0/4 | 4.785–41.36 | 7.743e-05 | 3–6 | [12, 12] |

Every termination message, initial/final J, projected gradient, active-bound index, structurally excluded future index, iteration and call count appears in summary.json. Use J reductions only within each fit; raw totals across five-second and 3.75-second measurement histories are not comparable accuracy measures. saved_validation.json additionally records all fitted sensitivity-column norms and exactly zero columns. Those locally uninformative fitted directions remain free; only the reserved structural future coefficient is mapped deterministically.

The constant-case reserved window ending at 8.75 s contains zero observations. Its J=0, zero gradient and zero optimizer iterations reflect no measurement information; the exact-shift warm start and repeated future coefficient determine its input. The 12 fitted directions remain present and the local sensitivity rank is zero. This last shift satisfies the requested minimal schedule but provides no additional input-identification evidence. Sensitivity uses D=d(L(c)^−1 r(c))/dc with S(c)=L(c)L(c)^T, including covariance derivatives. Numerical rank uses max(rows,columns)·eps64·largest singular value; this is a local diagnostic, not a nonlinear observability theorem.

## Computation and deadlines

| Case | Policy | Solves | Solve mean / p95 s | Estimator total s | Compute / simulated s | Solve deadlines met | Scan work ≤0.1 s |
|---|---|---:|---:|---:|---:|---:|---:|
| constant | existing | 38 | 7.749 / 10.809 | 295.44 | 33.76 | 0/38 | 0/38 |
| constant | knot_time | 4 | 8.073 / 11.122 | 73.08 | 8.35 | 0/4 | 0/38 |
| constant | reserved_interval | 4 | 6.841 / 13.721 | 69.38 | 7.93 | 0/4 | 0/38 |
| smooth | existing | 38 | 8.880 / 11.466 | 338.28 | 38.66 | 0/38 | 0/38 |
| smooth | knot_time | 4 | 10.608 / 11.432 | 77.70 | 8.88 | 0/4 | 0/38 |
| smooth | reserved_interval | 4 | 7.848 / 8.867 | 71.09 | 8.12 | 0/4 | 0/38 |

Totals include the independent forward replay (including its cold compilation), preparation, checked optimization, final replay and live filtering. Dataset generation, artifact I/O, retrospective validation, and observation-free forecast diagnostics are excluded. Compute per simulated second divides by the full 8.75 s; summary.json also reports MHE computation per second of the 3.75 s comparison interval. Nested preparation/compilation and trial-check/gradient timings must not be added again to totals. Solve deadlines are 0.1 s for existing and 1.25 s for knot policies; scan-work counts include measurement-time solve work. Between-solve cold compilation is included. For knot solves between scans, meeting an isolated scan budget does not erase the solve backlog; summary.json retains the serial completion lag for MHE work alone, excluding forward-filter latency, so it is optimistic. These are timestamp-causal offline estimates; actual computation latency is much larger than simulated elapsed time.

## Runtime profile

Hardware/software: `{'python': '3.12.6', 'jax': '0.4.35', 'numpy': '2.0.2', 'scipy': '1.14.1', 'platform': 'macOS-14.7.6-arm64-arm-64bit', 'devices': '[CpuDevice(id=0)]', 'hardware': 'Apple M1', 'precision': 'float64', 'dimensions': {'times': [201], 'basis': [200, 4, 7], 'measurements': [201, 6, 2], 'mask': [201, 6]}, 'coefficients': 14, 'state_dimension': 35}`. Saved profile.json contains synchronized cold/warm samples, exact dimensions, separate production trace/lower/compile times, cache-reuse events, reference/probe checks and a complete solver-equivalence check.

| Production program | Trace s | Lower s | Compile s | First execution s | Warm median execution s |
|---|---:|---:|---:|---:|---:|
| evaluation | 0.1562 | 0.2035 | 0.8496 | 0.0235 | 0.0200 |
| value_gradient | 1.3487 | 0.5618 | 2.6270 | 0.0707 | 0.0634 |

| Path | Solve wall s | Preparation s | Probes (inside prep) s | Optimizer s | Trial checked replay s | Trial value+gradient s | Optimizer host remainder s |
|---|---:|---:|---:|---:|---:|---:|---:|
| production_solve | 18.2346 | 10.9000 | 0.8144 | 7.1936 | 1.7051 | 5.4467 | 0.0418 |
| cached_solve | 12.2096 | 4.7710 | 0.8313 | 7.4355 | 1.7748 | 5.6173 | 0.0435 |

The cold checked-reference call, including auxiliary AD compilation, costs 4.433 s in the production solve and 2.852 s in the cached solve. Those calls and all 41 feasibility probes are nested inside preparation. Cache hits have zero lowering/compilation time, but still trace, build the expensive key and run reference checks.

The representative solve takes 79 iterations and 85 function/gradient calls. Complete trial and accepted-iteration histories are retained. Calls beyond one initial call plus accepted iterations quantify extra line-search trials; internal line-search arithmetic is not separately instrumented. All optimizer runs retain maxiter=500, maxfun=2000 and maxls=40.

Median warm complete evaluator 20.00 ms; scalar objective+gradient 63.44 ms. CheckedScipyObjective.__call__ executes a complete checked forward replay, then a separately compiled value/gradient replay at the same parameters, including repeated requests. Its cache supports accepted-iteration logging; it does not bypass repeated trial checks. The separate checked replay is real duplicated forward work. The gradient workload also includes forward work and differentiation through RK4, full covariance propagation and Joseph updates; it is not pure differentiation time.

Diagnostic microbenchmarks: unchecked Baseline B replay 12.52 ms; batched state/covariance flags 4.78 ms; batched covariance eigendecomposition 3.95 ms. These overlap and cannot be summed. The checked-versus-unchecked difference includes validation, diagnostics, output materialization and compiler effects, so it is not an isolated PSD-check bill. Covariance-heavy operations are present in both replay and AD; the microbenchmarks establish material cost but do not identify an exact percentage of optimizer runtime. Repeated window preparation is measured per solve; program tracing remains on cache hits, while lowering/compilation reuse is explicit in cache_events.json. Reference-check auxiliary AD preparation remains even with the adapter. Final replay and between-solve filtering are timed separately in each results.json.

The experimental between-solve path uses the same ProgramCache.prepare interface, which also compiles a gradient for each new structural shape even when filtering alone only needs evaluation. That cold cost is included in estimator timings. summary.json maps preparation events to estimator work and separates forecast-only diagnostics. An evaluation-only cache entry is an additional implementation improvement to consider with compilation reuse; it is not implemented here.

| Between-solve policy | Window prep ms | Objective factory ms | Program string (inside cache prep) ms | Cache prep total ms | Checked execution ms |
|---|---:|---:|---:|---:|---:|
| knot_time | 0.225 | 1.976 | 780.693 | 884.561 | 1.006 |
| reserved_interval | 0.239 | 1.687 | 845.009 | 948.690 | 0.947 |

These isolated post-run remeasurements use the saved constant-case 5.0→5.1 s update, an empty scan, with a 35-state covariance and four RK4 steps. Medians exclude the first cold call; six raw calls per policy and cold compilation details are in preparation_profile.json. The adapter formats a 578,164-character JAX program for its string/hash cache key on every call. Measured key-string construction dominates warm between-solve preparation, despite compilation reuse. This formatting time is outside the adapter's program_trace_seconds field. It explains much of the gap between the recorded cache subcategories and total preparation. Program string time is nested inside cache total; never add both. The measured checked empty-scan kernel fits within 0.1 s, while the as-run adapter does not. This is not evidence that the EKF arithmetic itself requires a second per scan.

Before comparison, the measured representative cached solve estimated 1123.3 seconds for 92 solves. This was a planning estimate, not a runtime cap. Cold/warm order and machine load can affect individual timing samples.

## Validation and limits

Saved validation checks each fitted replay, options, full-covariance AD identity and numerical sensitivity ranks. Full-size reserved gradients use central differences h=1e-5, rtol=2e-5, atol=2e-6 in float64. Tests also cover exact shifts/overlap, history-preserving extension, unsupported coefficient independence, scaling, off-grid/off-scan boundaries, births, causal arrivals and between-fit updates. The initial test failure was an assertion against a float literal instead of the existing canonical timestamp; its log is retained. This short single-seed run has only three shifts, correlated overlapping windows, sensor-dependent visibility and conditional EKF covariance treating coefficients as fixed. Smooth sinusoidal truth is outside the exact cubic-spline family. No Monte Carlo, nearest-neighbor association or Victoria Park work was performed.

Reproduction commands (stdout and XML retained):

```sh
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_profile --hardware 'Apple M1'
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_comparison
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_profile --hardware 'Apple M1' --preparation-only
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_validation
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m pytest -q --junitxml=artifacts/window_policies/pytest.xml -o junit_family=legacy
PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_report
```

policy_tests.xml: {'tests': 92, 'failures': 0, 'errors': 0, 'skipped': 0}.
pytest.xml: {'tests': 399, 'failures': 0, 'errors': 0, 'skipped': 0}.

Saved validation complete: True; passed: True.
The spline dependency is the unchanged sibling uniform_development commit bb334d0f75cd0a244c73c0de3468d049e0185ebe; main repository starting commit 2b9da225c42d55e20699a13183b42cc9314fd515. preservation.json verifies every protected pre-task file (excluding pre-existing .DS_Store changes and build/cache files).

All 22 overlapping reference-policy fits reproduce the prior Stage 5C coefficients bit for bit. The maximum full-size reserved finite-difference error is 1.52e-08. The h=1e-5 central step and existing Stage 5C rtol=2e-5 / atol=2e-6 policy were fixed before validation; observed errors remain well below those bounds.

## Ranked runtime improvements (proposals only)

Estimator-preserving implementation work, ranked by measured opportunity:

1. Use explicit runtime data arguments, stable inexpensive program keys, and reusable checked-reference AD preparation in production. The production/cache solve comparison measures compilation savings; the isolated 0.8 s string-key attribution explains the benchmark adapter's between-solve overhead. Use an evaluation-only entry for filtering. The version-pinned adapter is not a production API.
2. Investigate a fused value/gradient plus checked diagnostics result to reuse forward work while retaining every validity check before returning to SciPy. The separate forward check costs about 24% of the isolated replay-plus-gradient pair; this is an opportunity estimate, not a promised speedup.
3. Profile then implement algebraically equivalent covariance/Joseph operations and inactive-state handling. Full covariance and eigendecomposition microbenchmarks justify investigation; preserving cross-covariances and numerical rejection behavior requires equivalence validation.
4. Reuse host observation plans, immutable buffers and C++ stage-basis arrays where geometry permits. Online preparation timings bound the benefit; basis arrays must be rebuilt for changed grids.

Algorithm/stopping changes, requiring a separate research decision:

1. Improve scaling, curvature/preconditioning or optimizer choice to reduce the measured iteration and line-search count; compare final objective, truth errors and stationarity with the preserved solver.
2. Evaluate a new stopping/deadline policy only in a separately labeled experiment. Relaxing tolerances, capping iterations or skipping feasibility/validity checks is not an equivalent implementation speedup.
3. Tune solve cadence/history only as an estimator-policy tradeoff. The present knot policies measure that tradeoff; reserved history also changes information content. No additional runtime changes above are implemented.
