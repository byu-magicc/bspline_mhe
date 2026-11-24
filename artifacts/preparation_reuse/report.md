# Prepared JAX program reuse

Warm filtering preparation and execution now fit within the measured 0.1 s scan budget for both saved empty and observed updates. The representative full optimization takes **8.20 s fully warm** and **16.85 s with all prepared programs cold**. Full optimization remains slower than the 0.1 s scan and 1.25 s knot budgets. All saved replay/gradient comparisons and every repeated full-solve coefficient, objective, termination and trial history match the preserved implementation bit for bit.

## Change and scope

`estimation/prepared_slam.py` adds explicit runtime data, immutable per-window snapshots, a bounded LRU of public-JAX executables, and lazy evaluation, value/gradient and checked-reference AD preparation. Compatibility keys contain the complete PyTree, shape, dtype, weak-type and sharding signature; parameter mapping, coefficient dimension, minimum range, covariance threshold, backend/device and relevant JAX precision/promotion/debug configuration. Keys contain no numerical data values, program strings, traced JAX programs or result arrays. Cache entries hold only executable programs. Default capacity is 16 entries, with 128 diagnostic events; hits/misses, evictions and per-kind tracing/compilation counts are exposed. Live external handles may retain an evicted executable. The cache is single-threaded.

The captured-data compatibility factory and prepared path share the extracted replay body. An AST check verifies the numerical body extraction, and another verifies that `CheckedScipyObjective.__call__` is unchanged. RK4 accepts either its existing command callback or four explicit stage values; its state/covariance arithmetic is unchanged. Commands are evaluated at absolute t, t+dt/2, t+dt/2, t+dt. The C++ basis values, covariance/geometry checks, thresholds, observation order, masks, known-ID/slot/birth plans, arrival posteriors, full cross-covariances, float64, bounds and DEFAULT_OPTIONS remain. Every trial, including repeated requests, still runs a checked replay followed by a separate value/gradient replay. Reference checks still validate the actual window twice before AD and compare the independent checked-reference gradient at the existing tolerances.

Production `MovingHorizonSLAM` owns its prepared cache. The experimental window-policy driver uses the same optimizer and evaluation-only filtering path, with the original schedules, continuations, coefficient mapping and causal measurement boundaries. Its default output is now `artifacts/preparation_reuse/window_policies/`; it refuses the old artifact destination. **No full 92-fit experiment was rerun.** The version-pinned Stage 5C adapter remains an unchanged benchmark reference; production uses no `jax.core.eval_jaxpr`.

## Saved-window preparation

| Input | Observations / births | Prior adapter warm preparation s | Prepared warm cache lookup µs | Prepared warm factory+check ms |
|---|---:|---:|---:|---:|
| full_0 | 56 / 2 | 0.8099 | 75.5 | 44.326 |
| full_1 | 57 / 1 | 0.7767 | 64.4 | 43.941 |
| full_2 | 42 / 1 | 0.7363 | 61.7 | 43.216 |
| reserved_non_scan | 44 / 1 | 0.8278 | 67.0 | 35.294 |
| empty_scan | 0 / 0 | 0.8782 | 63.0 | 2.494 |
| observed_scan | 2 / 0 | 0.8841 | 60.5 | 2.537 |

Five warm samples per input; lookup and complete factory/check timings are separate measurements, not additive categories. Full windows use 201 nodes, 200×4×7 basis values, 14 coefficients and 6 observation slots. Reserved replay uses 151 nodes and the unchanged 12→14 coefficient map, including a non-scan endpoint at 6.25 s. Short updates use five nodes, 4×4×8 extended-basis values and 16 coefficients. All use a 35-dimensional state/full covariance (capacity 16). All data are the saved seed-7 forward-sensor records. No truth, commands, observations or noise were regenerated.

Changing measurements, masks, times, basis arrays, arrival means/covariances, command values and birth/correction plans changes the appropriate results without retracing compatible programs. Tests compare all replay state/covariance/diagnostic leaves, objective, gradients, invalid-domain flags and exceptions; an earlier bound handle continues using its own snapshot. Factory inputs normalize to float64 as before; different actual compiled settings, shapes and dtypes compile separately, and LRU eviction is tested. Non-autonomous command stages also match bit for bit (nonautonomous_equivalence.json); both coefficient channels are tested.

Window-only compilation counts: `{'evaluation': {'traces': 3, 'compilations': 3}, 'value_gradient': {'traces': 2, 'compilations': 2}, 'reference': {'traces': 0, 'compilations': 0}}`. Isolated short-filter counts: `{'evaluation': {'traces': 1, 'compilations': 1}, 'value_gradient': {'traces': 0, 'compilations': 0}, 'reference': {'traces': 0, 'compilations': 0}}`. In particular, empty→observed data reuse the same short-update evaluation executable and prepare no gradient or reference AD programs.

## Complete filtering updates

| Saved case | Path | Observations | First call s | Warm mean ms | Warm p95 ms | Warm 0.1 s budget met |
|---|---|---:|---:|---:|---:|---:|
| constant | prior_adapter | 0 | 5.7547 | 841.549 | 870.042 | 0/5 |
| constant | prepared | 0 | 0.8931 | 2.638 | 2.943 | 5/5 |
| smooth | prior_adapter | 2 | 0.7698 | 812.353 | 857.919 | 0/5 |
| smooth | prepared | 2 | 0.0039 | 2.640 | 2.719 | 5/5 |

The complete-update timer includes original-row window buffers, C++ stage-basis evaluation, command-stage/snapshot preparation, program lookup/compilation as applicable, checked replay and synchronization. Saved-file reading and diagnostic/artifact writing are outside the timer. There are five warm samples per row. The constant-case first call compiles each path; the smooth case then changes the measurements/masks using compatible programs. The prepared first cold update still misses 0.1 s. Observed scans are included, so this result is broader than an empty-scan kernel timing; it is still a small saved-input microbenchmark, not a real-time deployment or sustained-load guarantee.

## One representative full optimization

| Path / conditioning | Optimizer wrapper wall s | Preparation s | SciPy iteration phase s | Iterations / function calls |
|---|---:|---:|---:|---:|
| preserved_production | 18.5606 | 11.2398 | 7.1742 | 79 / 85 |
| prior_adapter | 12.0026 | 4.7553 | 7.2448 | 79 / 85 |
| prepared | 12.3443 | 5.1018 | 7.2398 | 79 / 85 |
| prepared_cold | 16.8460 | 9.5969 | 7.2432 | 79 / 85 |
| prepared_warm | 8.2030 | 1.0859 | 7.1143 | 79 / 85 |

All rows repeat the same saved smooth five-second window from zero coefficients. Each reports 79 accepted iterations, 85 function/gradient calls and the same function-reduction termination. All coordinates, per-trial costs, accepted path, final coefficients and final objective are bitwise identical; only timing fields differ. `prepared` reuses evaluation/gradient programs from the saved-window profiling pass but pays the first reference-AD compilation. `prepared_cold` starts with an empty cache. `prepared_warm` explicitly prewarms all three programs; that preparation cost is separately recorded and excluded from its warm wall time. The prior adapter reuses its evaluator/gradient executables but repeats tracing, string-key work and checked-reference AD preparation. The preserved production wrapper compiles its captured-data evaluator and gradient anew. These conditions must accompany timing comparisons.

| Prepared cold program | Trace s | Lower s | Compile s |
|---|---:|---:|---:|
| evaluation | 0.1480 | 0.1723 | 0.6701 |
| value_gradient | 1.1698 | 0.5458 | 1.7931 |
| reference | 1.3042 | 0.6165 | 2.0312 |

Each prepared program compiles once for this cold full-solve signature. Subsequent compatible full windows request the same evaluation, gradient and checked-reference programs without tracing or compilation. First checked-evaluation execution and warm samples are in windows.json. First compiled-pair execution is recorded under compiled_value_gradient_warmup_seconds in fits.json. Checked-reference first execution includes its required replay/finite checks, and is separate from the explicit reference-program compilation.

On another actual compatible window, all three program lookups/construction took 0.000352 s, and the complete checked-reference comparison took 0.1888 s, with no new tracing/compilation. Every solve still runs its full feasibility set and per-window reference comparisons. No prior reference value or gradient is cached.

| Path | Feasibility probes s | Trial checked replays s | Trial value+gradient s | Optimizer host remainder s |
|---|---:|---:|---:|---:|
| preserved_production | 0.8228 | 1.7024 | 5.4299 | 0.0420 |
| prior_adapter | 0.8328 | 1.7363 | 5.4390 | 0.0695 |
| prepared | 0.8293 | 1.7449 | 5.4517 | 0.0432 |
| prepared_cold | not separately instrumented | 1.7400 | 5.4559 | 0.0473 |
| prepared_warm | not separately instrumented | 1.7138 | 5.3574 | 0.0431 |

Probe time is nested in preparation; checked-replay and value/gradient times are nested in the SciPy phase. Do not add nested categories to wrapper totals. The five additional trial calls beyond one initial evaluation plus 79 iterations represent extra line-search work; internal line-search arithmetic is not separately instrumented. Wrapper wall time includes compilation/preparation, checks, probes and optimization, but excludes saved-input loading, the already-built window factory and any downstream final replay. Those boundaries match across paths. Factory preparation is reported separately. All JAX execution timers synchronize outputs, and no other tests or benchmarks ran during timing collection.

## Validation, preservation and reproduction

Complete repository suite: **408 tests**, 0 failures, 0 errors, 0 skips. Targeted suite: `{'tests': 33, 'failures': 0, 'errors': 0, 'skipped': 0}`. The preserved source is in reference/. Numeric bodies, gradients and complete optimizer paths are checked independently against it and the old adapter. Existing replay tolerance rtol=2e-12 / atol=2e-12 and gradient comparison rtol=atol=1e-10 remain; all reported saved-data comparisons attain bitwise equality. Tests also exercise the existing rejection thresholds, including negative range and nonfinite coefficients.

All previous artifacts/datasets and 1098 other protected files remain unchanged; preservation.json lists the eight authorized source/test edits. The original discrete EKF-SLAM baseline, spline implementation/dependency and saved experiment results were not modified. Initial failed-test logs retain two corrected test assumptions (constant-input time-translation invariance and immutable replay data), the old API hash gate replacement with preserved-reference hashes, and corrected syntax/indentation parsing in an added structural assertion. No tolerance was relaxed.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m pytest -q tests/test_prepared_slam.py tests/test_stage5c_diagnostics.py tests/test_moving_horizon.py --junitxml=artifacts/preparation_reuse/targeted.xml
python3 -B -m benchmarks.preparation_reuse
python3 -B -m benchmarks.preparation_reuse --windows-only
python3 -B -m benchmarks.preparation_reuse --warm-solve-only
python3 -B -m benchmarks.preparation_reuse --cold-solve-only
python3 -B -m benchmarks.preparation_reuse --filter-updates-only
python3 -B -m pytest -q --junitxml=artifacts/preparation_reuse/pytest_final.xml -o junit_family=legacy
python3 -B -m benchmarks.preparation_reuse_report
```

Hardware/software: `{'python': '3.12.6', 'jax': '0.4.35', 'numpy': '2.0.2', 'scipy': '1.14.1', 'platform': 'macOS-14.7.6-arm64-arm-64bit', 'devices': '[CpuDevice(id=0)]', 'hardware': 'Apple M1', 'precision': 'float64'}`. Hardware model follows the prior same-workspace hardware record; current platform and library versions are recorded by this run. These are deterministic measurements with five warm filter samples and one representative optimization input repeated under explicit cache conditions, not statistical accuracy results.

## Remaining costs and limits

Warm optimization remains dominated by the unchanged separate checked replay plus value/gradient replay over 85 trial points, followed by feasibility probes and per-window reference execution. Fresh structures still pay cold tracing/lowering/compilation. Runtime-data snapshotting and scalar command callbacks also remain measurable, especially on full windows. Arbitrary outer JAX transformations of a bound object and the compatibility factory remain available but do not opt into the explicit program cache automatically. The independent forward-arrival filter itself is not accelerated in this change.

The measured empty and observed between-solve paths now fit the scan budget when warm; a complete solve still fails both scan-time and knot-time deadlines. Stop here for this preparation-reuse task. Replay/gradient fusion, covariance algebra changes, solver/stopping changes, cadence changes and additional accuracy experiments remain separate future work.
