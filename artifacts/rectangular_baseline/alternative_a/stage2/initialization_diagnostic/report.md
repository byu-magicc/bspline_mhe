# First-window initialization and trajectory diagnostic

**Saved-data analysis only: zero estimator replays, zero simulation regenerations, zero new coefficient optimizations. The frozen inputs, all existing Stage 2 artifacts, estimator code and solver policies are unchanged.**

## Exact first report and plotting/indexing audit

At t=5.0 s (native x/y units; theta in stored unwrapped radians):

| Quantity | x | y | theta [rad] | Position error | Wrapped heading error [rad / deg] |
| --- | ---: | ---: | ---: | ---: | ---: |
| True pose | 300.569638240893 | 248.943122156018 | 3.116592653590 | 0 | 0 |
| Forward EKF posterior | 290.712425901753 | 251.551887271482 | 3.150305748785 | 10.196582296365 | 0.033713095195 / 1.931618069 |
| MHE terminal posterior | 276.097184249467 | 269.081123159670 | 3.095115299493 | 31.692902814124 | -0.021477354097 / -1.230561745 |

MHE minus EKF is `[-14.615241652285931, 17.529235888188197, -0.05519044929238781]` in x, y and wrapped theta; the position separation is 22.822782463549 native units and heading difference is -3.162179814°. The original orange point is correctly indexed: `plot_data.npz:mhe_x[0]` equals `checkpoints/000/replay.npz:x[-1]` at 5.0 s, replay row 200 and frozen grid row 200. The reporting code plots this terminal sequence; the saved plot PNG/PDF and plotting-array hashes match the Stage 2 execution record. There is no evidence of an off-by-one scan, interior-state substitution or plotting error. The 0–5 s optimized window interior below is explicitly retrospective and is excluded from causal metrics; only its terminal triangle is the first causal MHE report.

![First window and exact endpoints](first_window_trajectory.png)

## Arrival and measurement accounting

The first window is `[0,5]` s. The saved augmented arrival mean is `[180,50,0,0,...,0]` (35 entries), with **P=diag(0.001,0.001,0.001,0,...,0)** (35×35); all 16 map slots are inactive. The full mean/covariance are saved in [diagnostic_arrays.npz](diagnostic_arrays.npz) and [results.json](results.json). This is exactly the frozen original robot prior and the independent zero-disturbance forward EKF at t=0. There is no scheduled t=0 scan and no measurement in this arrival. Its mean also equals the true initial pose by the stipulated prior design. An inaccurate arrival mean does not explain the first terminal error; finite prior uncertainty and subsequent pose/map coupling remain part of the estimation problem.

Replay includes only the 50 scans at 0.1–5.0 s: 100 supplied and consumed observations, **6 exactly-once births and 94 correction terms**. The first replay row is masked. Births are:

| Scan [s] | New IDs, source order |
| ---: | --- |
| 0.1 | 3, 2 |
| 0.9 | 4 |
| 2.1 | 5 |
| 4.1 | 7, 6 |

Known-ID plans match saved birth/correction masks; they are disjoint and exhaust the requested observations. All six births have no following correction at their scan, allowing independent algebraic checks of their inverse-measurement means, covariance marginals and complete cross-covariance columns from saved posteriors (absolute tolerance 1e-10). All six pass. No filter is rerun. Source inspection confirms Joseph corrections, inverse-model covariance augmentation, and exclusion of birth observations from innovation cost. Estimator construction reads only the sanitized input archive and non-truth settings; map truth and disturbance truth are absent from that archive. The shared initial pose is an explicitly supplied prior, not access to the true trajectory.

## First coefficient start, objective and endpoint

The **saved initial coefficients are exactly zeros(14)**, not a warm start from a prior fit. Coefficient ordering is `[c_v(1:7); c_omega(1:7)]`; complete initial and optimized vectors for all selected windows appear below and in the JSON. The first fitted vector has **10/14 active bounds**: full-vector indices **1,2,3,4,5,6,7,8,12,14** (one-based). All seven linear coefficients are at bounds.

The recorded objective falls **144.974097632064 → 137.070190652745**, a reduction of 7.903906979319 (5.451944%). The 70 accepted iterations and 74 function evaluations are saved. SciPy succeeds through `CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH`. The projected-gradient infinity norm is **1.807995828006e-06**, so the unchanged 1e-6 threshold is **not met** (about 1.81× the threshold). This is a recorded function-reduction stop, not proof of stationarity or an unfavorable local/global optimum. The saved 71-point accepted-iterate history supplies the objective and gradient plots; no missing history is invented. The best of 41 recorded feasibility probes has J=142.395706953601, above the final J; those sparse probes cannot certify optimality.

The historical Stage 2 gate recorded a zero-coefficient replay matching the independent forward EKF’s **entire state/covariance history** at t=5 s (atol=2e-12). Its passed record and matching source/input/forward hashes are verified here. A standalone zero-replay trajectory and innovations were not saved, so this is **saved validation evidence**, not a freshly repeated replay. The zero-start J is explicitly recorded in `fit.json`, its first history row and initial objective evaluations. The optimized J is independently recomputed here from the 94 saved correction innovations and innovation covariances using linear solves.

At t=5, optimization makes position error worse (10.196582 → 31.692903) and matched map RMSE worse (10.108114 → 31.168345, same six IDs, 75% map coverage). Its absolute heading error improves (1.931618° → 1.230562°). Distinguish these outcomes rather than calling every pose component worse.

**Terminal disturbance:** sigma=L=5, alpha=M/L=0.8, so alpha*L=M=4. The unchanged C++ adapter gives `[0,0,0,0,1/6,2/3,1/6]`. Thus w_v uses c_v5–7 and w_omega uses c_omega5–7 (full indices 5–7 and 12–14). The direct binding basis, saved checkpoint current values, plotting arrays and independent endpoint stencil agree. These are current endpoint values, not window averages or retrospective interiors.

| Terminal channel | True | EKF assumption | MHE current | MHE minus truth |
| --- | ---: | ---: | ---: | ---: |
| Linear [native units/s] | 0.45 | 0 | 0.500000000000 | 0.050000000000 |
| Angular [rad/s] | -0.005 | 0 | 0.198259138673 | 0.203259138673 |

The first endpoint linear estimate is closer to truth than zero, while angular error is much larger. A good single endpoint channel does not establish a correct input history.

![Saved objective and convergence](objective_convergence.png)

## Early warm-start lineage

| End [s] | Start [s] | Clipped entries | Active bounds | J initial → final | Iter./calls | PG infinity norm | Stop | B/C position error | B/C heading error [deg] | Current [w_v,w_omega] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| 5.0 | 0.0 | 0 | 10/14 | 144.974097632 → 137.070190653 | 70/74 | 1.807996e-06 | ftol | 10.196582 / 31.692903 | 1.931618 / -1.230562 | [0.500000000, 0.198259139] |
| 5.1 | 0.1 | 4 | 10/14 | 143.354617364 → 142.107893162 | 43/48 | 5.249588e-06 | ftol | 10.515843 / 31.613911 | 1.567443 / -6.232558 | [0.500000000, 0.015877891] |
| 5.2 | 0.2 | 5 | 10/14 | 148.573301361 → 148.287075779 | 44/47 | 2.764105e-07 | gtol | 11.294136 / 29.440452 | 3.201305 / -0.122893 | [0.333333333, 0.276320086] |
| 6.0 | 1.0 | 5 | 9/14 | 162.389899687 → 160.601820961 | 58/64 | 2.193007e-05 | ftol | 12.005948 / 33.523336 | 3.513675 / -5.043018 | [-0.500000000, 0.151039733] |

ftol denotes the recorded relative-function-reduction stop; gtol denotes the projected-gradient stop. Every selected fit reports SciPy success. Later starting objectives belong to their projected starts, not zero coefficients, and observation windows differ.

All eleven saved links from t=5.0 through 6.0 s are verified using the existing coefficient-only projection and componentwise clipping. No EKF propagation or new candidate-objective evaluation is performed. In particular, t=5.1 initializes from the t=5.0 optimized coefficients and clips four entries; t=5.2 initializes from t=5.1 and clips five. The t=6.0 start comes from t=5.9, with five clipped entries. Raw and feasible vectors are saved in the diagnostic JSON. This proves propagation of the coefficient initialization along the chain; it does not establish that these starts cause subsequent errors. Every arrival matches the independent forward posterior at its own boundary, including the full covariance and metadata. The next arrival is at 0.1 s, not the previous MHE terminal at 5.0 s. There is no optimized-state feedback.

![Early causal errors](early_causal_errors.png)

![Initial and optimized coefficients](early_coefficients.png)

*Black circles mark fitted coefficients at bounds. Gray crosses show raw projected entries that were clipped; blue markers are the actual saved starts. Channel indices are one-based.*

### Exact saved coefficient vectors

Each row below lists the complete vectors, grouped by channel; JSON retains their full floating-point values.

**t=5.0 s**

```text
initial c_v = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
initial c_omega = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
optimized c_v = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]
optimized c_omega = [-0.5, 0.30858253237237326, -0.16242608366085057, 0.29523867819603106, -0.5, 0.2973887080097864, 0.5]
```

**t=5.1 s**

```text
initial c_v = [-0.2602761842441854, -0.5, -0.4243395865535755, 0.5, 0.4745271669897193, 0.5, 0.32179931677864176]
initial c_omega = [0.021755207485723238, 0.20014605640594402, -0.1152769666715251, 0.2687931909782013, -0.5, 0.4638289893540108, -0.059385178460633514]
optimized c_v = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5, 0.5]
optimized c_omega = [-0.5, 0.2438921622651107, -0.11497767912526176, 0.24955755941979463, -0.5, 0.27381683622521524, -0.5]
```

**t=5.2 s**

```text
initial c_v = [-0.26027618424418786, -0.5, -0.42433958655357606, 0.5, 0.4745271669897194, 0.5, 0.321799316778643]
initial c_omega = [-0.04028661058195121, 0.15348930400901817, -0.07186090915758808, 0.21891864479409973, -0.5, 0.41247242103580817, -0.5]
optimized c_v = [-0.5, -0.5, -0.5, 0.5, 0.5, 0.5, -0.5]
optimized c_omega = [0.5, 0.07108451824090295, -0.031635194601042776, 0.18463419272795373, -0.5, 0.41448012901221354, 0.5]
```

**t=6.0 s**

```text
initial c_v = [0.19293519442011248, -0.022493186296424494, 0.5, 0.5, 0.4646847646661453, -0.5, 0.5]
initial c_omega = [-0.06972077305055246, -0.132930517419087, 0.3267441900486149, -0.4324102387625465, 0.09396785214925918, -0.21380152391998197, 0.5]
optimized c_v = [0.5, -0.5, 0.5, 0.5, -0.5, -0.5, -0.5]
optimized c_omega = [0.5, -0.2688074911789222, 0.386285973860611, -0.4515611560954378, -0.004986063451496669, 0.10280611471141471, 0.5]
```

## Interpretation: answers to the nine diagnostic questions

1. **Correct first plotted point? Yes.** It is the saved t=5.0 terminal posterior, not an interior point.
2. **Correct arrival? Yes.** It is the original mean/covariance with an empty map and no arrival observations; the prior mean equals the frozen true initial pose.
3. **Zero replay reproduces B? Confirmed by the saved Stage 2 gate.** It was not rerun, and no separate zero history is available.
4. **Does optimization lower J? Yes.** The recorded zero-start and final costs, plus the independently summed final innovations, establish the reduction.
5. **Does terminal accuracy improve? Position and map worsen; absolute heading improves at t=5.** Full-interval Stage 2 RMSE is a different metric.
6. **Coefficients near bounds? Yes.** Ten first-window coefficients are exactly at ±0.5, including all linear coefficients.
7. **Do poor solutions propagate through starts? The coefficients propagate through verified projected/clipped starts.** Their causal effect on later accuracy is unproven; arrivals remain independent.
8. **Implementation error found? None in these saved plotting, indexing, arrival, accounting or endpoint checks.** This limited audit does not rule out every possible model/numerical issue.
9. **Initialization sensitivity established? No.** There is one initial-zero solve and one warm-start chain, without controlled same-window alternative starts. First-window ftol stopping is recorded, but its PG norm is only about 1.81× gtol; t=5.2 meets gtol and still has poor position/map accuracy.

**Implementation:** the checked interfaces and saved validation support correct initialization/accounting/indexing. **Optimization:** early termination or an unfavorable local solution remains a possibility, not an identified cause; SciPy success is insufficient evidence of stationarity, while stationarity is insufficient evidence of estimation accuracy. **Estimation/identifiability:** the strongest direct result is lower innovation quadratic with worse position/map accuracy and badly biased current angular disturbance. Innovations depend on both estimated state/map and S(c); this objective is not a pose-error objective. The saved data does not separate residual changes from covariance weighting changes relative to the zero replay, nor prove lack of identifiability.

Missing evidence: the zero replay’s separate innovations/covariances, per-iterate terminal states/maps, and controlled alternative-initialization solutions. A separately approved follow-up could save those quantities and compare starts on an identical frozen window/arrival. None is generated here.

## Validation, sources and reproduction

Focused extraction tests: `{'tests': 6, 'failures': 0, 'errors': 0, 'skipped': 0}`. Frozen input hashes, selected checkpoint hashes, saved plotting hashes and Stage 2 source hashes verify. All pre-task files captured in [before_sha256.json](before_sha256.json) are checked unchanged. [Full values/evidence](results.json), [diagnostic arrays](diagnostic_arrays.npz), [validation](validation.json). Each figure has PNG and vector PDF versions. Source revision: `b686ef72c329108f46aae439569952fc9ab0b79c` plus the preserved Stage 2 source hashes. Relevant source references:

- [benchmarks/rectangular_stage2.py:90](../../../../../benchmarks/rectangular_stage2.py#L90) — `run`.
- [benchmarks/rectangular_stage2_validation.py:51](../../../../../benchmarks/rectangular_stage2_validation.py#L51) — `load_inputs`.
- [benchmarks/rectangular_stage2_validation.py:61](../../../../../benchmarks/rectangular_stage2_validation.py#L61) — `build_forward`.
- [benchmarks/rectangular_stage2_validation.py:119](../../../../../benchmarks/rectangular_stage2_validation.py#L119) — `verify_all_windows`.
- [benchmarks/rectangular_stage2_report.py:61](../../../../../benchmarks/rectangular_stage2_report.py#L61) — `collect`.
- [benchmarks/rectangular_stage2_report.py:246](../../../../../benchmarks/rectangular_stage2_report.py#L246) — `figures`.
- [estimation/moving_horizon.py:155](../../../../../estimation/moving_horizon.py#L155) — `initial_guess`.
- [estimation/moving_horizon.py:101](../../../../../estimation/moving_horizon.py#L101) — `at`.
- [estimation/moving_horizon.py:125](../../../../../estimation/moving_horizon.py#L125) — `window`.
- [estimation/slam.py:75](../../../../../estimation/slam.py#L75) — `create_state`.
- [estimation/slam.py:88](../../../../../estimation/slam.py#L88) — `initialize_landmark`.
- [estimation/slam_window_objective.py:55](../../../../../estimation/slam_window_objective.py#L55) — `fixed_observation_plan`.
- [estimation/slam_window_objective.py:168](../../../../../estimation/slam_window_objective.py#L168) — `evaluate_slam_window`.
- [estimation/prepared_slam.py:178](../../../../../estimation/prepared_slam.py#L178) — `prepare_slam_window`.
- [splines/uniform_basis.py:49](../../../../../splines/uniform_basis.py#L49) — `evaluate`.
- [splines/warm_start.py:57](../../../../../splines/warm_start.py#L57) — `make_warm_start_projection`.
- [splines/warm_start.py:30](../../../../../splines/warm_start.py#L30) — `apply`.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.rectangular_initialization_diagnostic
python3 -B -m pytest -q tests/test_rectangular_initialization_diagnostic.py --junitxml=artifacts/rectangular_baseline/alternative_a/stage2/initialization_diagnostic/pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.rectangular_initialization_diagnostic
```

**STOPPED after saved-data diagnostics. No new estimation, coefficient optimization, tuning or alternative-start experiment.**
