# Rectangular baseline — Stage 1 reconstruction and feasibility

**Stage 1 complete. No MHE coefficient optimizations or paired B/C estimator experiment were run. Stage 2 requires explicit approval of the frozen inputs and compatibility work below.**

## Original source and duration evidence

Source: `baseline/ekf_slam/code/simSLAM.py`, `generator.py`, `fieldSettings.py`; `write-up.tex` and the preserved Task 1 animations. The PNG contains no run-length or random-seed metadata. Both `outputGif/known.gif` and `code/reference_task1.gif` contain 200 frames. At the source generator’s 0.1 s step this supports a **200-step / 20 s** reconstruction. The write-up separately documents 500-step runs (50 s), and the CLI accepts arbitrary step counts. The exact PNG run length cannot be proven from source or metadata. The frozen proposal uses the animation-supported 20 s duration; a 50 s alternative is costed below without running another scenario.

| Item | Recovered value |
| --- | --- |
| Initial pose / prior covariance | `[180,50,0]`; `1e-3 I_3` |
| Motion model | Discrete rotate–translate–rotate, not continuous integration |
| Ordinary motion / mean speed | `[0,10,0]` per 0.1 s; 100 native length units/s |
| Turn schedule | zero-based indices 20 and 40 modulo 50; 90° counterclockwise each |
| First turn type | `[pi/4,10,pi/4]`, e.g. 2.0–2.1 s |
| Second turn type | `[pi/4,0,pi/4]`, e.g. 4.0–4.1 s |
| Later turns | 7.0–7.1, 9.0–9.1, 12.0–12.1, 14.0–14.1, 17.0–17.1, 19.0–19.1 s |
| Sensor | unlimited range, inclusive ±90° FOV; at most 2 IDs per scan; colocated/aligned; no occlusion model |
| Selection | actual legacy `markersInFov`: distance sort then absolute-bearing sort; original observation order retained |
| Measurements | after every 0.1 s motion update; range/bearing standard deviations `[10,10°]` |
| Discrete increment variance coefficients | `[0.05,0.001,0.05,0.01]**2` |

There is no commanded angular velocity in the original interface: turns are angle increments. The existing validated B adapter assigns phases of 0.025/0.05/0.025 s. Its translation phase uses 200 native length units/s; a 45° rotation phase uses 10π rad/s. Ordinary intervals also retain this rotate/translate/rotate phase convention. Integration subdivides the middle phase into two 0.025 s steps; each RK4 step holds its own command at all stages. This arbitrary within-scan timing matches sampled endpoint moments, not an identified physical turn rate. The source does not declare SI length units, so no metre conversion is assumed.

Original landmarks, in ID order (native units):

```text
0: (21, 0)
1: (161.333333333, 0)
2: (301.666666667, 0)
3: (442, 0)
4: (442, 296)
5: (301.666666667, 296)
6: (161.333333333, 296)
7: (21, 296)
```

## Reconstruction and proposed disturbances

The unchanged generator’s `generateMotion` and `prediction` supply the discrete reference, which matches the first 200 nominal rows in the archived 500-step dataset exactly. Continuous reconstruction reuses the existing manual JAX RK4 and unicycle model, in float64, with zero covariance/no spline input. It executes no EKF measurement updates. Maximum absolute sampled discrepancies `[x,y,wrapped heading]` are `[2.7966962079517543e-11, 5.488232091011014e-11, 2.575717417130363e-13]`. The internal continuous heading is unwrapped; the legacy heading wraps. The box bounds are x=90–387.0710678 and y=50–247.0710678. The original mixed rotation/translation steps cut two corners diagonally. The initial pose lies partway along the bottom edge; the first straight lasts 2.0 s, the two vertical straights last 1.9 s, and full horizontal straights last 2.9 s between turns.

The proposal adds **w_v=+0.25 native length units/s and w_omega=−0.002 rad/s**, constant from t=0. The linear bias is 0.25% of interval-average straight speed; the angular bias accumulates to −0.04 rad (−2.29°) in 20 s. Both lie within the unchanged ±0.5 coefficient bounds. These choices were fixed from duration and geometry, before any estimator result; no disturbance model, landmark, or sensor change was made to improve performance. The maximum position departure is 7.248053 native units and final departure is 4.614629. The trajectory remains a visibly rectangular repeated circuit with mildly curved/drifting sides. The disturbed RK4 versus independent exact held-input flow error is `[1.0751358558991342e-06, 2.1457483398990007e-06, 3.552713678800501e-15]`; at 0.0125 s refinement it is `[6.626902404605062e-08, 1.322595437613927e-07, 3.9968028886505635e-13]`. No stochastic odometry disturbance is injected into this proposed continuous truth; original stochastic input uncertainty is retained as the mapped estimator Qc assumption, separately from the deterministic mean biases.

![Stage 1 reconstruction](stage1_reconstruction.png)

*Original sampled reference, its continuous RK4 reconstruction, and the proposed disturbed truth with the unchanged eight landmarks. The discrepancy panel uses matched physical scan endpoints; neither panel contains estimated B/C trajectories.*

## Visibility and frozen measurement data

200 scans; recorded count range [2, 2]; geometric in-FOV count range [2, 6]; 0 empty scans. There are 400 supplied observations: 8 first-ID births and 392 repeated-ID correction opportunities. These are known-ID bookkeeping opportunities, not executed EKF statuses. 36 scans have weak selected geometry under the diagnostic of fewer than two observations or bearing separation below 10°. This threshold labels geometry and is not an observability theorem. Each full five-second window contains at least 4 distinct IDs and 94 repeated-ID observations; the largest window empty-scan count is 0. The original two-observation cap is retained even when more landmarks are geometrically visible. Counts alone do not establish identifiable disturbance channels; weak-bearing intervals remain in the dataset.

Weak scan intervals (inclusive scan timestamps): `[[4.1000000000000005, 5.0], [9.1, 9.8], [14.100000000000001, 15.0], [19.1, 19.8]]`. Full per-scan IDs, ordering, ranges, separation, births/corrections, and all five-second window audits are saved in [visibility.json](visibility.json) and [weak_intervals.json](weak_intervals.json).

![Stage 1 visibility](stage1_visibility.png)

*Geometric visibility, the original recorded cap, first/repeated-ID counts, recorded IDs, and bearing separation. Shading marks the five-second startup interval; all scans are retained.*

![Stage 1 window audit](stage1_windows.png)

*All full five-second windows, showing ID diversity, repeated-ID observations, weak scans and empty scans. No fit is run.*

The frozen seed-7 dataset uses Gaussian range/bearing noise with the original covariance. It draws a full eight-ID noise array per scan before recording the selected IDs, following the current continuous simulator’s deterministic noise policy. This does not reproduce the original generator’s mixed odometry/measurement RNG stream or the PNG’s unknown noisy realization. The old runner also consumes the clean measurement pair despite its comments; this new proposed paired experiment consumes the explicitly stored noisy pair. Both future estimators will receive identical noisy measurements/IDs and commanded inputs; truth coordinates and disturbances are reserved for simulation, audits and reporting.

## Runtime projection and Stage 2 compatibility

At 20 s, 200 scheduled scans give **151 full-window fits** (t=5.0 through 20.0 s, every 0.1 s). The previous continuous-visibility run measured a first update of 21.233 s and subsequent mean/p95 of 13.886 / 20.105 s. The unscaled projection is **35.07 min** (first update + 150 × subsequent mean). Using the previous per-update p95 as a planning rate gives 50.62 min, not a confidence bound. If the intended duration is instead 50 s, 500 scans require 451 fits and the analogous projections are 104.50 / 151.14 min. No fit for either duration was launched. This scenario has fewer observation slots and selected observations, different noise/units, abrupt commands and different conditioning; these are planning extrapolations, not measured rectangular runtimes. Checkpointing each fit and terminal replay with input hashes and resumable projected coefficients is proposed for Stage 2. No windows or solver checks would be skipped.

Compatibility work required before Stage 2:

1. **Piecewise command stages.** A single right-continuous command callback gives the next phase’s command to the preceding RK4 step’s final stage. The existing `rk4_slam_step` and prepared objective support explicit `command_stages`, but `ForwardArrivals`/`MovingHorizonSLAM` do not currently expose the needed interval-local wiring. A separate adapter using existing primitives must preserve stage limits and slice the saved stage array for each window; no estimator equation or objective needs to change.
2. **Process-noise units and slicing.** Preserve the validated RTR mapping: `m1=alpha0*a²+alpha1*d²`, `mT=alpha2*d²+alpha3*(a²+b²)`, `m2=alpha0*b²+alpha1*d²`; use `Qc1=diag(0,m1/dt1)`, `QcT=diag(mT/dtT,0)`, `Qc2=diag(0,m2/dt2)`. Per-interval intensities are saved in the dataset and must be sliced with each arrival/window. Passing the entire run’s Qc array unchanged into every look-back window is incompatible with current wrappers. Do not substitute the old constant Qc or equate increments with intensities.
3. **Information and measurement semantics.** Retain independent zero-disturbance forward arrivals, full cross-covariances, boundary posterior accounting, measured inverse-model births, known fixed IDs, and exactly-once birth observations. No map truth may enter these interfaces. Use the original pose prior and measurement covariance, explicitly acknowledging the noisy-pair convention above.
4. **Duration and units.** The frozen proposal is 20 s in native length units. A 50 s run or physical unit conversion requires an explicit decision before Stage 2; neither is silently inferred from the PNG.

## Validation, artifacts and reproduction

Source revision: `b686ef72c329108f46aae439569952fc9ab0b79c`; float64. All 1210 captured pre-task tracked/untracked files are unchanged, including the previous continuous-visibility experiment. The original baseline and spline dependency are not edited. Executed test summary: `{'tests': 55, 'failures': 0, 'errors': 0, 'skipped': 0}`. The known legacy smooth-data bitwise regression is not modified. Only no-optimization tests appropriate to Stage 1 are selected.

[Frozen configuration](configuration.json), [dataset](dataset.npz), [reconstruction metrics](reconstruction.json), [runtime projection](runtime_projection.json), [source/input hashes](frozen_inputs.json), [validation](validation.json). All three figure sets also have vector PDF versions with the same basenames.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.rectangular_baseline
python3 -B -m pytest -q tests/test_rectangular_baseline.py tests/test_robot_propagation.py tests/test_estimator_b.py tests/test_estimator_a.py --junitxml=artifacts/rectangular_baseline/pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.rectangular_baseline --report-only
```

**Stopped after Stage 1. Explicit user approval is required before implementing the Stage 2 adapters or running any MHE coefficient optimizations.**
