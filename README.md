# B-Spline Moving Horizon Estimation

Continuous-discrete input-spline moving horizon estimation (MHE) for robot localization and EKF-SLAM. Unknown linear and angular velocity disturbances are represented by uniform, unclamped B-splines; JAX differentiates the complete EKF innovation objective with respect to their coefficients.

The implementation follows **“Moving Horizon Estimation Using Input Splines”**, pp. 13–14 of *Application of Uniform B-splines to Planning, Control, and Estimation* by Curtis P. Evans, Alejandro Pelaez, and Randal W. Beard. It optimizes input disturbances while retaining EKF state estimation.

**Current status:** Baselines A and B, fixed-window input-spline estimation, and moving-horizon EKF-SLAM are implemented. Controlled simulation validation extends through **Stage 5C**, followed by window-policy experiments and production JAX preparation reuse. The latest saved complete regression run has **408 passing tests**. Final three-estimator Monte Carlo and nearest-neighbor comparisons remain pending; Victoria Park remains deferred.

[project.md](project.md) is authoritative for the research scope, notation, and acceptance criteria. Completion below refers to the recorded validation scope, not completion of the final comparative benchmark gate.

## Three estimators

| Estimator | Implementation | Validated scope |
| --- | --- | --- |
| **A — Original discrete-time EKF-SLAM** | Preserved class-project source in [baseline/ekf_slam/](baseline/ekf_slam/), with external replay, metrics, and visualization tools. | Fixed-seed saved-data replay with known and nearest-neighbor association; original clean and stored noisy observations reported separately. |
| **B — Continuous-discrete EKF-SLAM** | Manually written coupled state/covariance RK4 in JAX, discrete sequential landmark updates, Joseph covariance updates, and zero estimated disturbance. | Known-association replay on A's saved datasets; standalone propagation, known-landmark filtering, and unknown-map SLAM tests. |
| **C — Input-spline MHE-SLAM** | Reuses B's dynamics, integration, measurement model, initialization, and EKF updates; optimizes disturbance coefficients over each look-back window. | Fixed and moving windows with known associations, constant/smooth/zero disturbances, visibility changes, warm starts, and numerical diagnostics. |

**B vs. C** isolates the incremental effect of input-spline optimization. **A vs. B** characterizes the model and numerical implementation change; **A vs. C** is the overall practical comparison. An improvement over A alone is insufficient evidence of an MHE benefit. Paired runs use identical saved truth, commands, observations, and noise within each experiment.

## Completed work and validation records

| Milestone / stage | Implemented and validated work | Evidence |
| --- | --- | --- |
| **1 — Baseline A** | Seed-7, 500-step reproduction; exact numerical repeatability; known/NN associations; accuracy, coverage, covariance, and timing metrics; replay viewer and initialization audit. Original estimation logic is unchanged. | [Report](artifacts/milestone1/report.md), [initialization audit](artifacts/milestone1/landmark_initializations.md) |
| **2 — Spline integration** | Existing C++/pybind11 binding adapter; coefficient ordering, support, partition of unity, scaling, right endpoint, both disturbance channels, and JAX coefficient gradients. | [Build, interface, and validation](splines/README.md) |
| **3A — Differentiable propagation** | Continuous unicycle dynamics and input-noise covariance propagation; coupled JAX RK4; analytical/JAX/finite-difference Jacobians, step refinement, and both coefficient-gradient blocks. | [Report](artifacts/milestone3a/report.md), [interface](estimation/README.md) |
| **3B.1 — Known-landmark EKF** | Sequential range-bearing updates, Joseph covariance, wrapped innovations, masked observation slots, and gradients through the complete filter. | [Report](artifacts/milestone3b1/report.md) |
| **3B.2 — Baseline B / unknown-map SLAM** | Fixed-capacity augmented state, landmark covariance/cross-covariance initialization, persistent known IDs, inactive-slot isolation, overflow reporting, and paired saved-data replay. Explicit command/process-noise mapping from A is documented. | [Report](artifacts/milestone3b2/report.md) |
| **4A — Fixed-window objective and hardening** | Fixed arrival and requested measurement set; innovation quadratic; float64 gradient checks; checked numerical domain and covariance validation; independent numerical references. | [Report](artifacts/milestone4a/report.md), [hardening validation](artifacts/milestone4a_hardening/validation.md), [interface](estimation/STAGE4A.md) |
| **4B — Known-landmark optimization** | Checked SciPy L-BFGS-B using JAX gradients; constant-constrained/full-spline fits; constant and independently integrated sinusoidal truth; noiseless controls, repeatability, and coefficient-sensitivity diagnostics. | [Constant report](artifacts/milestone4b/report.md), [smooth report](artifacts/milestone4b_smooth/report.md), [optimizer interface](estimation/STAGE4B.md), [smooth notes](estimation/STAGE4B_SMOOTH.md) |
| **4C — Fixed-window MHE-SLAM** | Optimization through unknown-map SLAM with populated and empty arrival maps; fixed birth/update plans, exactly-once initialization measurements, full covariance, gradients, and paired B/C errors. | [Report](artifacts/milestone4c/report.md), [validation](artifacts/milestone4c/validation.md), [interface](estimation/STAGE4C.md) |
| **4C visibility extension** | Explicit unlimited/360° and 0.2–6 m/180° forward sensors; true-pose visibility before noise, delayed landmark births, empty-scan tests, combined maps, and paired noise realizations. | [Report](artifacts/milestone4c_visibility/report.md), [validation](artifacts/milestone4c_visibility/validation.md), [sensor assumptions](estimation/STAGE4C_VISIBILITY.md) |
| **5A — Spline warm-start projection** | Integral least-squares projection over the shifted overlap, knot-split quadrature, conditioning/rank diagnostics, cached projection maps, and explicit continuation for unresolved directions. | [Report](artifacts/milestone5a/report.md), [interface and policies](estimation/STAGE5A.md) |
| **5B — Moving horizon** | Independent forward-EKF arrivals, causal boundary accounting, fresh RK4 basis grids, projected/clipped versus zero starts, measurement-time optimization including empty scans, and pose/map revision diagnostics. Six seed-7 cases, three full windows each, 36 fits. | [Report](artifacts/milestone5b/report.md), [validation](artifacts/milestone5b/validation.md), [interface](estimation/STAGE5B.md) |
| **5C — Extended diagnostics** | Six cases extended to 11 consecutive windows each: **66 windows / 132 fits**. Endpoint/interior disturbance errors, full whitened sensitivities, visibility/birth audits, repeatability, finite differences, covariance checks, and compilation/runtime profiles. | [Report](artifacts/milestone5c/report.md), [validation](artifacts/milestone5c/validation.md), [methods](estimation/STAGE5C.md) |
| **Window-policy experiments** | Paired constant/smooth forward-sensor runs comparing every-scan, knot-time, and reserved-interval policies, including live filtering between fits, causal versus retrospective errors, and deadline accounting. | [Report](artifacts/window_policies/report.md) |
| **JAX preparation reuse** | Production runtime-data snapshots and a bounded cache of reusable public-JAX evaluation, value/gradient, and checked-reference programs; lazy evaluation-only filtering. Saved replays, gradients, and complete optimizer histories match preserved implementations bit for bit. | [Report](artifacts/preparation_reuse/report.md), [implementation](estimation/prepared_slam.py), [408-test record](artifacts/preparation_reuse/pytest_final.xml) |

Stage documents and saved reports describe their respective checkpoints. Statements there about later work being pending are historical; the preparation-reuse report describes the current production execution path. Earlier datasets and experiment artifacts are retained.

## Estimation method

### Robot, landmarks, and covariance

The continuous-time robot model is

$$
\begin{aligned}
\dot p_x &= (v+w_v)\cos\theta,\\
\dot p_y &= (v+w_v)\sin\theta,\\
\dot\theta &= \omega+w_\omega,\\
\dot\ell_j &= 0.
\end{aligned}
$$

Here $v,\omega$ are commanded inputs and $w_v,w_\omega$ are unknown mean disturbances. The SLAM state contains robot pose and stationary 2D landmark positions. Range-bearing observations update or initialize landmarks sequentially; initialization retains robot–landmark and landmark–landmark cross-covariances. Known IDs supply association identities, never true landmark coordinates.

Between observations, manually written JAX RK4 integrates the coupled state and covariance:

$$
\dot{\hat x}=f(\hat x,u,w),\qquad
\dot P=AP+PA^\top+GQ_cG^\top,
$$

with dynamics, Jacobians, inputs, and disturbances evaluated at every RK4 stage. $Q_c$ is the continuous-time linear/angular input-noise spectral density; it is distinct from deterministic spline disturbances and from A's discrete process covariance. The [Baseline B report](artifacts/milestone3b2/report.md) derives the rotate–translate–rotate command convention and phase-specific noise mapping used to match A's first-order prediction moments.

Discrete updates use stable linear solves and Joseph covariance updates. Internal heading is unwrapped; bearing innovations and reported heading errors wrap to $[-\pi,\pi)$. Metrics use the initial-prior reference frame without post-hoc map alignment. Inactive landmark storage remains neutral, and covariance checks operate on the active subspace. JAX float64 is required.

### Spline disturbance and objective

For a look-back window $[t-L,t]$, elapsed time $\sigma\in[0,L]$, spline degree $d$, segment count $M$, and $\alpha=M/L$,

$$
w(t-L+\sigma)=\left[I_2\otimes\boldsymbol b_M^d(\alpha\sigma)^\top\right]c(t),
\qquad c=[c_v;c_\omega]\in\mathbb R^{2(M+d)}.
$$

The uniform, unclamped convention is

$$
\boldsymbol b_M^d(s)=[b^d(s+d),b^d(s+d-1),\ldots,b^d(s-M+1)]^\top.
$$

Every basis value comes from `bspline_module.UniformBSpline(degree, M).basis_vector(s)` in the sibling C++ library. Basis arrays are computed outside JAX at all four RK4 stage times and rebuilt when the grid or spline geometry changes. Differentiation is with respect to coefficients. For cubic splines the nonzero right-endpoint weights are $[1/6,4/6,1/6]$; degree zero retains the dependency's half-open right endpoint, as documented in the [spline notes](splines/README.md).

For each candidate, rerun the complete EKF from a frozen arrival and minimize

$$
J_t(c)=\sum_k r_k(c)^\top S_k(c)^{-1}r_k(c),
\qquad c^\star(t)=\arg\min_c J_t(c).
$$

Here $r_k(c)$ is the range-bearing innovation and $S_k(c)$ its covariance. This is the **innovation quadratic**, with no log-determinant, coefficient penalty, or smoothing regularizer. JAX differentiates through propagation, initialization, innovations, innovation covariances, gains, and updates. Association, slot, and birth/update decisions remain fixed within each optimization. A birth consumes its observation once without an innovation term. All requested records must be valid; the checked optimizer stops on invalid candidates rather than optimizing a partial measurement sum.

The controlled reference uses cubic splines, $M=4$, $L=5$ s, 14 coefficients, RK4 steps of 0.025 s, and scans every 0.1 s. L-BFGS-B uses coefficient bounds $[-0.5,0.5]$ with `ftol=1e-12`, `gtol=1e-6`, `maxiter=500`, `maxfun=2000`, and `maxls=40`. These are retained experiment settings, not generally tuned defaults for other problems.

### Moving-window information handling

An **independent zero-disturbance forward EKF** supplies the full augmented arrival posterior at $a=t-L$. It includes observations through $a$; window replay consumes only $a<t_k\le t$. Optimized MHE states, maps, covariances, and inputs do not feed back into this arrival filter. Intermediate arrival times are propagated causally without future measurements. Full-length MHE begins at the first scheduled scan with a complete horizon.

The reference runs at every eligible scheduled scan, including zero-detection scans. First-window coefficients start at zero. Later projected starts use the Stage 5A overlap projection and explicit continuation, followed by componentwise clipping to the existing bounds. A separate zero-start fit provides a paired comparison. Reported MHE states/maps are the optimized window's terminal posterior. Overlapping measurements are replayed from each window's own arrival, with no boundary observation reused within that replay.

Production [MovingHorizonSLAM](estimation/moving_horizon.py) now owns a prepared-program cache. Window data remain immutable snapshots; compatible executable programs are reused across changing numerical inputs. Filtering can request evaluation alone. Every optimizer trial still performs its checked replay and separate value/gradient replay, and each solve retains its reference-gradient checks.

## Setup

Run commands from the repository root. The recorded environment is Python **3.12.6**, NumPy **2.0.2**, SciPy **1.14.1**, Matplotlib **3.9.2**, pytest **8.3.3**, JAX/JAXLIB **0.4.35**, and pybind11 **3.0.4** on an Apple M1 CPU. Historical Stage 5C/window-policy cache adapters are pinned to JAX 0.4.35; upgrades require revalidation.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-baseline.txt \
  'jax[cpu]==0.4.35' 'jaxlib==0.4.35' 'pybind11==3.0.4'
```

[requirements-baseline.txt](requirements-baseline.txt) contains the Baseline A dependencies; the additional packages above support the differentiable estimator and spline binding. Building the extension also requires a C++11 compiler, CMake ≥3.12, and Python development files.

The spline dependency must be a sibling checkout of [byu-magicc/bsplines_library](https://github.com/byu-magicc/bsplines_library/tree/uniform_development), branch **`uniform_development`**. If absent:

```sh
git clone --branch uniform_development https://github.com/byu-magicc/bsplines_library.git ../bsplines_library
```

The validated dependency commit is `bb334d0f75cd0a244c73c0de3468d049e0185ebe`. Build into this repository's ignored `build/` directory using the active Python environment:

```sh
git -C ../bsplines_library branch --show-current
git -C ../bsplines_library rev-parse HEAD
cmake -S ../bsplines_library -B build/bsplines_library \
  -DCMAKE_BUILD_TYPE=Release -DPYBIND11_FINDPYTHON=ON \
  -DPython_EXECUTABLE="$(command -v python3)"
cmake --build build/bsplines_library --config Release --parallel 2
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
export JAX_ENABLE_X64=true
python3 -B -c 'import bspline_module; print(bspline_module.__file__)'
```

This reuses the sibling source without modifying it. Rebuild for a different Python ABI/platform. See [splines/README.md](splines/README.md) for full build and endpoint details.

## Tests and experiment entry points

After setup, run the complete suite:

```sh
python3 -B -m pytest -q
```

The latest saved full run reports **408 tests, zero failures, zero errors, and zero skips** in [pytest_final.xml](artifacts/preparation_reuse/pytest_final.xml), with [stdout](artifacts/preparation_reuse/pytest_final_stdout.txt). This is the saved preparation-reuse validation record. Coverage includes basis conventions, RK4 convergence, Jacobians, covariance augmentation, finite-difference coefficient gradients, causal arrivals, measurement/birth accounting, warm starts, invalid-domain behavior, window policies, cache isolation, and preserved-reference equivalence.

Replay A and B on the same saved seed-7 dataset, writing fresh results outside the historical artifacts:

```sh
python3 -B -m benchmarks.estimator_a \
  --dataset artifacts/milestone1/dataset.npz --repeats 3 --output /tmp/bspline_mhe_estimator_a
python3 -B -m benchmarks.estimator_b \
  --dataset artifacts/milestone1/dataset.npz --repeats 2 --output /tmp/bspline_mhe_estimator_b
```

To generate A's original seed-7, 500-step experiment in a new directory:

```sh
python3 -B -m benchmarks.estimator_a \
  --seed 7 --steps 500 --repeats 3 --output /tmp/bspline_mhe_milestone1
```

The remaining entry points are below; `python3 -B -m MODULE --help` lists options where supported. Optimization runs can take substantial time. Commands write to their default artifact directories unless an output override is shown; saved reports contain the exact historical commands, configurations, and validation outputs.

| Task | Command |
| --- | --- |
| Hardened fixed-window objective | `python3 -B -m benchmarks.milestone4a --output /tmp/bspline_mhe_stage4a` |
| Constant known-landmark optimization | `python3 -B -m benchmarks.milestone4b --output /tmp/bspline_mhe_stage4b` |
| Smooth known-landmark optimization | `python3 -B -m benchmarks.milestone4b_smooth --output /tmp/bspline_mhe_stage4b_smooth` |
| Fixed-window SLAM, both arrival configurations | `python3 -B -m benchmarks.milestone4c --output /tmp/bspline_mhe_stage4c` |
| Sensor visibility experiments | `python3 -B -m benchmarks.milestone4c_visibility --output /tmp/bspline_mhe_visibility` |
| Warm-start projection validation | `python3 -B -m benchmarks.milestone5a --output /tmp/bspline_mhe_stage5a` |
| Six short moving-horizon cases | `python3 -B -m benchmarks.milestone5b --case all --output /tmp/bspline_mhe_stage5b` |
| Stage 5C saved-result report and figures | `python3 -B -m benchmarks.milestone5c --report-only` |
| Stage 5C saved-data validation, including one repeated solve | `python3 -B -m benchmarks.milestone5c --validate` |
| Window-policy comparison using the current prepared path | `python3 -B -m benchmarks.window_policy_comparison --output /tmp/bspline_mhe_window_policies` |
| Saved-input preparation/solver equivalence and profiling | `python3 -B -m benchmarks.preparation_reuse` |
| Complete short filtering-update profile | `python3 -B -m benchmarks.preparation_reuse --filter-updates-only` |

Stage 5C's default `python3 -B -m benchmarks.milestone5c` reuses completed saved cases; its validation procedure is in the [execution record](artifacts/milestone5c/validation.md). The current window-policy driver defaults to `artifacts/preparation_reuse/window_policies/` and refuses to overwrite `artifacts/window_policies/`. The historical 92-fit comparison used the earlier benchmark cache adapter; that full comparison has **not** been rerun with the prepared production path.

## Recorded findings and limitations

### Accuracy and optimization

Baseline A's original runner consumes clean observations despite generating noisy pairs. The external harness preserves that behavior as `original` and separately selects stored noisy observations as `noisy`. Its noisy nearest-neighbor case produces duplicate tracks and substantially worse errors; those results remain in the [baseline report](artifacts/milestone1/report.md).

Baseline B is reproducible on both saved observation modes with known associations. Its noisy replay has worse position, heading, and map errors than A. The [A/B report](artifacts/milestone3b2/report.md) documents the differing update semantics and noise mapping; matching prediction moments does not make their corrections identical.

Fixed-window optimization reconstructs identifiable constant and smooth disturbances in controlled cases. Smooth truth uses analytic sinusoids integrated independently of the estimator, outside the exact cubic-spline model family. Lower innovation cost does not consistently improve pose or map accuracy, including some empty-map and finite-visibility experiments.

Stage 5C makes this mixed result explicit. Position RMSE below uses projected starts at the same 11 report times per scenario, in the anchored simulation frame:

| Sensor / disturbance | Baseline B position RMSE (m) | MHE position RMSE (m) |
| --- | ---: | ---: |
| Unlimited / constant | 0.23103 | 0.09671 |
| Unlimited / smooth | 0.04182 | 0.12307 |
| Unlimited / zero | 0.06230 | 0.10625 |
| Forward / constant | 0.19228 | 0.13776 |
| Forward / smooth | 0.06111 | 0.05841 |
| Forward / zero | 0.02470 | 0.04812 |

These are six **single-seed deterministic cases with overlapping windows**, not Monte Carlo evidence. Heading, map coverage/errors, separate disturbance RMSE, and per-window results are in the [Stage 5C report](artifacts/milestone5c/report.md).

Stage 5C also found:

- Right-endpoint disturbance RMSE exceeds the prespecified interior RMSE in both channels in all six scenarios. Some left endpoints are worse still; symmetric basis support alone does not explain the errors.
- The final two forward/constant windows have local whitened sensitivity rank 12/14. Feasible terminal-coefficient probes change the terminal pose while leaving the objective unchanged in the final window.
- All 132 fits report SciPy success through function-reduction stopping, but none satisfies projected-gradient `gtol=1e-6`. Success does not establish stationarity, a unique optimum, or accurate inputs.
- Projected starts use 4,812 total iterations versus 5,618 from zero, but require more iterations in 16/66 windows and clip in 55/66 windows.

Reported EKF covariances condition on fitted coefficients and **exclude coefficient uncertainty**. Covariance ellipses and single-trajectory consistency diagnostics are not empirical coverage guarantees.

### Runtime and window policies

The [window-policy experiment](artifacts/window_policies/report.md) compares every-scan fits with knot-time and reserved-interval fits over 8.75 s. Knot policies reduce solves from 38 to four per case and total computation by roughly four to five times, with mixed accuracy and worse current-input reconstruction. The reserved policy also shortens measured history from 5 to 3.75 s. The every-scan policy remains the reference/default; none of those historical runs meets its measured deadlines.

The later [preparation-reuse measurements](artifacts/preparation_reuse/report.md) show the current implementation's narrower runtime improvement:

| Measured operation | Result |
| --- | ---: |
| Warm complete filtering update, empty scan | Mean 2.638 ms; p95 2.943 ms |
| Warm complete filtering update, observed scan | Mean 2.640 ms; p95 2.719 ms |
| Representative full optimization, all prepared programs warm | 8.203 s |
| Same optimization, all prepared programs cold | 16.846 s |

The representative optimization starts from zero coefficients. “Warm” refers to previously compiled programs; prewarming time is excluded from the warm solve measurement.

Filtering measurements use five warm samples per input and include buffer preparation, C++ stage-basis evaluation, command/data preparation, checked replay, and synchronization. The cold first filtering update still misses the 0.1 s scan budget. Optimization timings cover the wrapper's preparation/checks/solve, excluding saved-input loading, the already-built window factory, and downstream final replay. The representative solve uses 79 iterations and 85 function/gradient calls; coefficients, costs, termination, and complete trial histories match the preserved implementation bit for bit.

Warm filtering fits the measured scan budget; **full optimization remains slower than both the 0.1 s scan and 1.25 s knot intervals**. These CPU microbenchmarks do not establish sustained real-time operation. Compilation and steady execution are reported separately. The unchanged checked replay plus separate value/gradient replay remains a major optimization cost.

## Inspect Baseline A replay and associations

The external viewer adapts the original Matplotlib animation layout and reuses its robot and covariance drawing helpers. It reads saved datasets and estimator results without running simulation or estimation, so playback does not affect benchmark timing.

```sh
python3 -B -m benchmarks.visualize_estimator_a --mode noisy --association nn --backend QtAgg
python3 -B -m benchmarks.visualize_estimator_a --mode original --association known --backend QtAgg
```

`--mode original` selects the original clean-observation experiment; `--mode noisy` selects the stored-noisy-observation replay. Both support `--association known` and `--association nn`. Defaults read `artifacts/milestone1/`; use `--dataset path/to/dataset.npz` for another directory, or `--replay path/to/results.npz` to select an explicit result whose metadata determines the mode and association. The adapter rejects inconsistent observations, frame counts, and track indices.

Use the **frame slider**, **Play/Pause**, **Previous/Next**, and **Next issue** buttons. Keyboard controls are **Space** to play/pause, **Left/Right** to step and pause, **Home/End** to go to the first/last frame, and **N** to jump to the next incorrect match or duplicate initialization, wrapping at the end. Playback stops at the last frame; Play then restarts. Frame indices start at zero; displayed step numbers start at one. `--interval-ms` changes playback speed; `--frame` selects the initial frame.

The map shows executed and estimated paths, robot positions/headings, true landmarks, and active estimated tracks. Labels `Tj/Li` identify track index `j` and its initialization truth ID `i`. Duplicate tracks are magenta. Current measurements are green for correct matches, red for incorrect matches, blue for new landmarks, magenta for duplicate initialization, and gray for rejection or unavailable association. The side panel reports time, pose errors, track counts, and observation-level decisions. Matplotlib's toolbar provides pan/zoom.

Solid rays project consumed range/bearing from the true pose; dotted rays project from the estimated pose; dashed links connect the estimated endpoint to the selected track. These use recorded posterior poses, not pre-correction innovations. Correctness uses immutable track birth IDs; labels cannot certify that a track remains unmixed after wrong associations. Labels and counts include only landmarks initialized by the current frame.

Interactive playback needs a Matplotlib GUI backend; `QtAgg` uses an optional Qt binding such as PyQt5. Omit `--backend` to use the configured backend. For a headless snapshot:

```sh
python3 -B -m benchmarks.visualize_estimator_a --mode noisy --association nn \
  --frame 22 --snapshot /tmp/noisy_nn_frame22.png
python3 -B -m pytest -q tests/test_visualize_estimator_a.py
```

An example [incorrect-association frame](artifacts/visualization/noisy_nn_incorrect.png) is retained. The original `simSLAM.run` live plotting and `-g` GIF export are unchanged.

### Diagnose landmark initializations

```sh
python3 -B -m benchmarks.diagnose_initializations
python3 -B -m pytest -q tests/test_diagnose_initializations.py
```

This external tool replays the saved seed-7, 500-step noisy NN experiment and observes the original association function's candidate calculations without changing its code, threshold, or decisions. The [chronological report](artifacts/milestone1/landmark_initializations.md) and [JSON audit](artifacts/milestone1/landmark_initializations.json) retain initialization triggers, prior tracks sharing the truth ID, candidate innovations/covariances/distances, gate outcomes, duplicate counts, and exact parity checks against the saved replay.

Diagnostic timings include tracing overhead and do not replace baseline timings. Run outside debugger/coverage tracing sessions. `--dataset`, `--replay`, and `--output` override paths; no simulation is regenerated.

## Repository guide

| Path | Purpose |
| --- | --- |
| [baseline/ekf_slam/](baseline/ekf_slam/) | Preserved original discrete EKF-SLAM and deferred Victoria Park code. |
| [models/](models/) | JAX unicycle, range-bearing, and augmented SLAM models/Jacobians. |
| [splines/](splines/) | C++ binding adapter, disturbance reconstruction, and overlap projection. |
| [estimation/](estimation/) | Coupled RK4, EKF/SLAM, checked objectives/optimizer, moving horizon, experimental window policies, prepared JAX programs, and stage notes. |
| [simulation/](simulation/) | Reproducible continuous-time truth, disturbances, sensor visibility, and saved measurement generation. |
| [benchmarks/](benchmarks/) | A/B replay, fixed/moving-window experiments, metrics, diagnostics, profiling, report generation, and visualization. |
| [tests/](tests/) | Numerical validation, replay parity, information accounting, and implementation-equivalence tests. |
| [artifacts/](artifacts/) | Saved datasets/configurations, fitted histories, metrics, figures, test output, validation, and preservation records. |

## Remaining validation gates

Milestone 6 is pending. Required work includes paired **A/B, B/C, and A/C** comparisons, first with known association and then nearest-neighbor association; Monte Carlo trials with means, spread, and confidence intervals; abrupt disturbances, increased noise, sparse measurements, and broader spline/horizon sensitivity studies. A's existing NN replay does not complete the B/C nearest-neighbor requirement. Associations must remain fixed during each differentiable fit.

Select Monte Carlo trial count from runtime profiling and a specified statistical precision target. Proposed pilots in earlier reports have not been performed. Broader accuracy and runtime validation remains necessary beyond the current deterministic cases; lower innovation cost and short-run stability do not establish general superiority.

**Victoria Park integration and benchmarking remain behind the simulation/comparison hard gate.** Deferred issue **VP-001** requires inspecting and finite-difference checking the reported `vpSLAM.py` input-Jacobian inconsistency before any authorized correction. Moving-window reassociation is a future research extension. Spline MPC, output-spline MHE, differential-flatness MHE, and full-state-trajectory optimization remain outside this project's current scope.

## References

1. C. P. Evans, A. Pelaez, and R. W. Beard, *Application of Uniform B-splines to Planning, Control, and Estimation*, “Moving Horizon Estimation Using Input Splines,” pp. 13–14; Algorithm 1.
2. [BYU MAGICC — B-Spline Library, `uniform_development`](https://github.com/byu-magicc/bsplines_library/tree/uniform_development).
3. [Project research plan and acceptance criteria](project.md).
