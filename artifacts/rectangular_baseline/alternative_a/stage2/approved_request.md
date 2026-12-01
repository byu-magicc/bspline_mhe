# Rectangular EKF-SLAM Alternative A — Stage 2 Paired Comparison

Work in `byu-magicc/bspline_mhe`.

## Objective

Stage 2 is now explicitly authorized for the approved rectangular Alternative A experiment.

Execute one deterministic paired comparison between:

**B:** Continuous-discrete EKF-SLAM with zero estimated disturbances.

**C:** Moving-window input-spline MHE-SLAM.

Use the previously frozen Alternative A dataset and configuration.

Read `AGENTS.md`, `project.md`, `README.md`, the Stage 1 reconstruction report, the disturbance-sensitivity report, the Alternative A preparation report, and the relevant estimator and benchmark code.

Briefly state your implementation plan, then proceed.

Do not modify the experimental geometry, true disturbances, sensor assumptions, measurement noise, optimizer settings, objective, arrival policy, coefficient bounds, or spline configuration.

## 1. Use the approved frozen dataset

Use:

`artifacts/rectangular_baseline/alternative_a/estimator_inputs.npz`

Verify the frozen input hashes before execution.

Approved configuration:

- Seed 7.
- Initial pose `[180,50,0]`.
- Original eight landmarks.
- Original rectangular rotate–translate–rotate command schedule.
- Duration 20 seconds.
- Scans every 0.1 seconds.
- RK4 integration step 0.025 seconds.
- True disturbances `w_v=+0.45` native length units/s and `w_omega=-0.005` rad/s.
- Cubic uniform B-splines, `M=4`, `L=5 s`.
- Known data association.
- Original sensor and noise assumptions.
- Existing coefficient bounds ±0.5.

The estimators must consume only the frozen estimator-input archive.

Ground-truth poses, landmark coordinates, and disturbances may be used only for post-estimation metrics and plotting.

Do not regenerate, modify, or replace the frozen dataset.

## 2. Implement required compatibility adapters

Before optimization, implement the minimal necessary adapter functionality.

### A. Phase-aware commands

Pass the saved interval-local command stages to the existing prepared JAX propagation and optimization path.

Ensure each RK4 stage receives the correct command, including at discontinuous command boundaries.

Do not substitute a right-continuous global callback if it causes a command from the next phase to enter the preceding interval.

### B. Per-window process-noise slicing

Use the frozen per-interval process-noise intensity arrays.

Slice them consistently for each arrival and MHE window.

Preserve the validated rotate–translate–rotate increment-variance to continuous-intensity mapping.

Do not substitute constant Qc or pass the full-run process-noise array into a shorter window.

### C. Preserve estimator accounting

Maintain:

- Independent zero-disturbance forward-EKF arrivals.
- Full robot–landmark and landmark–landmark cross-covariances.
- Boundary observations included in arrivals.
- Replay of only strictly later measurements.
- Exactly-once landmark initialization.
- Birth observations excluded from correction innovation cost.
- Fixed known association IDs during optimization.
- No feedback from optimized MHE states into the independent forward EKF.

Do not modify estimator equations or the innovation objective.

## 3. Mandatory pre-optimization validation gate

Before running any coefficient optimizations:

1. Verify phase-aware RK4 propagation against the saved nominal and disturbed truth trajectories.
2. Verify command-stage indexing at straight-to-turn and turn-to-straight boundaries.
3. Verify per-window Qc slicing against the frozen process-noise arrays.
4. Verify that every MHE window receives the correct timestamps, commands, measurements, masks, and process-noise intensities.
5. Verify independent forward-EKF arrivals, covariance dimensions, symmetry, and cross-covariance preservation.
6. Verify boundary accounting and exactly-once landmark initialization.
7. Run focused tests and relevant estimator regressions.

Use representative windows at the beginning, middle, and end of the experiment, including windows crossing turns.

**If any required validation fails, stop and report the failure. Do not start the 151-window optimization run.**

Do not weaken tests, tolerances, validity checks, or optimizer settings to pass this gate.

## 4. Execute the paired comparison

After the validation gate passes, run the approved experiment.

Use the existing:

- Prepared JAX execution path.
- Automatically differentiated EKF innovation objective.
- Projected/shifted spline coefficient warm starts.
- Reference-gradient and candidate-validity checks.
- Existing SciPy optimizer configuration.
- Existing arrival policy.
- Existing full-window every-scan MHE policy.

Run all 151 full-window optimizations from 5.0 through 20.0 seconds inclusive.

Do not skip windows or alter the scan interval.

Before 5.0 seconds, report the forward EKF only.

Use terminal optimized states and terminal spline evaluations for causal MHE plots and metrics.

Do not substitute retrospective interior-window estimates.

Accept and report negative results.

## 5. Checkpointing and runtime

Implement checkpointing and resumability without modifying the mathematical estimator.

Save after each completed fit:

- Window endpoint timestamp.
- Optimized spline coefficients.
- Terminal estimated state and covariance.
- Current estimated disturbances.
- Objective value.
- Optimizer termination status.
- Projected-gradient convergence diagnostics.
- Iteration and function-evaluation counts.
- Runtime measurements.
- Input and source hashes.

Preserve completed fits if execution is interrupted.

Do not silently rerun completed fits or reuse checkpoints with mismatched inputs or source versions.

Separate cold compilation/preparation costs from subsequent execution.

Report measured runtime and compare it with the Stage 1 projection.

Distinguish measurement-timestamp causality from actual real-time availability.

## 6. Produce professor-ready figures

Save new Stage 2 outputs under:

`artifacts/rectangular_baseline/alternative_a/stage2/`

Generate PNG and vector PDF versions of:

### A. Trajectory and landmark map

Show:

- Original noise-free rectangular reference.
- Disturbed true trajectory.
- Forward EKF-SLAM estimate.
- Causal moving-window MHE-SLAM estimate.
- Eight true landmarks.
- Final EKF and MHE landmark estimates.

Use equal spatial scaling and a clear legend.

Distinguish the pre-MHE startup interval.

### B. Position and heading errors

Compare EKF and MHE at identical scheduled scan timestamps from 5.0 through 20.0 seconds.

Use wrapped heading errors.

Report RMSE over the common interval.

### C. Current disturbance estimates

Show:

- Approved true disturbances.
- EKF zero-disturbance assumptions.
- Current causal MHE disturbance estimates.

Do not use retrospective reconstructed disturbances as current estimates.

### D. Visibility and correction accounting

Show visible IDs, actual corrections, landmark births, and weak-bearing intervals.

Distinguish supplied observations from observations actually consumed.

### E. Compact metrics table

Include:

- Position RMSE.
- Wrapped heading RMSE.
- Matched landmark RMSE and coverage.
- Linear disturbance RMSE.
- Angular disturbance RMSE.
- Known-association correctness and observation consumption.
- Optimizer success and projected-gradient convergence.
- Iteration and function-evaluation counts.
- Cold preparation/compilation and steady execution runtime.
- Real-time deadline feasibility.

All accuracy metrics must use the same physical timestamps and consistent native length units.

## 7. Validate results

Verify all reported metrics against saved arrays.

Check:

- Causal terminal-state indexing.
- Current disturbance evaluations.
- Landmark matching and coverage.
- Association and birth accounting.
- Frozen input hashes.
- Covariance symmetry and validity.
- Optimizer diagnostics.
- Deterministic report regeneration.

Run focused tests and relevant estimator regressions.

Do not modify the existing legacy floating-point regression merely to make it pass.

Do not begin Monte Carlo experiments, nearest-neighbor association comparisons, parameter tuning, or runtime refactoring.

## 8. Final report

Produce a concise report containing:

1. Configuration and source revision.
2. Confirmation that the frozen Alternative A inputs were used unchanged.
3. Adapter changes and pre-optimization validation results.
4. EKF versus MHE accuracy metrics.
5. Disturbance reconstruction performance.
6. Optimizer convergence and failure diagnostics.
7. Measured runtime and deadline feasibility.
8. Interpretation of straight segments, turns, and weak-bearing intervals.
9. Limitations of this single deterministic experiment.
10. Reproduction commands and artifact locations.

Do not claim statistical superiority from a single seed.

Do not equate SciPy success with first-order stationarity.

Do not claim that MHE is real-time merely because its estimates are causal in measurement timestamps.

## Mandatory stopping condition

After completing this single paired experiment, its figures, validation, and report:

**STOP.**

Do not tune the estimator, change disturbances, run additional scenarios, begin Monte Carlo benchmarking, or implement new estimation methods.

Report the results, including any negative findings.