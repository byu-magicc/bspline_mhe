# Rectangular Stage 1 follow-up: disturbance magnitude and measurement sensitivity

**Analysis only. No Stage 2, EKF fit, MHE optimization, new noisy dataset, or alternative selection. All frozen Stage 1 inputs and existing results are unchanged.**

## Disturbance effects

All trajectories start at the frozen `[180,50,0]` and use its 800 held-command RK4 intervals over 20 s. Lengths remain native source units. The four requested cases isolate the two constant channels; two unselected illustrations show physical/sensor tradeoffs within the unchanged ±0.5 coefficient bounds. Every measurement column below uses the same 400 frozen landmark IDs at the same 200 scan times.

| Case | (w_v, w_omega) [units/s, rad/s] | Position departure max / final [units] | Max heading departure [°] | Range / bearing RMS [sensor σ] |
| --- | --- | ---: | ---: | ---: |
| Zero | 0, 0 | 0.0000 / 0.0000 | 0.000 | 0.0000 / 0.0000 |
| Linear only | 0.25, 0 | 0.7156 / 0.0000 | 0.000 | 0.0274 / 0.0140 |
| Angular only | 0, -0.002 | 7.0773 / 4.6030 | 2.292 | 0.2849 / 0.1839 |
| Both (proposed) | 0.25, -0.002 | 7.2481 / 4.6146 | 2.292 | 0.2978 / 0.1930 |
| Illustration A — unselected | 0.45, -0.005 | 18.0894 / 11.6274 | 5.730 | 0.7394 / 0.4707 |
| Illustration B — unselected | 0.45, -0.01 | 36.0477 / 23.4673 | 11.459 | 1.4675 / 0.9010 |

Linear-only departure peaks at 0.7156 units and cancels to 1.05e-12 at the end of the two closed loops. An endpoint-only test would miss this within-loop effect. Angular bias dominates the proposed accumulated departure. Combined effects are not assumed to add linearly at finite amplitude.

![Trajectory deviations](trajectory_deviations.png)

*Four primary trajectories and accumulated differences from the zero-bias trajectory. Gray strips identify the original turns. These are deterministic truth comparisons, not estimated trajectories.*

The proposed-case segment table reports inherited entry error, maximum/exit error, maximum heading departure, and normalized measurement RMS at scans strictly after each segment start through its end. Entry heading error continues to affect later motion. The full four-case and illustrative segment records, including error-vector changes, are in [segments.csv](segments.csv); those changes do not isolate a reset-state causal effect.

| Segment [s] | Entry position | Maximum position | Exit position | Max heading [°] | Range / bearing RMS [σ] |
| --- | ---: | ---: | ---: | ---: | ---: |
| straight 0.0–2.0 | 0.000 | 0.641 | 0.641 | 0.229 | 0.026 / 0.018 |
| turn 2.0–2.1 | 0.641 | 0.686 | 0.684 | 0.241 | 0.045 / 0.036 |
| straight 2.1–4.0 | 0.684 | 1.708 | 1.708 | 0.458 | 0.073 / 0.078 |
| turn 4.0–4.1 | 1.708 | 1.708 | 1.692 | 0.470 | 0.165 / 0.055 |
| straight 4.1–7.0 | 1.692 | 3.447 | 3.445 | 0.802 | 0.154 / 0.140 |
| turn 7.0–7.1 | 3.445 | 3.501 | 3.495 | 0.814 | 0.326 / 0.066 |
| straight 7.1–9.0 | 3.495 | 3.673 | 3.668 | 1.031 | 0.284 / 0.148 |
| turn 9.0–9.1 | 3.668 | 3.668 | 3.644 | 1.043 | 0.270 / 0.054 |
| straight 9.1–12.0 | 3.644 | 3.644 | 3.558 | 1.375 | 0.206 / 0.165 |
| turn 12.0–12.1 | 3.558 | 3.633 | 3.627 | 1.387 | 0.319 / 0.108 |
| straight 12.1–14.0 | 3.627 | 4.692 | 4.688 | 1.604 | 0.303 / 0.225 |
| turn 14.0–14.1 | 4.688 | 4.688 | 4.664 | 1.616 | 0.408 / 0.117 |
| straight 14.1–17.0 | 4.664 | 6.812 | 6.809 | 1.948 | 0.347 / 0.301 |
| turn 17.0–17.1 | 6.809 | 6.915 | 6.909 | 1.960 | 0.613 / 0.141 |
| straight 17.1–19.0 | 6.909 | 7.248 | 7.243 | 2.177 | 0.550 / 0.297 |
| turn 19.0–19.1 | 7.243 | 7.243 | 7.220 | 2.189 | 0.516 / 0.116 |
| straight 19.1–20.0 | 7.220 | 7.220 | 4.615 | 2.292 | 0.480 / 0.156 |

## What the sensor sees

For both proposed disturbances, accumulated range/bearing differences have RMS **0.298 / 0.193 σ** and maxima 0.685 / 0.702 σ. Normalize range by 10 native units and wrapped bearing difference by 10° (0.1745329252 rad). No noisy residual or innovation is being evaluated: these are differences of predicted means.

When both hypotheses instead start each scan from the **same frozen arrival pose** and propagate only 0.1 s, the proposed range/bearing RMS effects are **0.002158 / 0.001203 σ**, with maxima 0.002495 / 0.002481 σ. The range-bearing model has exactly zero direct dependence on disturbance when pose is held fixed. Its sensitivity to inputs comes through integration into pose. Thus a multi-unit accumulated trajectory departure is compatible with a very small one-scan measurement effect.

![Normalized measurement differences](normalized_measurement_differences.png)

*Per-scan RMS over the two fixed IDs, separated into accumulated history and same-start one-scan effects. Right-column axes have smaller scales; the dotted left-column line is one sensor standard deviation.*

Observation sets are the frozen proposed-truth IDs in original scan/slot order. They are never recomputed for measurement differences, AD, finite differences, or window derivatives. All eight original landmarks and the unlimited-range, 180°, cap-two sensor are retained. As a separate discrete audit, counts of frozen-ID predictions outside each case’s FOV are `{'zero': 0, 'linear_only': 0, 'angular_only': 0, 'proposed': 0, 'illustration_a': 0, 'illustration_b': 0}`; scans whose recomputed top-two selection differs are `{'zero': 2, 'linear_only': 2, 'angular_only': 0, 'proposed': 0, 'illustration_a': 3, 'illustration_b': 7}`. Those switches are not treated as smooth sensitivity and do not add/drop derivative rows.

## Local sensitivity and conditioning

JAX differentiates the existing manual RK4 and range-bearing model with respect to the **two constant parameters**, not spline coefficients. Physical Jacobians are saved. For conditioning, rows are divided by their sensor standard deviations and columns multiplied by fixed positive scales `[0.25,0.002]`. The resulting dimensionless columns describe unit fractional changes at the proposed magnitudes. Condition numbers depend on that declared parameter scaling; column cosine separately shows directional similarity. The prespecified weak-conditioning diagnostic is rank<2, scaled κ>30, or absolute column cosine>0.95.

The full 20 s stacked Jacobian at the proposed point has rank 2, scaled singular values `[6.802805621039493, 0.5450610784115849]`, κ=12.481, and column cosine -0.470. Weak instantaneous scan intervals are `[[4.1000000000000005, 4.9], [7.1000000000000005, 8.3], [9.1, 10.700000000000001], [14.100000000000001, 15.100000000000001], [17.1, 20.0]]`. Near complete loops the net effect of a constant linear bias nearly cancels, weakening instantaneous linear sensitivity even though earlier measurements retain information.

For all 151 five-second windows, sensitivities are reset to zero at a fixed, exactly known arrival pose, rather than carrying pre-window parameter dependence. This is computed using `B_reset(t,a)=B_global(t)-Phi(t,a) B_global(a)` with the unicycle transition and verified against direct window differentiation at ends 5, 10 and 20 s. Window ranks span 2–2, κ spans 2.191–3.415, and minimum singular values span 0.2214–0.4068. Weak window-end intervals are `[]`. Scaled linear-column norms span 0.2449–0.4231; angular norms span 0.7439–0.9359. Both are below one in every window: a parameter change equal to its proposed magnitude has a subunit linearized standardized mean-vector effect, even with an exactly known arrival and map. A full-rank, reasonably conditioned matrix can therefore still have weak absolute sensitivity. This first-order norm is not a detection-power estimate or confidence bound.

![Local measurement sensitivities](local_sensitivity.png)

*Instantaneous singular-value ratio, five-second reset-window conditioning, and scaled sensitivity strength at the proposed biases. Conditioning and signal amplitude are separate diagnostics.*

These local rank statements hold with **landmark coordinates and initial/arrival poses known exactly**. The audit excludes arrival uncertainty, unknown-map/gauge coupling, stochastic process covariance and EKF corrections. It does not establish joint SLAM identifiability, identifiability of fourteen moving-window spline coefficients, or optimizer convergence.

## Interpretation and unselected alternatives

**Detectability:** every individual proposed mean shift is below one sensor σ. The idealized pooled whitened mean-vector separation over all 400 observations is 7.097, versus 0.616 for linear bias alone. This indicates a potentially detectable accumulated angular-driven pattern under the exact-pose/map, independent sensor-noise assumptions. It is not a significance test for actual EKF innovations: state/map uncertainty and process noise can absorb or obscure the pattern. The proposed linear bias is particularly weak relative to this sensor noise, even in the optimistic known-map analysis. The full-run accumulated separation does not transfer directly to a five-second look-back with parameter dependence reset at its arrival; the local window effects are much smaller.

**Local identifiability:** both constant directions can be locally distinct when data are stacked, conditional on the fixed nuisance quantities. That says neither that they are well estimated at the proposed amplitudes nor that the full MHE-SLAM problem is identifiable. **Actual convergence and accuracy** require the separately authorized paired estimator experiment and cannot be inferred here.

If a stronger model-mismatch signal is desired, two configurations to consider, subject to approval, are the unselected illustrations. Illustration A, `[+0.45,−0.005]`, increases angular accumulation to −5.73° over 20 s while leaving 0.05 native units/s of headroom below the linear coefficient bound. Illustration B, `[+0.45,−0.01]`, gives −11.46° and a substantially larger departure from the box. Their measured departures and normalized signals appear in the comparison table. They illustrate increased signal at the cost of geometric distortion; neither is recommended on the basis of estimator performance. Merely increasing the linear bias is limited by the unchanged bounds. **Neither alternative is selected, frozen, or used to generate new measurements. User approval is required before changing the existing scenario.**

## Validation and reproduction

Float64 AD agrees with central finite differences at dimensionless steps 1e-3 and 1e-4, corresponding to physical steps `[2.5e-4,2e-6]` and `[2.5e-5,2e-7]`. Maximum measured scaled error is 3.076e-08, checked at rtol=2e-05, atol=2e-07. Perturbations hold IDs, arrival data and the command grid fixed; angles use wrapped central differences. Tests: `{'tests': 6, 'failures': 0, 'errors': 0, 'skipped': 0}`. Saved-array metrics and frozen-input hashes pass; all 1235 captured pre-task files remain unchanged. No full suite or optimization was run.

[Results and derivatives](results.json), [saved arrays](analysis.npz), [all segment records](segments.csv), [validation](validation.json), [execution/source record](execution.json). Each of the three figures also has a vector PDF with the same basename.

```sh
export PYTHONPATH=build/bsplines_library
export MPLCONFIGDIR=/tmp/bspline_mhe_mpl
python3 -B -m benchmarks.rectangular_sensitivity
python3 -B -m pytest -q tests/test_rectangular_sensitivity.py --junitxml=artifacts/rectangular_baseline/sensitivity/pytest.xml -o junit_family=legacy
python3 -B -m benchmarks.rectangular_sensitivity --report-only
```

**Stopped after this Stage 1 follow-up. Stage 2 remains unapproved.**
