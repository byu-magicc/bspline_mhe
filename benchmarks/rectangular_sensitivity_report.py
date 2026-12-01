"""Plots and a concise interpretation of saved Stage 1 sensitivity arrays."""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


COLORS = dict(zero='0.5', linear_only='#0072B2', angular_only='#7A5195', proposed='#D55E00')
LABELS = dict(zero='Zero', linear_only='Linear only', angular_only='Angular only', proposed='Both (proposed)',
              illustration_a='Illustration A — unselected', illustration_b='Illustration B — unselected')


def load_npz(path):
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def make_figures(output, arrays, results):
    paths = []
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}):
        def save(fig, name):
            for ext in ('png', 'pdf'):
                fig.savefig(output/(name+'.'+ext), dpi=250, bbox_inches='tight')
                paths.append(name+'.'+ext)
            plt.close(fig)

        fig = plt.figure(figsize=(13.2, 6.7), layout='constrained')
        grid = fig.add_gridspec(2, 2)
        map_ax = fig.add_subplot(grid[:, 0])
        error_ax = fig.add_subplot(grid[0, 1])
        angle_ax = fig.add_subplot(grid[1, 1], sharex=error_ax)
        for name, color in COLORS.items():
            x = arrays[name+'_poses']
            style = '--' if name in ('linear_only', 'angular_only') else '-'
            map_ax.plot(x[:, 0], x[:, 1], color=color, ls=style, lw=1.6, label=LABELS[name])
            error_ax.plot(arrays['times'], arrays[name+'_position_deviation'], color=color, ls=style, label=LABELS[name])
            angle_ax.plot(arrays['times'], np.rad2deg(arrays[name+'_heading_deviation']), color=color, ls=style)
        map_ax.scatter(*arrays['landmark_map'].T, marker='x', color='black', s=35, label='Original landmarks')
        map_ax.set(xlabel='x (native length units)', ylabel='y (native length units)', aspect='equal',
                   title='Four deterministic trajectories · frozen commands')
        map_ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=2, fontsize=8)
        error_ax.set(title='Accumulated position departure from zero input bias',
                     ylabel='Position difference (native units)')
        error_ax.legend(ncol=2, fontsize=8)
        angle_ax.set(ylabel='Signed heading difference (°)', xlabel='Time (s)')
        for ax in (map_ax, error_ax, angle_ax):
            ax.grid(alpha=.2)
        for segment in results['segments']:
            if segment['case'] == 'proposed' and segment['kind'] == 'turn':
                for ax in (error_ax, angle_ax):
                    ax.axvspan(segment['start'], segment['end'], color='0.9', zorder=-3)
        save(fig, 'trajectory_deviations')

        fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.7), sharex=True, layout='constrained')
        for name in ('linear_only', 'angular_only', 'proposed'):
            for column, field in enumerate(('normalized_measurement_difference', 'normalized_one_scan_difference')):
                rms = np.sqrt(np.mean(arrays[name+'_'+field]**2, axis=1))
                for channel in range(2):
                    axes[channel, column].plot(arrays['scan_times'], rms[:, channel], color=COLORS[name], label=LABELS[name],
                                               ls='--' if name != 'proposed' else '-')
        for channel, label in enumerate(('Range difference / 10 units', 'Bearing difference / 10°')):
            for column in range(2):
                axes[channel, column].set(ylabel=label, ylim=(0., None))
                axes[channel, column].grid(alpha=.2)
                axes[channel, column].legend(fontsize=8)
            axes[channel, 0].axhline(1., color='0.5', ls=':', lw=1)
            axes[channel, 0].set_ylim(0., 1.04)
        axes[0, 0].set_title('Accumulated from t=0 · RMS over two fixed IDs/scan')
        axes[0, 1].set_title('One-scan effect · identical arrival reset every 0.1 s')
        for ax in axes[1]:
            ax.set_xlabel('Time (s)')
        fig.suptitle('Noise-normalized predicted measurement differences · frozen observation sets')
        save(fig, 'normalized_measurement_differences')

        diagnostics = results['sensitivity']['proposed']
        window = diagnostics['five_second_reset_windows']
        ends = [w['end'] for w in window]
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), layout='constrained')
        ratio = [r['singular_values'][-1]/r['singular_values'][0] if r['singular_values'][0] else np.nan
                 for r in diagnostics['per_scan']]
        axes[0].semilogy(arrays['scan_times'], ratio, color='#0072B2')
        axes[0].axhline(1/30., color='0.5', ls=':', label='Condition-number threshold κ = 30')
        axes[0].set(ylabel='Instantaneous σmin / σmax', xlabel='Time (s)', title='Two-parameter scaled measurement Jacobian at proposed biases')
        axes[0].legend(fontsize=8)
        axes[1].plot(ends, [w['condition'] for w in window], color='#7A5195')
        axes[1].axhline(30., color='0.5', ls=':')
        axes[1].set(ylabel='Five-second scaled κ', xlabel='Window end (s)',
                    title='Window derivatives reset at a fixed, exactly known arrival')
        for channel, color in enumerate(('#0072B2', '#D55E00')):
            axes[2].semilogy(ends, [w['column_norms'][channel] for w in window], color=color,
                             label='Linear column' if channel == 0 else 'Angular column')
        axes[2].axhline(1., color='0.5', ls=':', label='Unit standardized-vector norm')
        axes[2].set(ylabel='Scaled column Euclidean norm', xlabel='Window end (s)',
                    title='Sensitivity strength is distinct from conditioning')
        axes[2].legend(fontsize=8, ncol=3)
        for ax in axes:
            ax.grid(alpha=.2)
        save(fig, 'local_sensitivity')
    return paths


def verify_saved_metrics(arrays, results):
    """Recompute plotted deviations and normalized predictions independently."""
    from benchmarks.rectangular_sensitivity import CASES, SCALE, SOURCE, digest
    data = load_npz(SOURCE/'dataset.npz')
    frozen = json.loads((SOURCE/'frozen_inputs.json').read_text())
    for name, value in frozen['hashes'].items():
        assert digest(SOURCE/name) == value, name
    nodes = data['scan_nodes']
    assert np.array_equal(arrays['fixed_ids'], data['ids'][nodes, :2])
    base = arrays['zero_poses']
    for name in CASES:
        x = arrays[name+'_poses']
        delta = x-base
        theta = np.arctan2(np.sin(delta[:, 2]), np.cos(delta[:, 2]))
        position = np.hypot(delta[:, 0], delta[:, 1])
        np.testing.assert_allclose(position, arrays[name+'_position_deviation'], rtol=0, atol=1e-14)
        np.testing.assert_allclose(theta, arrays[name+'_heading_deviation'], rtol=0, atol=1e-14)
        point_delta = arrays['fixed_landmarks']-x[nodes, None, :2]
        prediction = np.stack((np.hypot(point_delta[:, :, 0], point_delta[:, :, 1]),
                               np.arctan2(point_delta[:, :, 1], point_delta[:, :, 0])-x[nodes, None, 2]), axis=-1)
        difference = prediction-arrays['zero_predictions']
        difference[:, :, 1] = np.arctan2(np.sin(difference[:, :, 1]), np.cos(difference[:, :, 1]))
        normalized = difference/arrays['noise_std']
        np.testing.assert_allclose(normalized, arrays[name+'_normalized_measurement_difference'], rtol=0, atol=1e-13)
        m = results['cases'][name]
        np.testing.assert_allclose([max(position), position[-1]],
                                  [m['maximum_position_difference'], m['final_position_difference']], rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.sqrt(np.mean(normalized**2, axis=(0, 1))),
                                  m['accumulated_measurements']['rms_sigma'], rtol=0, atol=1e-13)
    assert np.array_equal(SCALE, arrays['parameter_scales'])
    return dict(saved_arrays_verified=True, fixed_ids_verified=True, frozen_inputs_unchanged=True,
                coefficient_optimizations_executed=0, stage2_executed=False,
                alternatives_selected_or_frozen=False)


def report(output):
    arrays = load_npz(output/'analysis.npz')
    result = json.loads((output/'results.json').read_text())
    validation = verify_saved_metrics(arrays, result)
    before = json.loads((output/'before_sha256.json').read_text())
    changed = [name for name, value in before.items() if not Path(name).is_file() or
               hashlib.sha256(Path(name).read_bytes()).hexdigest() != value]
    assert not changed, changed
    validation['existing_files_preserved'] = len(before)
    figures = make_figures(output, arrays, result)
    tests = {}
    if (output/'pytest.xml').exists():
        root = ET.parse(output/'pytest.xml').getroot()
        tests = {k: sum(int(s.get(k, 0)) for s in root.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
        assert tests['failures'] == tests['errors'] == 0
    write_json(output/'validation.json', dict(**validation, tests=tests, figures=figures))
    proposed = result['cases']['proposed']
    local = result['sensitivity']['proposed']
    windows = local['five_second_reset_windows']
    conditions = [w['condition'] for w in windows if w['condition'] is not None]
    norms = np.asarray([w['column_norms'] for w in windows])
    minimum = [w['singular_values'][-1] for w in windows]
    table = []
    for name, case in result['cases'].items():
        wv, wo = case['parameters']
        zr, zb = case['accumulated_measurements']['rms_sigma']
        table.append(f'| {LABELS[name]} | {wv:g}, {wo:g} | {case["maximum_position_difference"]:.4f} / '
                     f'{case["final_position_difference"]:.4f} | {case["maximum_heading_difference_deg"]:.3f} | {zr:.4f} / {zb:.4f} |')
    segments = []
    for row in result['segments']:
        if row['case'] == 'proposed':
            segments.append(f'| {row["kind"]} {row["start"]:.1f}–{row["end"]:.1f} | {row["entry_position_error"]:.3f} | '
                            f'{row["maximum_position_error"]:.3f} | {row["exit_position_error"]:.3f} | '
                            f'{row["maximum_heading_error_deg"]:.3f} | {row["range_rms_sigma"]:.3f} / {row["bearing_rms_sigma"]:.3f} |')
    primary = proposed['accumulated_measurements']
    one_scan = proposed['one_scan_reset_measurements']
    single_linear = result['cases']['linear_only']
    fd = result['validation']['fd_checks']
    outside = {k: v['frozen_id_predictions_outside_fov'] for k, v in result['cases'].items()}
    switches = {k: v['scans_with_changed_top_two_selection'] for k, v in result['cases'].items()}
    lines = [
        '# Rectangular Stage 1 follow-up: disturbance magnitude and measurement sensitivity', '',
        '**Analysis only. No Stage 2, EKF fit, MHE optimization, new noisy dataset, or alternative selection. '
        'All frozen Stage 1 inputs and existing results are unchanged.**', '',
        '## Disturbance effects', '',
        'All trajectories start at the frozen `[180,50,0]` and use its 800 held-command RK4 intervals over 20 s. '
        'Lengths remain native source units. The four requested cases isolate the two constant channels; '
        'two unselected illustrations show physical/sensor tradeoffs within the unchanged ±0.5 coefficient bounds. '
        'Every measurement column below uses the same 400 frozen landmark IDs at the same 200 scan times.', '',
        '| Case | (w_v, w_omega) [units/s, rad/s] | Position departure max / final [units] | Max heading departure [°] | Range / bearing RMS [sensor σ] |',
        '| --- | --- | ---: | ---: | ---: |', *table, '',
        f'Linear-only departure peaks at {single_linear["maximum_position_difference"]:.4f} units and cancels to '
        f'{single_linear["final_position_difference"]:.2e} at the end of the two closed loops. '
        'An endpoint-only test would miss this within-loop effect. Angular bias dominates the proposed accumulated departure. '
        'Combined effects are not assumed to add linearly at finite amplitude.', '',
        '![Trajectory deviations](trajectory_deviations.png)', '',
        '*Four primary trajectories and accumulated differences from the zero-bias trajectory. Gray strips identify the original turns. '
        'These are deterministic truth comparisons, not estimated trajectories.*', '',
        'The proposed-case segment table reports inherited entry error, maximum/exit error, maximum heading departure, '
        'and normalized measurement RMS at scans strictly after each segment start through its end. '
        'Entry heading error continues to affect later motion. The full four-case and illustrative segment records, '
        'including error-vector changes, are in [segments.csv](segments.csv); those changes do not isolate a reset-state causal effect.', '',
        '| Segment [s] | Entry position | Maximum position | Exit position | Max heading [°] | Range / bearing RMS [σ] |',
        '| --- | ---: | ---: | ---: | ---: | ---: |', *segments, '',
        '## What the sensor sees', '',
        f'For both proposed disturbances, accumulated range/bearing differences have RMS '
        f'**{primary["rms_sigma"][0]:.3f} / {primary["rms_sigma"][1]:.3f} σ** and maxima '
        f'{primary["max_abs_sigma"][0]:.3f} / {primary["max_abs_sigma"][1]:.3f} σ. '
        'Normalize range by 10 native units and wrapped bearing difference by 10° (0.1745329252 rad). '
        'No noisy residual or innovation is being evaluated: these are differences of predicted means.', '',
        f'When both hypotheses instead start each scan from the **same frozen arrival pose** and propagate only 0.1 s, '
        f'the proposed range/bearing RMS effects are **{one_scan["rms_sigma"][0]:.6f} / '
        f'{one_scan["rms_sigma"][1]:.6f} σ**, with maxima {one_scan["max_abs_sigma"][0]:.6f} / '
        f'{one_scan["max_abs_sigma"][1]:.6f} σ. '
        'The range-bearing model has exactly zero direct dependence on disturbance when pose is held fixed. '
        'Its sensitivity to inputs comes through integration into pose. Thus a multi-unit accumulated trajectory '
        'departure is compatible with a very small one-scan measurement effect.', '',
        '![Normalized measurement differences](normalized_measurement_differences.png)', '',
        '*Per-scan RMS over the two fixed IDs, separated into accumulated history and same-start one-scan effects. '
        'Right-column axes have smaller scales; the dotted left-column line is one sensor standard deviation.*', '',
        'Observation sets are the frozen proposed-truth IDs in original scan/slot order. They are never recomputed for '
        'measurement differences, AD, finite differences, or window derivatives. All eight original landmarks and '
        'the unlimited-range, 180°, cap-two sensor are retained. As a separate discrete audit, counts of frozen-ID '
        f'predictions outside each case’s FOV are `{outside}`; scans whose recomputed top-two selection differs are '
        f'`{switches}`. Those switches are not treated as smooth sensitivity and do not add/drop derivative rows.', '',
        '## Local sensitivity and conditioning', '',
        'JAX differentiates the existing manual RK4 and range-bearing model with respect to the **two constant parameters**, '
        'not spline coefficients. Physical Jacobians are saved. For conditioning, rows are divided by their sensor '
        'standard deviations and columns multiplied by fixed positive scales `[0.25,0.002]`. '
        'The resulting dimensionless columns describe unit fractional changes at the proposed magnitudes. '
        'Condition numbers depend on that declared parameter scaling; column cosine separately shows directional similarity. '
        'The prespecified weak-conditioning diagnostic is rank<2, scaled κ>30, or absolute column cosine>0.95.', '',
        f'The full 20 s stacked Jacobian at the proposed point has rank {local["full_history"]["rank"]}, '
        f'scaled singular values `{local["full_history"]["singular_values"]}`, '
        f'κ={local["full_history"]["condition"]:.3f}, and column cosine {local["full_history"]["column_cosine"]:.3f}. '
        f'Weak instantaneous scan intervals are `{local["weak_instant_intervals"]}`. '
        'Near complete loops the net effect of a constant linear bias nearly cancels, weakening instantaneous '
        'linear sensitivity even though earlier measurements retain information.', '',
        f'For all 151 five-second windows, sensitivities are reset to zero at a fixed, exactly known arrival pose, '
        'rather than carrying pre-window parameter dependence. This is computed using '
        '`B_reset(t,a)=B_global(t)-Phi(t,a) B_global(a)` with the unicycle transition and verified against '
        'direct window differentiation at ends 5, 10 and 20 s. '
        f'Window ranks span {min(w["rank"] for w in windows)}–{max(w["rank"] for w in windows)}, '
        f'κ spans {min(conditions):.3f}–{max(conditions):.3f}, and minimum singular values span '
        f'{min(minimum):.4f}–{max(minimum):.4f}. Weak window-end intervals are `{local["weak_window_intervals"]}`. '
        f'Scaled linear-column norms span {norms[:,0].min():.4f}–{norms[:,0].max():.4f}; '
        f'angular norms span {norms[:,1].min():.4f}–{norms[:,1].max():.4f}. '
        'Both are below one in every window: a parameter change equal to its proposed magnitude has '
        'a subunit linearized standardized mean-vector effect, even with an exactly known arrival and map. '
        'A full-rank, reasonably conditioned matrix can therefore still have weak absolute sensitivity. '
        'This first-order norm is not a detection-power estimate or confidence bound.', '',
        '![Local measurement sensitivities](local_sensitivity.png)', '',
        '*Instantaneous singular-value ratio, five-second reset-window conditioning, and scaled sensitivity strength '
        'at the proposed biases. Conditioning and signal amplitude are separate diagnostics.*', '',
        'These local rank statements hold with **landmark coordinates and initial/arrival poses known exactly**. '
        'The audit excludes arrival uncertainty, unknown-map/gauge coupling, stochastic process covariance and EKF corrections. '
        'It does not establish joint SLAM identifiability, identifiability of fourteen moving-window spline coefficients, '
        'or optimizer convergence.', '',
        '## Interpretation and unselected alternatives', '',
        f'**Detectability:** every individual proposed mean shift is below one sensor σ. '
        f'The idealized pooled whitened mean-vector separation over all 400 observations is '
        f'{primary["idealized_pooled_mean_separation"]:.3f}, versus '
        f'{single_linear["accumulated_measurements"]["idealized_pooled_mean_separation"]:.3f} for linear bias alone. '
        'This indicates a potentially detectable accumulated angular-driven pattern under the exact-pose/map, '
        'independent sensor-noise assumptions. It is not a significance test for actual EKF innovations: '
        'state/map uncertainty and process noise can absorb or obscure the pattern. The proposed linear bias '
        'is particularly weak relative to this sensor noise, even in the optimistic known-map analysis. '
        'The full-run accumulated separation does not transfer directly to a five-second look-back '
        'with parameter dependence reset at its arrival; the local window effects are much smaller.', '',
        '**Local identifiability:** both constant directions can be locally distinct when data are stacked, '
        'conditional on the fixed nuisance quantities. That says neither that they are well estimated at the proposed '
        'amplitudes nor that the full MHE-SLAM problem is identifiable. **Actual convergence and accuracy** '
        'require the separately authorized paired estimator experiment and cannot be inferred here.', '',
        'If a stronger model-mismatch signal is desired, two configurations to consider, subject to approval, '
        'are the unselected illustrations. Illustration A, `[+0.45,−0.005]`, increases angular accumulation to −5.73° over 20 s while leaving '
        '0.05 native units/s of headroom below the linear coefficient bound. Illustration B, '
        '`[+0.45,−0.01]`, gives −11.46° and a substantially larger departure from the box. '
        'Their measured departures and normalized signals appear in the comparison table. '
        'They illustrate increased signal at the cost of geometric distortion; neither is recommended on the basis '
        'of estimator performance. Merely increasing the linear bias is limited by the unchanged bounds. '
        '**Neither alternative is selected, frozen, or used to generate new measurements. User approval is required '
        'before changing the existing scenario.**', '',
        '## Validation and reproduction', '',
        f'Float64 AD agrees with central finite differences at dimensionless steps 1e-3 and 1e-4, '
        'corresponding to physical steps `[2.5e-4,2e-6]` and `[2.5e-5,2e-7]`. '
        f'Maximum measured scaled error is {max(c["max_scaled_absolute_error"] for c in fd):.3e}, '
        f'checked at rtol={result["validation"]["fd_rtol"]:g}, atol={result["validation"]["fd_atol"]:g}. '
        'Perturbations hold IDs, arrival data and the command grid fixed; angles use wrapped central differences. '
        f'Tests: `{tests}`. Saved-array metrics and frozen-input hashes pass; all {len(before)} captured '
        'pre-task files remain unchanged. No full suite or optimization was run.', '',
        '[Results and derivatives](results.json), [saved arrays](analysis.npz), [all segment records](segments.csv), '
        '[validation](validation.json), [execution/source record](execution.json). '
        'Each of the three figures also has a vector PDF with the same basename.', '',
        '```sh', 'export PYTHONPATH=build/bsplines_library', 'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m benchmarks.rectangular_sensitivity',
        'python3 -B -m pytest -q tests/test_rectangular_sensitivity.py --junitxml=artifacts/rectangular_baseline/sensitivity/pytest.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.rectangular_sensitivity --report-only', '```', '',
        '**Stopped after this Stage 1 follow-up. Stage 2 remains unapproved.**', '']
    (output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(output/'report.md'), validation=validation, tests=tests,
                          window_condition_min_max=[min(conditions), max(conditions)],
                          weak_scan_intervals=local['weak_instant_intervals'],
                          weak_window_intervals=local['weak_window_intervals'])), flush=True)
