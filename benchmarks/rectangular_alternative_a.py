"""Prepare the approved Alternative A inputs only; no Stage 2 execution path."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import xml.etree.ElementTree as ET

import jax
import numpy as np

from benchmarks.rectangular_baseline import consecutive_intervals, runtime_projection
from simulation.rectangular_baseline import (analytical_truth, record_measurements,
                                             rk4_truth, scan_and_window_audit)


SOURCE = Path('artifacts/rectangular_baseline')
ROOT = SOURCE/'alternative_a'
APPROVED_DISTURBANCE = np.array([.45, -.005])
ESTIMATOR_FIELDS = ('times', 'controls', 'command_stages', 'phase_source',
    'continuous_input_noise_spectral_density', 'measurements', 'ids', 'mask',
    'scheduled', 'measurement_covariance', 'initial_pose', 'initial_covariance')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def load_npz(path):
    with np.load(path) as saved:
        return {key: saved[key] for key in saved.files}


def verify_parent():
    frozen = json.loads((SOURCE/'frozen_inputs.json').read_text())
    for name, expected in frozen['hashes'].items():
        assert sha256((SOURCE/name).read_bytes()) == expected, name
    return frozen


def approved_configuration():
    verify_parent()
    cfg = json.loads((SOURCE/'configuration.json').read_text())
    cfg.update(disturbance_v_omega=APPROVED_DISTURBANCE.tolist(),
               disturbance_reason='Alternative A explicitly approved by user independently of estimator results',
               approval='Alternative A dataset preparation approved; Stage 2 execution is NOT approved',
               dataset_variant='alternative_a', stage2_execution_approved=False)
    assert cfg['total_duration_seconds'] == 20. and cfg['seed'] == 7
    return cfg


def generate():
    """Use only the frozen source commands/grid and existing simulator functions."""
    cfg = approved_configuration()
    parent = load_npz(SOURCE/'dataset.npz')
    times, controls = parent['times'], parent['controls']
    truth = rk4_truth(cfg['initial_pose'], times, controls, APPROVED_DISTURBANCE)
    exact = analytical_truth(cfg['initial_pose'], times, controls, APPROVED_DISTURBANCE)
    discrepancy = np.max(np.abs(truth-exact), axis=0)
    assert np.all(discrepancy < 1e-4), discrepancy
    measurements = record_measurements(times, truth, cfg)
    reference_fields = ('times', 'controls', 'command_stages', 'phase_source',
                        'continuous_input_noise_spectral_density', 'landmark_map',
                        'original_commands', 'original_scan_times', 'original_nominal', 'nominal')
    arrays = {key: parent[key].copy() for key in reference_fields}
    arrays.update(truth=truth, exact_disturbed_truth=exact,
                  disturbance_truth=np.broadcast_to(APPROVED_DISTURBANCE, (len(times), 2)).copy(),
                  initial_pose=np.asarray(cfg['initial_pose'], dtype=float),
                  initial_covariance=np.asarray(cfg['initial_covariance']), **measurements)
    audit = scan_and_window_audit(times, measurements)
    separations = np.array([r['selected_bearing_separation_deg'] for r in audit['scans']])
    selected_ids = arrays['ids'][arrays['mask']]
    audit.update(distinct_observed_ids=sorted(np.unique(selected_ids).tolist()),
                 bearing_separation_deg=dict(minimum=float(separations.min()), maximum=float(separations.max()),
                    mean=float(separations.mean()), p05=float(np.percentile(separations, 5)),
                    median=float(np.median(separations)), p95=float(np.percentile(separations, 95))),
                 selected_range_min_max=[min(v for r in audit['scans'] for v in r['selected_ranges']),
                                         max(v for r in audit['scans'] for v in r['selected_ranges'])],
                 weak_scan_intervals=consecutive_intervals(audit['scans'], lambda r: r['weak_geometry']))
    for window in audit['windows']:
        window['correction_coverage'] = window['corrections']/window['observations'] if window['observations'] else 0.
        window['has_usable_measurements'] = bool(window['observations'] > 0 and window['corrections'] > 0)
    audit['all_windows_have_usable_measurements'] = all(w['has_usable_measurements'] for w in audit['windows'])
    audit['window_data_gate'] = 'each full window has supplied observations and repeated-ID correction opportunities; not an identifiability or estimator-validity guarantee'
    error = truth-parent['nominal']
    error[:, 2] = (error[:, 2]+np.pi) % (2*np.pi)-np.pi
    metrics = dict(maximum_position_departure=float(np.linalg.norm(error[:, :2], axis=1).max()),
                   final_position_departure=float(np.linalg.norm(error[-1, :2])),
                   maximum_heading_departure_rad=float(np.max(abs(error[:, 2]))),
                   final_heading_departure_rad=float(error[-1, 2]),
                   rk4_vs_exact_max_abs_pose_error=discrepancy.tolist(),
                   nominal_reference_preserved=True)
    estimator = {key: arrays[key].copy() for key in ESTIMATOR_FIELDS}
    return cfg, arrays, estimator, audit, metrics


def archive_bytes(arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def array_hashes(arrays):
    return {key: sha256(json.dumps([value.dtype.str, list(value.shape)], separators=(',', ':')).encode()
                       + np.ascontiguousarray(value).tobytes()) for key, value in arrays.items()}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'frozen_inputs.json').exists():
        verify_frozen(output)
        return
    if not (output/'before_sha256.json').exists():
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], text=True).split('\0')
        write_json(output/'before_sha256.json', {name: sha256(Path(name).read_bytes()) for name in sorted(set(names))
            if name and Path(name).is_file() and not Path(name).is_relative_to(output)})
    first, repeated = generate(), generate()
    cfg, arrays, estimator, audit, metrics = first
    assert cfg == repeated[0] and audit == repeated[3] and metrics == repeated[4]
    for group, other in ((arrays, repeated[1]), (estimator, repeated[2])):
        for key in group:
            np.testing.assert_array_equal(group[key], other[key])
        assert array_hashes(group) == array_hashes(other)
        assert archive_bytes(group) == archive_bytes(other)
    data_bytes, estimator_bytes = archive_bytes(arrays), archive_bytes(estimator)
    (output/'dataset.npz').write_bytes(data_bytes)
    (output/'estimator_inputs.npz').write_bytes(estimator_bytes)
    write_json(output/'configuration.json', cfg)
    write_json(output/'visibility.json', audit)
    write_json(output/'trajectory_metrics.json', metrics)
    runtime = runtime_projection(audit)
    runtime.pop('fifty_second_alternative', None)  # Duration is now explicitly approved as 20 s.
    write_json(output/'runtime_projection.json', runtime)
    write_json(output/'reproducibility.json', dict(repeated_arrays_bitwise_equal=True,
        repeated_config_and_diagnostics_equal=True, repeated_npz_bytes_and_sha256_equal=True,
        dataset_sha256=sha256(data_bytes), estimator_inputs_sha256=sha256(estimator_bytes),
        dataset_array_hashes=array_hashes(arrays), estimator_array_hashes=array_hashes(estimator)))
    names = ('configuration.json', 'dataset.npz', 'estimator_inputs.npz', 'visibility.json',
             'trajectory_metrics.json', 'runtime_projection.json', 'reproducibility.json')
    write_json(output/'frozen_inputs.json', dict(
        selected_scenario='user-approved Alternative A',
        approved_disturbance_v_omega=APPROVED_DISTURBANCE.tolist(),
        dataset_preparation_approved=True, stage2_execution_approved=False,
        coefficient_optimizations_executed=0,
        visibility_data_gate_passed=audit['all_windows_have_usable_measurements'],
        source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={str(p): sha256(p.read_bytes()) for folder in ('estimation', 'models', 'simulation', 'splines', 'benchmarks')
                       for p in Path(folder).glob('*.py')},
        parent_frozen_inputs_sha256=sha256((SOURCE/'frozen_inputs.json').read_bytes()),
        parent_dataset_sha256=sha256((SOURCE/'dataset.npz').read_bytes()),
        hashes={name: sha256((output/name).read_bytes()) for name in names},
        environment=dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
                         platform=platform.platform(), precision='float64')))
    print(json.dumps(dict(metrics=metrics, data_gate=audit['all_windows_have_usable_measurements'],
        visibility={k: v for k, v in audit.items() if k not in ('scans', 'windows')},
        coefficient_optimizations_executed=0)), flush=True)


def verify_frozen(output):
    verify_parent()
    frozen = json.loads((output/'frozen_inputs.json').read_text())
    for name, expected in frozen['hashes'].items():
        assert sha256((output/name).read_bytes()) == expected, name
    assert frozen['approved_disturbance_v_omega'] == APPROVED_DISTURBANCE.tolist()
    assert not frozen['stage2_execution_approved']
    return frozen


def figures(output, a, audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}):
        def save(fig, name):
            for extension in ('png', 'pdf'):
                fig.savefig(output/(name+'.'+extension), dpi=250, bbox_inches='tight')
                paths.append(name+'.'+extension)
            plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.7), layout='constrained')
        axes[0].plot(a['original_nominal'][:, 0], a['original_nominal'][:, 1], color='0.6', lw=3,
                     label='Original noise-free rectangle')
        axes[0].plot(a['truth'][:, 0], a['truth'][:, 1], color='#D55E00', lw=1.6, label='Approved Alternative A truth')
        axes[0].scatter(*a['landmark_map'].T, marker='x', c='black', s=40, label='Original eight landmarks')
        axes[0].scatter(180, 50, c='#009E73', marker='s', s=35, label='Initial pose')
        for identity, point in enumerate(a['landmark_map']):
            axes[0].annotate(str(identity), point, xytext=(4, 6), textcoords='offset points', fontsize=9)
        axes[0].set(xlabel='x (native length units)', ylabel='y (native length units)', aspect='equal',
                    title='Approved Alternative A · 20 s · truth only')
        axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.15), fontsize=8, ncol=2)
        deviation = np.linalg.norm(a['truth'][:, :2]-a['nominal'][:, :2], axis=1)
        axes[1].plot(a['times'], deviation, color='#D55E00')
        axes[1].set(xlabel='Time (s)', ylabel='Position departure (native units)', title='Departure from the reconstructed rectangle')
        for ax in axes:
            ax.grid(alpha=.2)
        save(fig, 'trajectory')

        rows = audit['scans']
        times = np.array([r['time'] for r in rows])
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.1), sharex=True, layout='constrained')
        axes[0].step(times, [r['geometric_count'] for r in rows], where='mid', color='0.4', label='Geometrically in FOV')
        axes[0].step(times, [r['observed_count'] for r in rows], where='mid', color='#0072B2', label='Recorded, cap two')
        axes[0].plot(times, [r['corrections'] for r in rows], '.', color='#009E73', label='Repeated-ID opportunities')
        birth = np.array([r['births'] for r in rows])
        axes[0].scatter(times[birth > 0], birth[birth > 0], marker='^', color='#D55E00', s=20, label='First-observation births')
        axes[0].set(ylabel='Landmarks / scan', title='Alternative A · original sensor and observation cap')
        axes[0].legend(ncol=2, fontsize=8)
        mask = a['selected_by_id'][a['scan_nodes']]
        for identity in range(8):
            axes[1].scatter(times[mask[:, identity]], np.full(mask[:, identity].sum(), identity), s=8)
        axes[1].set(ylabel='Recorded landmark ID', yticks=range(8))
        axes[2].plot(times, [r['selected_bearing_separation_deg'] for r in rows], color='#0072B2')
        axes[2].axhline(10., color='0.5', ls=':', label='Weak-bearing diagnostic threshold')
        axes[2].set(ylabel='Selected bearing separation (°)', xlabel='Time (s)')
        axes[2].legend(fontsize=8)
        for ax in axes:
            ax.axvspan(0., 5., color='0.93', zorder=-3)
            ax.grid(alpha=.2)
        save(fig, 'visibility')

        windows = audit['windows']
        end_times = [w['end'] for w in windows]
        fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.9), sharex=True, layout='constrained')
        axes[0].plot(end_times, [len(w['distinct_ids']) for w in windows], label='Distinct observed IDs', color='#0072B2')
        axes[0].plot(end_times, [w['empty_scans'] for w in windows], label='Empty scans', color='#D55E00')
        axes[0].set(ylabel='Count / five-second window', title='All 151 approved windows · data audit only')
        axes[1].plot(end_times, [w['corrections'] for w in windows], color='#009E73', label='Repeated-ID opportunities')
        axes[1].plot(end_times, [w['births'] for w in windows], color='0.5', label='First-observation births')
        axes[1].plot(end_times, [w['weak_scans'] for w in windows], color='#D55E00', label='Weak-bearing scans')
        axes[1].set(ylabel='Count / five-second window', xlabel='Window end time (s)')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        save(fig, 'window_coverage')
    return paths


def report(output):
    frozen = verify_frozen(output)
    a = load_npz(output/'dataset.npz')
    estimator = load_npz(output/'estimator_inputs.npz')
    cfg = json.loads((output/'configuration.json').read_text())
    audit = json.loads((output/'visibility.json').read_text())
    metrics = json.loads((output/'trajectory_metrics.json').read_text())
    runtime = json.loads((output/'runtime_projection.json').read_text())
    computed = scan_and_window_audit(a['times'], a)
    for key, value in computed.items():
        if key != 'windows':
            assert audit[key] == value, key
    for expected, saved in zip(computed['windows'], audit['windows']):
        for key, value in expected.items():
            assert saved[key] == value, key
    for key, value in estimator.items():
        np.testing.assert_array_equal(value, a[key])
    assert tuple(estimator) == ESTIMATOR_FIELDS
    assert audit['full_window_fits'] == 151
    position = np.hypot(*(a['truth'][:, :2]-a['nominal'][:, :2]).T)
    np.testing.assert_allclose([position.max(), position[-1]],
        [metrics['maximum_position_departure'], metrics['final_position_departure']], rtol=0, atol=1e-13)
    before = json.loads((output/'before_sha256.json').read_text())
    for name, expected in before.items():
        assert Path(name).is_file() and sha256(Path(name).read_bytes()) == expected, name
    plots = figures(output, a, audit)
    tests = {}
    if (output/'pytest.xml').exists():
        root = ET.parse(output/'pytest.xml').getroot()
        tests = {k: sum(int(s.get(k, 0)) for s in root.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
        assert tests['failures'] == tests['errors'] == 0
    usable = audit['all_windows_have_usable_measurements']
    validation = dict(approved_disturbance_v_omega=APPROVED_DISTURBANCE.tolist(),
        all_151_windows_have_measurements=usable, frozen_hashes_verified=True,
        existing_files_preserved=len(before), saved_visibility_and_metrics_verified=True,
        estimator_inputs_exclude_truth=True, tests=tests, figures=plots,
        stage2_executed=False, coefficient_optimizations_executed=0,
        unresolved_stage2_requirements=['phase-aware command adapter', 'per-window Qc slicing and validation',
            'causal independent arrivals with full cross-covariances', 'boundary and birth accounting regression validation'],
        reporting_source_sha256=sha256(Path(__file__).read_bytes()))
    write_json(output/'validation.json', validation)
    bearing = audit['bearing_separation_deg']
    heading = metrics['maximum_heading_departure_rad']*180/np.pi
    windows = audit['windows']
    lines = [
        '# Approved rectangular Alternative A — frozen preparation', '',
        '**Approved true disturbances: w_v=+0.45 native length units/s, w_omega=−0.005 rad/s, '
        'constant from t=0 through 20 s. Only dataset preparation is approved. Stage 2 has not been executed.**', '',
        '## Frozen configuration and trajectory', '',
        'The initial pose `[180,50,0]`, original eight landmarks, rectangular RTR commands/turn schedule, '
        '20 s duration, 0.1 s scans, 0.025 s RK4 grid, native length units and seed 7 are unchanged. '
        'The original prior is `1e-3 I_3`; range/bearing noise standard deviations are 10 native units and 10°. '
        'The original squared alpha coefficients and validated per-phase increment-to-Qc mapping are retained. '
        'The original unlimited-range, 180° sensor, zero extrinsics, no occlusion/missed-detection model, '
        'cap of two observations, and legacy selection order are preserved. '
        'True disturbances are deterministic mean inputs, separately from the mapped stochastic process-noise assumption; '
        'no stochastic process noise is injected into truth.', '',
        f'Position departure from the original reconstructed rectangle: maximum **{metrics["maximum_position_departure"]:.6f}** '
        f'and final **{metrics["final_position_departure"]:.6f} native units**. '
        f'Maximum heading departure is {heading:.6f}° (0.1 rad). '
        f'RK4 versus independent exact held-input flow has max absolute `[x,y,heading]` error '
        f'`{metrics["rk4_vs_exact_max_abs_pose_error"]}`, within the unchanged 1e-4 Stage 1 truth-validation threshold. '
        'The original noise-free sampled reference and reconstructed nominal path are preserved exactly.', '',
        '![Alternative A trajectory](trajectory.png)', '',
        '*Original rectangular reference, approved disturbed truth, original eight landmarks, and accumulated position departure. '
        'No EKF or MHE estimate is shown.*', '',
        '## Visibility and measurement coverage', '',
        '| Diagnostic | Alternative A |', '| --- | --- |',
        f'| Scheduled scans | {audit["scheduled_scans"]} |',
        f'| Selected visible IDs per scan, min–max | {audit["observed_count_min_max"]} |',
        f'| Geometrically visible IDs before cap, min–max | {audit["geometric_count_min_max"]} |',
        f'| Empty scans | {audit["empty_scans"]} |',
        f'| Total supplied observations / distinct IDs | {audit["total_observations"]} / {len(audit["distinct_observed_ids"])} |',
        f'| First-ID births / repeated-ID correction opportunities | {audit["births"]} / {audit["corrections"]} |',
        f'| Selected bearing separation: min / median / max | {bearing["minimum"]:.3f}° / {bearing["median"]:.3f}° / {bearing["maximum"]:.3f}° |',
        f'| Bearing separation: mean / p05 / p95 | {bearing["mean"]:.3f}° / {bearing["p05"]:.3f}° / {bearing["p95"]:.3f}° |',
        f'| Weak-bearing scans | {audit["weak_scans"]} |',
        f'| Minimum distinct IDs / repeated-ID observations per five-second window | {audit["minimum_window_distinct_ids"]} / {audit["minimum_window_corrections"]} |',
        f'| Worst window empty-scan count | {audit["maximum_window_empty_scans"]} |', '',
        f'Weak-geometry intervals (inclusive scan times) are `{audit["weak_scan_intervals"]}`. '
        'The unchanged diagnostic is fewer than two selected IDs or selected bearing separation below 10°. '
        'Birth/correction counts are deterministic known-ID opportunities, not executed EKF update statuses. '
        f'All **151/151 windows** contain usable observations and repeated-ID opportunities: **{usable}**. '
        f'Window observations range {min(w["observations"] for w in windows)}–{max(w["observations"] for w in windows)}; '
        f'repeated-ID coverage ranges {min(w["correction_coverage"] for w in windows):.3f}–{max(w["correction_coverage"] for w in windows):.3f}. '
        'This is a data-availability gate, not a proof of disturbance identifiability, valid optimizer trial regions or estimator success. '
        'Weak geometry is retained without altering the sensor, layout, disturbances or scan schedule. '
        'Every scan and window is recorded in [visibility.json](visibility.json).', '',
        '![Visibility](visibility.png)', '',
        '*Selected and geometric counts, first/repeated-ID opportunities, recorded IDs, and bearing separation. '
        'Shading marks the first five seconds; all scans remain in the dataset.*', '',
        '![Window coverage](window_coverage.png)', '',
        '*All five-second look-back windows ending at 5.0–20.0 s, with distinct IDs, empty scans, births, '
        'repeated IDs and weak geometry. No coefficient fit is run.*', '',
        '## Determinism and estimator information boundary', '',
        'The existing measurement recorder generates true-pose visibility and the original selection order, '
        'draws the same full eight-ID seed-7 Gaussian noise array at every scan, and records noisy range/bearing only for '
        'selected IDs. Alternative A visibility/selection is recomputed from its approved trajectory; the old scenario’s '
        'observation IDs are not substituted. The noise policy and covariance are unchanged. '
        'Repeated generation produces bitwise-identical arrays, configuration, diagnostics, per-array hashes, '
        'serialized compressed NPZ bytes and archive SHA-256 values. See [reproducibility.json](reproducibility.json).', '',
        '[dataset.npz](dataset.npz) contains truth/map reference data for audit and plotting. '
        '**Future estimators must consume only [estimator_inputs.npz](estimator_inputs.npz)**, whose explicit '
        'allowlist contains commanded inputs/stages, times, process/measurement noise, noisy measurements, '
        'association IDs/masks/schedule and the robot prior. It contains no true landmark coordinates, true disturbances '
        'or truth poses. Creating this archive adds no estimator functionality.', '',
        '## Projected runtime and remaining Stage 2 requirements', '',
        f'At the unchanged cadence, the experiment requires **151 full-window MHE fits**: 5.0 through 20.0 s inclusive. '
        f'The previous continuous-visibility benchmark measured {runtime["reference_first_update_seconds"]:.3f} s '
        f'for its first update including cold preparation and {runtime["reference_subsequent_mean_seconds"]:.3f} s '
        f'for subsequent mean execution. The unscaled projection is **{runtime["reference_rate_total_seconds"]/60:.2f} minutes** '
        '(first update + 150 subsequent means). '
        f'Using its subsequent p95 of {runtime["reference_subsequent_p95_seconds"]:.3f} s as a planning rate gives '
        f'**{runtime["reference_p95_rate_total_seconds"]/60:.2f} minutes**, not a confidence interval or upper bound. '
        'No new optimization timing was collected. Eight slots with two selected observations differ from the previous '
        '14-slot, 4–6-observation case; changed conditioning and optimizer iterations can change runtime. '
        'First-update time is not pure compilation, and all estimates exclude unmeasured rectangular execution costs. '
        'Checkpointing/resumability remains proposed work for the separately approved execution task.', '',
        'The dataset passes its measurement-availability gate, but Stage 2 is **not execution-ready** until separately '
        'authorized adapter work and validation address:', '',
        '1. **Phase-aware commands:** feed the saved interval-local stages to the existing prepared JAX path. '
        'A global right-continuous callback otherwise leaks the next phase into the previous RK4 endpoint. '
        '`rk4_slam_step` and `prepare_slam_window` support explicit stages; current arrival/moving-horizon wrappers '
        'do not yet expose all required wiring.',
        '2. **Per-window Qc:** slice the saved per-interval intensity array consistently with each arrival/window. '
        'Retain the validated RTR increment-variance/phase-duration mapping; do not substitute a constant Qc '
        'or pass the full-run array unchanged into a shorter window.',
        '3. **Independent arrivals and covariance:** preserve the zero-disturbance forward EKF and every '
        'robot–landmark/landmark–landmark cross-covariance, with no optimized MHE feedback into that filter.',
        '4. **Boundary and birth accounting:** arrivals include observations through the boundary; replay consumes '
        'only strictly later rows. A birth initializes once without also contributing a correction innovation. '
        'Known IDs and slot/birth/update decisions remain fixed during each future fit.', '',
        'No estimator equation, optimizer option, coefficient bound, arrival policy or warm-start implementation '
        'was changed or newly implemented in this preparation task.', '',
        '## Validation and reproduction', '',
        f'Tests: `{tests}`. All {len(before)} captured prior tracked/untracked files are unchanged, including '
        'the original Stage 1 and sensitivity outputs. Frozen hashes, saved-array trajectory metrics, '
        'the estimator-input allowlist and every visibility window are verified. '
        f'Source revision: `{frozen["source_revision"]}`; source/input hashes are in '
        '[frozen_inputs.json](frozen_inputs.json). [Configuration](configuration.json), '
        '[trajectory metrics](trajectory_metrics.json), [runtime projection](runtime_projection.json), '
        '[validation](validation.json). All three figures have PNG and vector PDF versions.', '',
        '```sh', 'export PYTHONPATH=build/bsplines_library', 'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m benchmarks.rectangular_alternative_a',
        'python3 -B -m pytest -q tests/test_rectangular_alternative_a.py --junitxml=artifacts/rectangular_baseline/alternative_a/pytest.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.rectangular_alternative_a --report-only', '```', '',
        'Completed/frozen inputs are verified and reused. For independent regeneration in a new directory, use '
        '`python3 -B -m benchmarks.rectangular_alternative_a --output /tmp/rectangular_alternative_a_reproduction`. '
        'Neither invocation has a Stage 2 execution path.', '',
        '**STOPPED after Alternative A dataset preparation. Stage 2 and all MHE coefficient optimizations '
        'remain unapproved.**', '']
    (output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(output/'report.md'), metrics=metrics,
        usable_windows=sum(w['has_usable_measurements'] for w in windows), full_windows=len(windows),
        tests=tests, coefficient_optimizations_executed=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    if not args.report_only:
        run(args.output)
    report(args.output)


if __name__ == '__main__':
    main()
