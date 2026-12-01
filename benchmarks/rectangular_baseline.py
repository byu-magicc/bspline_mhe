"""Execute and report Stage 1 only; there is deliberately no optimization path."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import numpy as np
from PIL import Image

from simulation.rectangular_baseline import (configuration, original_commands, original_reference,
    integration_grid, rk4_truth, analytical_truth, record_measurements, scan_and_window_audit)


ROOT = Path('artifacts/rectangular_baseline')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrap(value):
    return (value+np.pi) % (2*np.pi)-np.pi


def reconstruct():
    cfg = configuration()
    commands = original_commands(cfg['steps'])
    original = original_reference(commands, cfg['initial_pose'])
    times, controls, intensity, phases = integration_grid(commands)
    nominal = rk4_truth(cfg['initial_pose'], times, controls, np.zeros(2))
    disturbance = np.asarray(cfg['disturbance_v_omega'])
    truth = rk4_truth(cfg['initial_pose'], times, controls, disturbance)
    exact = analytical_truth(cfg['initial_pose'], times, controls, disturbance)
    observations = record_measurements(times, truth, cfg)
    scan_nodes = observations['scan_nodes']
    nominal_error = nominal[scan_nodes]-original[1:]
    nominal_error[:, 2] = wrap(nominal_error[:, 2])
    with np.load('baseline/ekf_slam/code/savedData/500.npz') as archive:
        archived = archive['data'][:cfg['steps'], 6:9]
    np.testing.assert_array_equal(original[1:], archived)
    np.testing.assert_allclose(nominal_error[:, :2], 0., rtol=0, atol=1e-9)
    np.testing.assert_allclose(nominal_error[:, 2], 0., rtol=0, atol=1e-12)
    truth_error = np.max(np.abs(truth-exact), axis=0)
    if not np.all(truth_error < 1e-4):
        raise ValueError(f'Disturbed RK4 truth exceeds fixed 1e-4 native-unit/radian threshold: {truth_error}')
    refined_times, refined_controls, _, _ = integration_grid(commands, .0125)
    refined = rk4_truth(cfg['initial_pose'], refined_times, refined_controls, disturbance)
    refined_error = np.max(np.abs(refined[::2]-exact), axis=0)
    pose_difference = truth-nominal
    pose_difference[:, 2] = wrap(pose_difference[:, 2])
    turn_indices = np.flatnonzero(commands[:, 0] != 0)
    validation = dict(original_matches_archived_nominal_exactly=True,
        original_vs_rk4_max_abs_pose_error=np.max(np.abs(nominal_error), axis=0).tolist(),
        disturbed_rk4_vs_exact_flow_max_abs_pose_error=truth_error.tolist(),
        refined_rk4_vs_exact_flow_max_abs_pose_error=refined_error.tolist(),
        comparison_tolerances=dict(nominal_position_native_units=1e-9, nominal_heading_rad=1e-12,
                                   disturbed_exact_flow=1e-4),
        disturbance_max_position_departure=float(np.max(np.linalg.norm(pose_difference[:, :2], axis=1))),
        disturbance_final_position_departure=float(np.linalg.norm(pose_difference[-1, :2])),
        disturbance_final_heading_departure_rad=float(pose_difference[-1, 2]),
        nominal_xy_bounds=[nominal[:, :2].min(axis=0).tolist(), nominal[:, :2].max(axis=0).tolist()],
        disturbed_xy_bounds=[truth[:, :2].min(axis=0).tolist(), truth[:, :2].max(axis=0).tolist()],
        nominal_final_pose=nominal[-1].tolist(), disturbed_final_pose=truth[-1].tolist(),
        turns=[dict(index=int(i), interval_seconds=[float(i*.1), float((i+1)*.1)],
                    original_rtr=commands[i].tolist()) for i in turn_indices],
        stage=1, coefficient_optimizations_executed=0, paired_estimator_experiment_executed=False)
    arrays = dict(times=times, original_scan_times=np.arange(1, cfg['steps']+1)*.1,
        original_nominal=original, original_commands=commands, nominal=nominal, truth=truth,
        exact_disturbed_truth=exact, controls=controls,
        # Explicit per-interval stages preserve left/right command limits.
        command_stages=np.repeat(controls[:, None, :], 4, axis=1), phase_source=phases,
        continuous_input_noise_spectral_density=intensity,
        disturbance_truth=np.broadcast_to(disturbance, (len(times), 2)).copy(),
        landmark_map=np.asarray(cfg['landmark_coordinates']), **observations)
    return cfg, arrays, validation, scan_and_window_audit(times, observations)


def runtime_projection(audit):
    previous = json.loads(Path('artifacts/continuous_visibility/summary.json').read_text())['runtime']
    cold = previous['first_mhe_update_seconds']
    mean = previous['subsequent_mhe_updates_seconds']['mean']
    p95 = previous['subsequent_mhe_updates_seconds']['p95']
    count = audit['full_window_fits']
    return dict(reference='artifacts/continuous_visibility/summary.json',
        reference_first_update_seconds=cold, reference_subsequent_mean_seconds=mean,
        reference_subsequent_p95_seconds=p95, proposed_fits=count,
        reference_rate_total_seconds=cold+(count-1)*mean,
        reference_p95_rate_total_seconds=cold+(count-1)*p95,
        fifty_second_alternative=dict(scans=500, fits=451, reference_rate_total_seconds=cold+450*mean,
                                      reference_p95_rate_total_seconds=cold+450*p95),
        qualification='Unscaled planning extrapolation, not a confidence interval or a deadline guarantee. '
        'This case has 8 slots and at most 2 observations/scan versus 14 slots and 4-6 observations/scan; '
        'turning commands, original noise scale, weak geometry and iteration counts may change costs. '
        'One executable shape can be reused after phase-aware adapters are validated; first-call preparation remains separate.',
        management_proposal='After Stage 2 approval: checkpoint each fit and terminal replay, hash frozen inputs, '
        'resume from the last fitted coefficient/shift and its matching causal arrival. Do not skip windows or change solver settings.')


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if (output/'frozen_inputs.json').exists():
        frozen = json.loads((output/'frozen_inputs.json').read_text())
        for name, value in frozen['hashes'].items():
            assert digest(output/name) == value, name
        return
    if not (output/'before_sha256.json').exists():
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], text=True).split('\0')
        write_json(output/'before_sha256.json', {name: digest(Path(name)) for name in sorted(set(names))
            if name and Path(name).is_file() and not Path(name).is_relative_to(output)})
    cfg, arrays, validation, audit = reconstruct()
    write_json(output/'configuration.json', cfg)
    np.savez_compressed(output/'dataset.npz', **arrays)
    write_json(output/'reconstruction.json', validation)
    write_json(output/'visibility.json', audit)
    write_json(output/'runtime_projection.json', runtime_projection(audit))
    animations = {}
    for name in ('baseline/ekf_slam/outputGif/known.gif', 'baseline/ekf_slam/code/reference_task1.gif'):
        with Image.open(name) as image:
            animations[name] = dict(frames=image.n_frames, playback_frame_duration_ms=image.info.get('duration'),
                                    physical_duration_from_generator_seconds=image.n_frames*.1)
    frozen_names = ('configuration.json', 'dataset.npz', 'reconstruction.json', 'visibility.json', 'runtime_projection.json')
    write_json(output/'frozen_inputs.json', dict(stage=1, stage2_approved=False,
        coefficient_optimizations_executed=0,
        source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        environment=dict(python=platform.python_version(), numpy=np.__version__, jax=jax.__version__,
                         platform=platform.platform(), precision='float64'),
        animation_evidence=animations,
        hashes={name: digest(output/name) for name in frozen_names},
        source_hashes={str(p): digest(p) for folder in ('simulation', 'benchmarks', 'estimation', 'models')
                       for p in Path(folder).glob('*.py')}))
    print(json.dumps(dict(validation=validation, runtime=runtime_projection(audit),
        visibility={k: v for k, v in audit.items() if k not in ('scans', 'windows')})), flush=True)


def make_figures(output, a, audit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = []
    with plt.rc_context({'font.size': 11, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}):
        def save(fig, name):
            for ext in ('png', 'pdf'):
                fig.savefig(output/(name+'.'+ext), dpi=250, bbox_inches='tight')
                figures.append(name+'.'+ext)
            plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5.7), layout='constrained')
        axes[0].plot(a['original_nominal'][:, 0], a['original_nominal'][:, 1], color='0.65', lw=4,
                     label='Original discrete noise-free reference')
        axes[0].plot(a['nominal'][:, 0], a['nominal'][:, 1], '--', color='#0072B2', lw=1.5,
                     label='Continuous-time RK4 reconstruction')
        axes[0].plot(a['truth'][:, 0], a['truth'][:, 1], color='#D55E00', lw=1.6,
                     label='Proposed constant-disturbance truth')
        axes[0].scatter(*a['landmark_map'].T, c='black', marker='x', s=45, label='Original eight landmarks')
        axes[0].scatter(180, 50, c='#009E73', marker='s', s=45, label='Initial pose (180, 50, 0)')
        for i, point in enumerate(a['landmark_map']):
            axes[0].annotate(str(i), point, xytext=(4, 6), textcoords='offset points', fontsize=9)
        axes[0].set(xlabel='x (native length units)', ylabel='y (native length units)', aspect='equal',
                    title='Stage 1: source reconstruction and proposed truth')
        axes[0].legend(fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.16), ncol=2)
        error = a['nominal'][a['scan_nodes']]-a['original_nominal'][1:]
        axes[1].plot(a['original_scan_times'], np.linalg.norm(error[:, :2], axis=1), color='#0072B2')
        axes[1].set(xlabel='Time (s)', ylabel='Reconstruction position discrepancy (native units)',
                    title='RK4 versus unchanged discrete nominal trajectory')
        axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        for ax in axes:
            ax.grid(alpha=.2)
        save(fig, 'stage1_reconstruction')

        rows = audit['scans']
        t = [r['time'] for r in rows]
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.2), sharex=True, layout='constrained')
        axes[0].step(t, [r['geometric_count'] for r in rows], where='mid', color='0.35', label='In FOV before cap')
        axes[0].step(t, [r['observed_count'] for r in rows], where='mid', color='#0072B2', label='Recorded (cap = 2)')
        axes[0].plot(t, [r['corrections'] for r in rows], '.', color='#009E73', label='Repeated-ID opportunities')
        axes[0].plot(t, [r['births'] for r in rows], '^', ms=3, color='#D55E00', label='First-observation births')
        axes[0].set(ylabel='Landmarks / scan', title='Original unlimited-range, 180° sensor; no estimation executed')
        axes[0].legend(ncol=2, fontsize=8)
        selected = a['selected_by_id'][a['scan_nodes']]
        for identity in range(8):
            axes[1].scatter(np.asarray(t)[selected[:, identity]], np.full(selected[:, identity].sum(), identity), s=7)
        axes[1].set(ylabel='Recorded landmark ID', yticks=range(8))
        axes[2].plot(t, [r['selected_bearing_separation_deg'] for r in rows], color='#0072B2')
        axes[2].axhline(10., color='0.5', ls=':', label='Weak-geometry diagnostic threshold')
        axes[2].set(ylabel='Selected bearing separation (°)', xlabel='Time (s)')
        axes[2].legend(fontsize=8)
        for ax in axes:
            ax.axvspan(0., 5., color='0.93', zorder=-2)
            ax.axvline(5., ls=':', color='0.5')
            ax.grid(alpha=.2)
        save(fig, 'stage1_visibility')

        windows = audit['windows']
        fig, axes = plt.subplots(2, 1, figsize=(10, 5.8), sharex=True, layout='constrained')
        wt = [w['end'] for w in windows]
        axes[0].plot(wt, [len(w['distinct_ids']) for w in windows], label='Distinct recorded IDs', color='#0072B2')
        axes[0].plot(wt, [w['empty_scans'] for w in windows], label='Empty scans', color='#D55E00')
        axes[0].set(ylabel='Count / five-second window', title='Every full look-back window is retained')
        axes[0].legend(fontsize=9)
        axes[1].plot(wt, [w['corrections'] for w in windows], label='Repeated-ID opportunities', color='#009E73')
        axes[1].plot(wt, [w['weak_scans'] for w in windows], label='Weak-geometry scans', color='#D55E00')
        axes[1].set(ylabel='Count / five-second window', xlabel='Window end time (s)')
        axes[1].legend(fontsize=9)
        for ax in axes:
            ax.grid(alpha=.2)
        save(fig, 'stage1_windows')
    return figures


def consecutive_intervals(rows, predicate):
    result, start, previous = [], None, None
    for row in rows:
        if predicate(row):
            if start is None:
                start = row['time']
            previous = row['time']
        elif start is not None:
            result.append([start, previous])
            start = None
    if start is not None:
        result.append([start, previous])
    return result


def report(output):
    cfg = json.loads((output/'configuration.json').read_text())
    validation = json.loads((output/'reconstruction.json').read_text())
    audit = json.loads((output/'visibility.json').read_text())
    projection = json.loads((output/'runtime_projection.json').read_text())
    frozen = json.loads((output/'frozen_inputs.json').read_text())
    for name, value in frozen['hashes'].items():
        assert digest(output/name) == value, name
    with np.load(output/'dataset.npz') as saved:
        a = {k: saved[k] for k in saved.files}
    fresh = scan_and_window_audit(a['times'], a)
    assert fresh == audit
    assert len(a['scan_nodes']) == 200 and audit['full_window_fits'] == 151
    assert not list(output.glob('fit_*.json'))
    before = json.loads((output/'before_sha256.json').read_text())
    changed = [name for name, value in before.items() if not Path(name).exists() or digest(Path(name)) != value]
    assert not changed, changed
    figures = make_figures(output, a, audit)
    intervals = consecutive_intervals(audit['scans'], lambda r: r['weak_geometry'])
    write_json(output/'weak_intervals.json', dict(intervals=intervals, definition=audit['weak_definition']))
    tests = {}
    if (output/'pytest.xml').exists():
        import xml.etree.ElementTree as ET
        root = ET.parse(output/'pytest.xml').getroot()
        tests = {k: sum(int(s.get(k, 0)) for s in root.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
    write_json(output/'validation.json', dict(saved_visibility_recomputed_exactly=True,
        original_reference_matches_archived_data=True, protected_files_unchanged=len(before),
        coefficient_optimizations_executed=0, stage2_executed=False, figures=figures, tests=tests))
    spatial = validation['original_vs_rk4_max_abs_pose_error']
    text = [
        '# Rectangular baseline — Stage 1 reconstruction and feasibility', '',
        '**Stage 1 complete. No MHE coefficient optimizations or paired B/C estimator experiment were run. '
        'Stage 2 requires explicit approval of the frozen inputs and compatibility work below.**', '',
        '## Original source and duration evidence', '',
        'Source: `baseline/ekf_slam/code/simSLAM.py`, `generator.py`, `fieldSettings.py`; '
        '`write-up.tex` and the preserved Task 1 animations. The PNG contains no run-length or random-seed metadata. '
        'Both `outputGif/known.gif` and `code/reference_task1.gif` contain 200 frames. '
        'At the source generator’s 0.1 s step this supports a **200-step / 20 s** reconstruction. '
        'The write-up separately documents 500-step runs (50 s), and the CLI accepts arbitrary step counts. '
        'The exact PNG run length cannot be proven from source or metadata. The frozen proposal uses the animation-supported '
        '20 s duration; a 50 s alternative is costed below without running another scenario.', '',
        '| Item | Recovered value |', '| --- | --- |',
        '| Initial pose / prior covariance | `[180,50,0]`; `1e-3 I_3` |',
        '| Motion model | Discrete rotate–translate–rotate, not continuous integration |',
        '| Ordinary motion / mean speed | `[0,10,0]` per 0.1 s; 100 native length units/s |',
        '| Turn schedule | zero-based indices 20 and 40 modulo 50; 90° counterclockwise each |',
        '| First turn type | `[pi/4,10,pi/4]`, e.g. 2.0–2.1 s |',
        '| Second turn type | `[pi/4,0,pi/4]`, e.g. 4.0–4.1 s |',
        '| Later turns | 7.0–7.1, 9.0–9.1, 12.0–12.1, 14.0–14.1, 17.0–17.1, 19.0–19.1 s |',
        '| Sensor | unlimited range, inclusive ±90° FOV; at most 2 IDs per scan; colocated/aligned; no occlusion model |',
        '| Selection | actual legacy `markersInFov`: distance sort then absolute-bearing sort; original observation order retained |',
        '| Measurements | after every 0.1 s motion update; range/bearing standard deviations `[10,10°]` |',
        '| Discrete increment variance coefficients | `[0.05,0.001,0.05,0.01]**2` |', '',
        'There is no commanded angular velocity in the original interface: turns are angle increments. '
        'The existing validated B adapter assigns phases of 0.025/0.05/0.025 s. '
        'Its translation phase uses 200 native length units/s; a 45° rotation phase uses 10π rad/s. '
        'Ordinary intervals also retain this rotate/translate/rotate phase convention. '
        'Integration subdivides the middle phase into two 0.025 s steps; each RK4 step holds its own command at all stages. '
        'This arbitrary within-scan timing matches sampled endpoint moments, not an identified physical turn rate. '
        'The source does not declare SI length units, so no metre conversion is assumed.', '',
        'Original landmarks, in ID order (native units):', '',
        '```text', '\n'.join(f'{i}: ({p[0]:.12g}, {p[1]:.12g})' for i, p in enumerate(cfg['landmark_coordinates'])), '```', '',
        '## Reconstruction and proposed disturbances', '',
        'The unchanged generator’s `generateMotion` and `prediction` supply the discrete reference, '
        'which matches the first 200 nominal rows in the archived 500-step dataset exactly. '
        'Continuous reconstruction reuses the existing manual JAX RK4 and unicycle model, in float64, '
        'with zero covariance/no spline input. It executes no EKF measurement updates. '
        f'Maximum absolute sampled discrepancies `[x,y,wrapped heading]` are `{spatial}`. '
        'The internal continuous heading is unwrapped; the legacy heading wraps. '
        'The box bounds are x=90–387.0710678 and y=50–247.0710678. '
        'The original mixed rotation/translation steps cut two corners diagonally. The initial pose lies partway along the bottom edge; '
        'the first straight lasts 2.0 s, the two vertical straights last 1.9 s, and full horizontal straights last 2.9 s between turns.', '',
        'The proposal adds **w_v=+0.25 native length units/s and w_omega=−0.002 rad/s**, constant from t=0. '
        'The linear bias is 0.25% of interval-average straight speed; the angular bias accumulates to −0.04 rad (−2.29°) in 20 s. '
        'Both lie within the unchanged ±0.5 coefficient bounds. These choices were fixed from duration and geometry, '
        'before any estimator result; no disturbance model, landmark, or sensor change was made to improve performance. '
        f'The maximum position departure is {validation["disturbance_max_position_departure"]:.6f} native units '
        f'and final departure is {validation["disturbance_final_position_departure"]:.6f}. '
        'The trajectory remains a visibly rectangular repeated circuit with mildly curved/drifting sides. '
        f'The disturbed RK4 versus independent exact held-input flow error is '
        f'`{validation["disturbed_rk4_vs_exact_flow_max_abs_pose_error"]}`; at 0.0125 s refinement it is '
        f'`{validation["refined_rk4_vs_exact_flow_max_abs_pose_error"]}`. '
        'No stochastic odometry disturbance is injected into this proposed continuous truth; original stochastic input uncertainty '
        'is retained as the mapped estimator Qc assumption, separately from the deterministic mean biases.', '',
        '![Stage 1 reconstruction](stage1_reconstruction.png)', '',
        '*Original sampled reference, its continuous RK4 reconstruction, and the proposed disturbed truth with the unchanged eight landmarks. '
        'The discrepancy panel uses matched physical scan endpoints; neither panel contains estimated B/C trajectories.*', '',
        '## Visibility and frozen measurement data', '',
        f'{audit["scheduled_scans"]} scans; recorded count range {audit["observed_count_min_max"]}; '
        f'geometric in-FOV count range {audit["geometric_count_min_max"]}; {audit["empty_scans"]} empty scans. '
        f'There are {audit["total_observations"]} supplied observations: {audit["births"]} first-ID births '
        f'and {audit["corrections"]} repeated-ID correction opportunities. '
        'These are known-ID bookkeeping opportunities, not executed EKF statuses. '
        f'{audit["weak_scans"]} scans have weak selected geometry under the diagnostic of fewer than two observations '
        'or bearing separation below 10°. This threshold labels geometry and is not an observability theorem. '
        f'Each full five-second window contains at least {audit["minimum_window_distinct_ids"]} distinct IDs '
        f'and {audit["minimum_window_corrections"]} repeated-ID observations; '
        f'the largest window empty-scan count is {audit["maximum_window_empty_scans"]}. '
        'The original two-observation cap is retained even when more landmarks are geometrically visible. '
        'Counts alone do not establish identifiable disturbance channels; weak-bearing intervals remain in the dataset.', '',
        f'Weak scan intervals (inclusive scan timestamps): `{intervals}`. '
        'Full per-scan IDs, ordering, ranges, separation, births/corrections, and all five-second window audits '
        'are saved in [visibility.json](visibility.json) and [weak_intervals.json](weak_intervals.json).', '',
        '![Stage 1 visibility](stage1_visibility.png)', '',
        '*Geometric visibility, the original recorded cap, first/repeated-ID counts, recorded IDs, and bearing separation. '
        'Shading marks the five-second startup interval; all scans are retained.*', '',
        '![Stage 1 window audit](stage1_windows.png)', '',
        '*All full five-second windows, showing ID diversity, repeated-ID observations, weak scans and empty scans. No fit is run.*', '',
        'The frozen seed-7 dataset uses Gaussian range/bearing noise with the original covariance. '
        'It draws a full eight-ID noise array per scan before recording the selected IDs, following the current '
        'continuous simulator’s deterministic noise policy. This does not reproduce the original generator’s mixed '
        'odometry/measurement RNG stream or the PNG’s unknown noisy realization. The old runner also consumes the '
        'clean measurement pair despite its comments; this new proposed paired experiment consumes the explicitly stored noisy pair. '
        'Both future estimators will receive identical noisy measurements/IDs and commanded inputs; '
        'truth coordinates and disturbances are reserved for simulation, audits and reporting.', '',
        '## Runtime projection and Stage 2 compatibility', '',
        f'At 20 s, 200 scheduled scans give **{audit["full_window_fits"]} full-window fits** '
        '(t=5.0 through 20.0 s, every 0.1 s). '
        f'The previous continuous-visibility run measured a first update of {projection["reference_first_update_seconds"]:.3f} s '
        f'and subsequent mean/p95 of {projection["reference_subsequent_mean_seconds"]:.3f} / '
        f'{projection["reference_subsequent_p95_seconds"]:.3f} s. '
        f'The unscaled projection is **{projection["reference_rate_total_seconds"]/60:.2f} min** '
        f'(first update + 150 × subsequent mean). Using the previous per-update p95 as a planning rate gives '
        f'{projection["reference_p95_rate_total_seconds"]/60:.2f} min, not a confidence bound. '
        f'If the intended duration is instead 50 s, 500 scans require 451 fits and the analogous projections are '
        f'{projection["fifty_second_alternative"]["reference_rate_total_seconds"]/60:.2f} / '
        f'{projection["fifty_second_alternative"]["reference_p95_rate_total_seconds"]/60:.2f} min. '
        'No fit for either duration was launched. This scenario has fewer observation slots and selected observations, '
        'different noise/units, abrupt commands and different conditioning; these are planning extrapolations, not measured rectangular runtimes. '
        'Checkpointing each fit and terminal replay with input hashes and resumable projected coefficients is proposed '
        'for Stage 2. No windows or solver checks would be skipped.', '',
        'Compatibility work required before Stage 2:', '',
        '1. **Piecewise command stages.** A single right-continuous command callback gives the next phase’s command to '
        'the preceding RK4 step’s final stage. The existing `rk4_slam_step` and prepared objective support explicit '
        '`command_stages`, but `ForwardArrivals`/`MovingHorizonSLAM` do not currently expose the needed interval-local wiring. '
        'A separate adapter using existing primitives must preserve stage limits and slice the saved stage array for each window; '
        'no estimator equation or objective needs to change.',
        '2. **Process-noise units and slicing.** Preserve the validated RTR mapping: '
        '`m1=alpha0*a²+alpha1*d²`, `mT=alpha2*d²+alpha3*(a²+b²)`, '
        '`m2=alpha0*b²+alpha1*d²`; use `Qc1=diag(0,m1/dt1)`, '
        '`QcT=diag(mT/dtT,0)`, `Qc2=diag(0,m2/dt2)`. '
        'Per-interval intensities are saved in the dataset and must be sliced with each arrival/window. '
        'Passing the entire run’s Qc array unchanged into every look-back window is incompatible with current wrappers. '
        'Do not substitute the old constant Qc or equate increments with intensities.',
        '3. **Information and measurement semantics.** Retain independent zero-disturbance forward arrivals, '
        'full cross-covariances, boundary posterior accounting, measured inverse-model births, known fixed IDs, '
        'and exactly-once birth observations. No map truth may enter these interfaces. '
        'Use the original pose prior and measurement covariance, explicitly acknowledging the noisy-pair convention above.',
        '4. **Duration and units.** The frozen proposal is 20 s in native length units. '
        'A 50 s run or physical unit conversion requires an explicit decision before Stage 2; '
        'neither is silently inferred from the PNG.', '',
        '## Validation, artifacts and reproduction', '',
        f'Source revision: `{frozen["source_revision"]}`; float64. '
        f'All {len(before)} captured pre-task tracked/untracked files are unchanged, including the previous '
        'continuous-visibility experiment. The original baseline and spline dependency are not edited. '
        f'Executed test summary: `{tests}`. The known legacy smooth-data bitwise regression is not modified. '
        'Only no-optimization tests appropriate to Stage 1 are selected.', '',
        '[Frozen configuration](configuration.json), [dataset](dataset.npz), '
        '[reconstruction metrics](reconstruction.json), [runtime projection](runtime_projection.json), '
        '[source/input hashes](frozen_inputs.json), [validation](validation.json). '
        'All three figure sets also have vector PDF versions with the same basenames.', '',
        '```sh', 'export PYTHONPATH=build/bsplines_library', 'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m benchmarks.rectangular_baseline',
        'python3 -B -m pytest -q tests/test_rectangular_baseline.py tests/test_robot_propagation.py tests/test_estimator_b.py tests/test_estimator_a.py --junitxml=artifacts/rectangular_baseline/pytest.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.rectangular_baseline --report-only', '```', '',
        '**Stopped after Stage 1. Explicit user approval is required before implementing the Stage 2 adapters '
        'or running any MHE coefficient optimizations.**', '']
    (output/'report.md').write_text('\n'.join(text))
    print(json.dumps(dict(report=str(output/'report.md'), stage=1, fits_executed=0,
                          projected_fits=audit['full_window_fits'], tests=tests)), flush=True)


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
