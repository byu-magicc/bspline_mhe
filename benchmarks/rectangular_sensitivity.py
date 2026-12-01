"""Limited Stage 1 diagnostics of two constant inputs, without any optimizer."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.estimator_a import legacy_modules
from estimation.propagation import rk4_step
from models.range_bearing import range_bearing
from simulation.rectangular_baseline import analytical_truth
from simulation.slam_window import visibility_geometry


SOURCE = Path('artifacts/rectangular_baseline')
ROOT = SOURCE/'sensitivity'
SCALE = np.array([.25, .002])  # Positive reference scales, kept for all SVDs.
CASES = dict(zero=[0., 0.], linear_only=[.25, 0.], angular_only=[0., -.002],
             proposed=[.25, -.002], illustration_a=[.45, -.005], illustration_b=[.45, -.01])
FD_STEPS = (1e-3, 1e-4)  # Dimensionless parameter steps, multiplied by SCALE.
FD_RTOL, FD_ATOL = 2e-5, 2e-7


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def load_npz(path):
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wrap(value):
    return (value+np.pi) % (2*np.pi)-np.pi


def pose_function():
    """Reuse validated RK4; runtime parameters are simulator constant biases.

    Initial pose, time grid and interval-held commands are explicit inputs so
    the same function also supplies reset-at-scan and reset-at-window controls.
    There is no EKF update, innovation objective or coefficient optimization.
    """
    def poses(parameters, initial, times, controls):
        initial_state = (jnp.asarray(initial, dtype=jnp.float64), jnp.zeros((3, 3), dtype=jnp.float64))

        def advance(state, row):
            t, dt, control = row
            next_state = rk4_step(state, t, dt, lambda stage_time: control+parameters,
                                  jnp.zeros((4, 7)), jnp.zeros(14), jnp.zeros((2, 2)))
            return next_state, next_state[0]

        _, history = jax.lax.scan(advance, initial_state, (times[:-1], jnp.diff(times), controls))
        return jnp.concatenate((initial_state[0][None], history))
    return poses


def predict_measurements(poses, landmarks):
    """Predictions/H on explicitly fixed landmark arrays, no sensor selection."""
    return jax.vmap(jax.vmap(range_bearing, in_axes=(None, 0)))(poses, landmarks)


def measurement_difference(left, right):
    difference = np.asarray(left)-np.asarray(right)
    difference[..., 1] = wrap(difference[..., 1])
    return difference


def normalized_metrics(difference, noise_std):
    z = np.asarray(difference)/noise_std
    return dict(rms_sigma=np.sqrt(np.mean(z*z, axis=(0, 1))).tolist(),
                max_abs_sigma=np.max(abs(z), axis=(0, 1)).tolist(),
                mean_sigma=np.mean(z, axis=(0, 1)).tolist(),
                fraction_abs_above_one=np.mean(abs(z) > 1., axis=(0, 1)).tolist(),
                idealized_pooled_mean_separation=float(np.linalg.norm(z)))


def diagnostic(matrix):
    """Dimensionless columns represent fractions of [.25,.002] input units."""
    m = np.asarray(matrix).reshape(-1, 2)
    values = np.linalg.svd(m, compute_uv=False)
    tolerance = max(m.shape)*np.finfo(float).eps*values[0]
    rank = int(np.sum(values > tolerance))
    norms = np.linalg.norm(m, axis=0)
    cosine = float(np.dot(m[:, 0], m[:, 1])/np.prod(norms)) if np.all(norms > 0.) else None
    return dict(singular_values=values.tolist(), rank=rank,
                condition=float(values[0]/values[-1]) if rank == 2 else None,
                column_norms=norms.tolist(), column_cosine=cosine,
                weak_conditioning=bool(rank < 2 or values[0]/values[-1] > 30. or
                                       (cosine is not None and abs(cosine) > .95)),
                weak_linear_amplitude=bool(norms[0] < 1.))


def straight_turn_segments(data):
    turning = np.any(data['original_commands'][:, [0, 2]] != 0., axis=1)
    edges = np.r_[0, np.flatnonzero(turning[1:] != turning[:-1])+1, len(turning)]
    return [dict(kind='turn' if turning[start] else 'straight',
                 start_node=int(start*4), end_node=int(end*4),
                 start=float(data['times'][start*4]), end=float(data['times'][end*4]))
            for start, end in zip(edges[:-1], edges[1:])]


def consecutive_intervals(times, mask):
    intervals, start = [], None
    for i, selected in enumerate(mask):
        if selected and start is None:
            start = i
        if start is not None and (not selected or i == len(mask)-1):
            end = i if selected else i-1
            intervals.append([float(times[start]), float(times[end])])
            start = None
    return intervals


def compute(source=SOURCE):
    cfg = json.loads((source/'configuration.json').read_text())
    frozen = json.loads((source/'frozen_inputs.json').read_text())
    for name, value in frozen['hashes'].items():
        assert digest(source/name) == value, name
    data = load_npz(source/'dataset.npz')
    times, controls = data['times'], data['controls']
    nodes = data['scan_nodes']
    assert np.all(data['mask'][nodes].sum(axis=1) == 2)
    ids = np.stack([data['ids'][node, data['mask'][node]] for node in nodes])
    landmarks = data['landmark_map'][ids]
    noise_std = np.sqrt(np.diag(data['measurement_covariance']))
    np.testing.assert_array_equal(noise_std, [10., np.deg2rad(10.)])
    pose = pose_function()
    compiled_pose = jax.jit(pose)
    compiled_jac = jax.jit(jax.jacfwd(pose, argnums=0))
    measurement = jax.jit(predict_measurements)
    initial = data['nominal'][0]
    arrays = dict(times=times, scan_times=times[nodes], scan_nodes=nodes, fixed_ids=ids,
                  fixed_landmarks=landmarks, noise_std=noise_std, landmark_map=data['landmark_map'],
                  parameter_scales=SCALE)
    results, segments = {}, straight_turn_segments(data)

    # All four primary trajectories and two explicitly unselected illustrations.
    for name, parameters in CASES.items():
        trajectory = np.asarray(compiled_pose(jnp.asarray(parameters), initial, times, controls))
        prediction, _, valid = measurement(trajectory[nodes], landmarks)
        assert np.asarray(valid).all()
        arrays[name+'_poses'] = trajectory
        arrays[name+'_predictions'] = np.asarray(prediction)
    np.testing.assert_allclose(arrays['zero_poses'], data['nominal'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(arrays['proposed_poses'], data['truth'], rtol=0, atol=1e-10)
    exact = analytical_truth(initial, times, controls, np.asarray(CASES['proposed']))
    assert np.max(abs(arrays['proposed_poses']-exact)) < 1e-4

    # Same-start one-scan effects: reset both hypotheses to frozen truth at
    # the previous scan, using exactly the same four held-command intervals.
    block_times = np.stack([times[node-4:node+1] for node in nodes])
    block_controls = np.stack([controls[node-4:node] for node in nodes])
    reset_initial = data['truth'][nodes-4]
    reset_fn = jax.jit(jax.vmap(lambda p, x, t, u: pose(p, x, t, u)[-1], in_axes=(None, 0, 0, 0)))
    reset_predictions = {}
    for name, parameters in CASES.items():
        reset_pose = reset_fn(jnp.asarray(parameters), reset_initial, block_times, block_controls)
        predicted, _, valid = measurement(reset_pose, landmarks)
        assert np.asarray(valid).all()
        reset_predictions[name] = np.asarray(predicted)

    segment_rows = []
    for name, parameters in CASES.items():
        x = arrays[name+'_poses']
        error = x-arrays['zero_poses']
        error[:, 2] = wrap(error[:, 2])
        delta = measurement_difference(arrays[name+'_predictions'], arrays['zero_predictions'])
        reset_delta = measurement_difference(reset_predictions[name], reset_predictions['zero'])
        arrays[name+'_position_deviation'] = np.linalg.norm(error[:, :2], axis=1)
        arrays[name+'_heading_deviation'] = error[:, 2]
        arrays[name+'_normalized_measurement_difference'] = delta/noise_std
        arrays[name+'_normalized_one_scan_difference'] = reset_delta/noise_std
        outside, changed_selection = 0, 0
        for node, selected in zip(nodes, ids):
            _, visible = visibility_geometry(x[node], data['landmark_map'], cfg['sensor'])
            outside += int(np.sum(~visible[selected]))
            actual = legacy_modules().generator.markersInFov(x[node], 2, cfg['fov'])
            changed_selection += int(set(actual) != set(selected))
        results[name] = dict(parameters=parameters, alternative_not_selected=name.startswith('illustration'),
            maximum_position_difference=float(arrays[name+'_position_deviation'].max()),
            final_position_difference=float(arrays[name+'_position_deviation'][-1]),
            maximum_heading_difference_deg=float(np.rad2deg(abs(error[:, 2]).max())),
            final_heading_difference_deg=float(np.rad2deg(error[-1, 2])),
            accumulated_measurements=normalized_metrics(delta, noise_std),
            one_scan_reset_measurements=normalized_metrics(reset_delta, noise_std),
            frozen_id_predictions_outside_fov=outside,
            scans_with_changed_top_two_selection=changed_selection)
        for segment in segments:
            left, right = segment['start_node'], segment['end_node']
            samples = slice(left, right+1)
            selected = (nodes > left) & (nodes <= right)
            segment_rows.append(dict(case=name, **segment,
                entry_position_error=float(arrays[name+'_position_deviation'][left]),
                maximum_position_error=float(arrays[name+'_position_deviation'][samples].max()),
                exit_position_error=float(arrays[name+'_position_deviation'][right]),
                error_vector_change=float(np.linalg.norm(error[right, :2]-error[left, :2])),
                maximum_heading_error_deg=float(np.rad2deg(abs(error[samples, 2]).max())),
                range_rms_sigma=float(np.sqrt(np.mean((delta[selected, :, 0]/noise_std[0])**2))),
                bearing_rms_sigma=float(np.sqrt(np.mean((delta[selected, :, 1]/noise_std[1])**2)))))

    sensitivity, fd_checks = {}, []
    for base_name in ('zero', 'proposed'):
        parameters = np.asarray(CASES[base_name])
        x = arrays[base_name+'_poses']
        B = np.asarray(compiled_jac(parameters, initial, times, controls))
        _, H, valid = measurement(x[nodes], landmarks)
        assert np.asarray(valid).all()
        physical = np.einsum('nsij,njk->nsik', np.asarray(H), B[nodes])
        scaled = physical/noise_std[None, None, :, None]*SCALE
        arrays[base_name+'_pose_parameter_jacobian'] = B
        arrays[base_name+'_measurement_parameter_jacobian_physical'] = physical
        arrays[base_name+'_measurement_parameter_jacobian_scaled'] = scaled
        for step in FD_STEPS:
            finite = []
            for channel in range(2):
                displacement = np.eye(2)[channel]*SCALE[channel]*step
                predictions = []
                for point in (parameters+displacement, parameters-displacement):
                    xp = compiled_pose(point, initial, times, controls)
                    yp, _, valid = measurement(xp[nodes], landmarks)
                    assert np.asarray(valid).all()
                    predictions.append(np.asarray(yp))
                finite.append(measurement_difference(*predictions)/(2*step)/noise_std)
            finite = np.stack(finite, axis=-1)
            np.testing.assert_allclose(scaled, finite, rtol=FD_RTOL, atol=FD_ATOL)
            fd_checks.append(dict(base=base_name, dimensionless_step=step,
                physical_steps=(SCALE*step).tolist(), max_scaled_absolute_error=float(np.max(abs(scaled-finite)))))
        instant = [diagnostic(value) for value in scaled]
        windows = []
        for last in range(49, len(nodes)):
            end = nodes[last]
            start = end-200  # Frozen 5 s / .025 s grid; no boundary observations.
            assert abs(times[end]-times[start]-5.) < 1e-13
            index = np.arange(last-49, last+1)
            # Exact unicycle state transition: derivative w.r.t. arrival heading.
            transition = np.broadcast_to(np.eye(3), (50, 3, 3)).copy()
            difference = x[nodes[index], :2]-x[start, :2]
            transition[:, 0, 2] = -difference[:, 1]
            transition[:, 1, 2] = difference[:, 0]
            reset_B = B[nodes[index]]-np.einsum('nij,jk->nik', transition, B[start])
            local = np.einsum('nsij,njk->nsik', np.asarray(H)[index], reset_B)
            local = local/noise_std[None, None, :, None]*SCALE
            windows.append(dict(start=float(times[start]), end=float(times[end]), **diagnostic(local)))
        sensitivity[base_name] = dict(full_history=diagnostic(scaled), per_scan=instant,
            five_second_reset_windows=windows,
            weak_instant_intervals=consecutive_intervals(times[nodes], [r['weak_conditioning'] for r in instant]),
            weak_window_intervals=consecutive_intervals(times[nodes[49:]], [r['weak_conditioning'] for r in windows]))

    # Independent check of the window-reset tangent subtraction, differentiating
    # the window directly from a fixed frozen arrival at three physical times.
    reset_checks = []
    for end in (200, 400, 800):
        start = end-200
        parameters = np.asarray(CASES['proposed'])
        x = arrays['proposed_poses']
        direct = np.asarray(compiled_jac(parameters, x[start], times[start:end+1], controls[start:end]))
        transition = np.broadcast_to(np.eye(3), direct.shape[:1]+(3, 3)).copy()
        displacement = x[start:end+1, :2]-x[start, :2]
        transition[:, 0, 2] = -displacement[:, 1]
        transition[:, 1, 2] = displacement[:, 0]
        B = arrays['proposed_pose_parameter_jacobian']
        expected = B[start:end+1]-np.einsum('nij,jk->nik', transition, B[start])
        np.testing.assert_allclose(direct, expected, rtol=2e-11, atol=2e-9)
        reset_checks.append(dict(end_time=float(times[end]), max_physical_absolute_error=float(np.max(abs(direct-expected)))))
    return arrays, dict(cases=results, segments=segment_rows, sensitivity=sensitivity,
                        validation=dict(fd_checks=fd_checks, fd_rtol=FD_RTOL, fd_atol=FD_ATOL,
                            reset_tangent_checks=reset_checks, proposed_matches_frozen_truth=True,
                            observation_count=int(ids.size), coefficient_optimizations_executed=0),
                        methodology=dict(parameter_order=['w_v', 'w_omega'], parameter_scales=SCALE.tolist(),
                            scaling='sensor standard deviations by row; proposed positive magnitudes by parameter column',
                            weak_conditioning='rank<2, scaled condition>30, or absolute column cosine>0.95',
                            weak_amplitude='scaled linear-column Euclidean norm<1',
                            observation_set='all 400 recorded IDs in frozen scan/slot order; never reselected during differences or derivatives',
                            known_nuisances='exact initial/arrival pose and landmark coordinates fixed; Qc/state/map uncertainty omitted'))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    if not (output/'before_sha256.json').exists():
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], text=True).split('\0')
        write_json(output/'before_sha256.json', {name: digest(Path(name)) for name in sorted(set(names))
            if name and Path(name).is_file() and not Path(name).is_relative_to(output)})
    arrays, result = compute()
    np.savez_compressed(output/'analysis.npz', **arrays)
    write_json(output/'results.json', result)
    rows = result['segments']
    with (output/'segments.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/'execution.json', dict(source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        environment=dict(python=platform.python_version(), numpy=np.__version__, jax=jax.__version__,
                         precision='float64', platform=platform.platform()),
        source_hashes={name: digest(Path(name)) for name in (
            'benchmarks/rectangular_sensitivity.py', 'benchmarks/rectangular_sensitivity_report.py')
            if Path(name).exists()},
        illustrative_alternatives_only=True, alternatives_selected_or_frozen=False,
        stage2_executed=False, coefficient_optimizations_executed=0))
    print(json.dumps(dict(cases=result['cases'], validation=result['validation'],
                          local_full_history={k: v['full_history'] for k, v in result['sensitivity'].items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    if not args.report_only:
        run(args.output)
    from benchmarks.rectangular_sensitivity_report import report
    report(args.output)


if __name__ == '__main__':
    main()
