"""Read saved Stage 2 outputs only; never simulate, filter, or optimize."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from splines import UniformBasis
from splines.warm_start import make_warm_start_projection


STAGE2 = Path('artifacts/rectangular_baseline/alternative_a/stage2')
INPUTS = STAGE2.parent
ROOT = STAGE2/'initialization_diagnostic'
SELECTED = (0, 1, 2, 10)
STATE_KEYS = ('x', 'covariance', 'active', 'truth_ids')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def load_npz(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def wrapped_difference(left, right):
    delta = np.asarray(left)-np.asarray(right)
    delta = delta.copy()
    delta[..., 2] = (delta[..., 2]+np.pi) % (2*np.pi)-np.pi
    return delta


def pose_record(pose, truth):
    delta = wrapped_difference(pose, truth)
    return dict(pose=np.asarray(pose).tolist(), signed_error=delta.tolist(),
        position_error=float(np.hypot(delta[0], delta[1])),
        heading_error_rad=float(delta[2]), heading_error_deg=float(np.rad2deg(delta[2])))


def map_record(x, active, ids, truth):
    slots = np.flatnonzero(active)
    identities = ids[slots]
    estimates = x[3+2*slots[:, None]+np.arange(2)]
    error = estimates-truth[identities]
    return dict(ids=identities.tolist(), estimates=estimates.tolist(), errors=error.tolist(),
        count=len(slots), coverage=float(len(slots)/len(truth)),
        rmse=float(np.sqrt(np.mean(np.sum(error**2, axis=1)))))


def verify_saved_provenance():
    identity = read_json(STAGE2/'execution_identity.json')
    for group in ('input_sha256', 'source_sha256'):
        for name, digest in identity[group].items():
            assert sha256(name) == digest, name
    execution = read_json(STAGE2/'execution.json')
    for name, digest in execution['deterministic_final_reporting_sha256'].items():
        assert sha256(STAGE2/name) == digest, name
    assert sha256('benchmarks/rectangular_stage2_report.py') == execution['reporter_sha256']
    gate = read_json(STAGE2/'preoptimization_validation.json')
    assert gate['passed'] and gate['forward_sha256'] == sha256(STAGE2/'forward.npz')
    assert gate['input_hashes'] == identity['input_sha256']
    return identity, gate


def birth_diagnostics(replay, covariance):
    """Check saved inverse-model identities; do not perform an EKF update.

    A birth with no following correction at its timestamp leaves the robot
    and existing covariance blocks unchanged. Its mean, marginal and cross
    blocks can therefore be checked algebraically from that saved posterior.
    """
    seen = set(replay['arrival_truth_ids'][replay['arrival_active']].tolist())
    births, checks = [], []
    for node in range(len(replay['times'])):
        requested = np.flatnonzero(replay['mask'][node])
        for observation in requested:
            identity = int(replay['ids'][node, observation])
            first = identity not in seen
            assert replay['initialization_mask'][node, observation] == first
            assert replay['correction_mask'][node, observation] == (not first)
            assert replay['statuses'][node, observation] == (1 if first else 2)
            seen.add(identity)
            if not first:
                continue
            births.append(dict(time=float(replay['times'][node]), identity=identity,
                               observation_slot=int(observation)))
            later = requested[requested > observation]
            if np.any(replay['correction_mask'][node, later]):
                continue  # The necessary within-scan intermediate state was not saved.
            x, P = replay['x'][node], replay['covariance'][node]
            slot = int(np.flatnonzero(replay['active'][node] & (replay['truth_ids'][node] == identity))[0])
            indices = 3+2*slot+np.arange(2)
            distance, bearing = replay['measurements'][node, observation]
            phi = x[2]+bearing
            cosine, sine = np.cos(phi), np.sin(phi)
            mean = x[:2]+distance*np.array([cosine, sine])
            Jr = np.array([[1., 0., -distance*sine], [0., 1., distance*cosine]])
            Jy = np.array([[cosine, -distance*sine], [sine, distance*cosine]])
            marginal = Jr@P[:3, :3]@Jr.T+Jy@covariance@Jy.T
            existing = np.setdiff1d(np.arange(len(x)), indices)
            cross = P[existing, :3]@Jr.T
            errors = dict(mean_max_absolute=float(np.max(abs(mean-x[indices]))),
                marginal_max_absolute=float(np.max(abs(marginal-P[np.ix_(indices, indices)]))),
                cross_max_absolute=float(np.max(abs(cross-P[np.ix_(existing, indices)]))))
            assert max(errors.values()) < 1e-10, (node, identity, errors)
            checks.append(dict(time=float(replay['times'][node]), identity=identity, **errors))
    assert not np.any(replay['initialization_mask'] & replay['correction_mask'])
    np.testing.assert_array_equal(replay['initialization_mask'] | replay['correction_mask'], replay['mask'])
    return dict(births=births, correction_count=int(replay['correction_mask'].sum()),
                initialization_count=len(births), algebraic_augmentation_checks=checks,
                algebraic_check_tolerance=1e-10,
                limitation='No missing within-scan intermediate posterior is reconstructed.')


def source_references():
    functions = {
        'benchmarks/rectangular_stage2.py': ('run',),
        'benchmarks/rectangular_stage2_validation.py': ('load_inputs', 'build_forward', 'verify_all_windows'),
        'benchmarks/rectangular_stage2_report.py': ('collect', 'figures'),
        'estimation/moving_horizon.py': ('at', 'window', 'initial_guess'),
        'estimation/slam.py': ('create_state', 'initialize_landmark'),
        'estimation/slam_window_objective.py': ('fixed_observation_plan', 'evaluate_slam_window'),
        'estimation/prepared_slam.py': ('prepare_slam_window',),
        'splines/uniform_basis.py': ('evaluate',),
        'splines/warm_start.py': ('apply', 'make_warm_start_projection')}
    result = []
    for name, selected in functions.items():
        tree = ast.parse(Path(name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in selected:
                result.append(dict(path=name, function=node.name, line=node.lineno, sha256=sha256(name)))
    return result


def extract():
    """Derive diagnostics from saved arrays and coefficient-only algebra."""
    identity, gate = verify_saved_provenance()
    data = load_npz(INPUTS/'dataset.npz')
    estimator_inputs = load_npz(INPUTS/'estimator_inputs.npz')
    forward = load_npz(STAGE2/'forward.npz')
    plotted = load_npz(STAGE2/'plot_data.npz')
    basis = UniformBasis(3, 4).evaluate(5., 5.)
    np.testing.assert_allclose(basis, [0., 0., 0., 0., 1/6, 2/3, 1/6], rtol=0, atol=1e-15)
    rows, saved_replays, fits = [], [], []
    histories = {}
    for index in range(11):
        directory = STAGE2/'checkpoints'/f'{index:03d}'
        checkpoint = read_json(directory/'checkpoint.json')
        assert checkpoint['identity'] == identity
        for name, digest in checkpoint['hashes'].items():
            assert sha256(directory/name) == digest
        fit = read_json(directory/'fit.json')
        replay = load_npz(directory/'replay.npz')
        fits.append(fit)
        saved_replays.append(replay)
        node = int(np.flatnonzero(data['times'] == checkpoint['time'])[0])
        start = int(np.flatnonzero(data['times'] == checkpoint['start'])[0])
        assert replay['times'][-1] == checkpoint['time'] == plotted['times'][index]
        assert replay['times'][0] == checkpoint['start']
        np.testing.assert_array_equal(replay['source_indices'], np.arange(start+1, node+1))
        np.testing.assert_array_equal(replay['times'], data['times'][start:node+1])
        for key in STATE_KEYS:
            np.testing.assert_array_equal(replay[key][-1], plotted['mhe_'+key][index])
            np.testing.assert_array_equal(forward[key][node], plotted['baseline_'+key][index])
            np.testing.assert_array_equal(replay['arrival_'+key], forward[key][start])
            np.testing.assert_array_equal(replay[key][0], replay['arrival_'+key])
        for key in ('measurements', 'ids', 'mask'):
            np.testing.assert_array_equal(replay[key][1:], estimator_inputs[key][replay['source_indices']])
        assert not replay['mask'][0].any()
        initial = np.asarray(fit['initial_parameters'])
        coefficients = np.asarray(fit['coefficients'])
        raw = np.asarray(checkpoint['clipping']['raw_projection'])
        np.testing.assert_array_equal(initial, checkpoint['clipping']['feasible_initial'])
        np.testing.assert_array_equal(initial, np.clip(raw, -.5, .5))
        if index == 0:
            np.testing.assert_array_equal(initial, np.zeros(14))
            np.testing.assert_array_equal(raw, np.zeros(14))
        else:
            delta = float(checkpoint['time']-rows[-1]['time'])
            projected = make_warm_start_projection(3, 4, 5., delta).apply(np.asarray(fits[index-1]['coefficients']))
            np.testing.assert_array_equal(projected, raw)
        np.testing.assert_array_equal(coefficients, replay['coefficients'])
        current = coefficients.reshape(2, 7)@basis
        stencil = coefficients.reshape(2, 7)[:, -3:]@np.array([1/6, 2/3, 1/6])
        np.testing.assert_allclose(current, stencil, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(current, checkpoint['current_disturbance'])
        np.testing.assert_array_equal(current, plotted['current_disturbance'][index])
        residual = replay['innovations'][replay['correction_mask']]
        S = replay['innovation_covariances'][replay['correction_mask']]
        objective = float(np.sum(residual*np.linalg.solve(S, residual[..., None])[..., 0]))
        np.testing.assert_allclose(objective, fit['objective_final'], rtol=1e-12, atol=1e-12)
        assert fit['history'][0]['objective'] == fit['objective_initial']
        initial_evaluations = [row for row in fit['evaluation_history'] if row['phase'] == 'initial']
        assert initial_evaluations and initial_evaluations[0]['objective'] == fit['objective_initial']
        np.testing.assert_array_equal(initial_evaluations[0]['parameters'], initial)
        assert fit['history'][-1]['objective'] == fit['objective_final']
        assert fit['history'][-1]['projected_gradient_inf'] == fit['projected_gradient_inf']
        np.testing.assert_array_equal(fit['history'][0]['coefficients'], initial)
        np.testing.assert_array_equal(fit['history'][-1]['coefficients'], coefficients)
        active = np.isclose(abs(coefficients), .5, rtol=0, atol=1e-10)
        row = dict(index=index, time=checkpoint['time'], start=checkpoint['start'],
            truth_pose=data['truth'][node].tolist(),
            baseline=pose_record(forward['x'][node, :3], data['truth'][node]),
            mhe=pose_record(replay['x'][-1, :3], data['truth'][node]),
            mhe_minus_baseline=wrapped_difference(replay['x'][-1, :3], forward['x'][node, :3]).tolist(),
            baseline_map=map_record(*(forward[k][node] for k in ('x', 'active', 'truth_ids')), data['landmark_map']),
            mhe_map=map_record(*(replay[k][-1] for k in ('x', 'active', 'truth_ids')), data['landmark_map']),
            initial_coefficients=initial.tolist(), optimized_coefficients=coefficients.tolist(),
            raw_projection=raw.tolist(), clipped_count=checkpoint['clipping']['clipped_count'],
            clipping_max_absolute=checkpoint['clipping']['clipping_max_absolute'],
            active_bound_indices_one_based=(np.flatnonzero(active)+1).tolist(), active_bound_count=int(active.sum()),
            initial_objective=fit['objective_initial'], final_objective=fit['objective_final'],
            objective_from_saved_innovations=objective,
            iterations=fit['iterations'], function_evaluations=fit['function_evaluations'],
            scipy_success=fit['success'], scipy_termination=fit['message'],
            projected_gradient_inf=fit['projected_gradient_inf'],
            projected_gradient_threshold=fit['options']['gtol'],
            projected_gradient_met=fit['projected_gradient_inf'] <= fit['options']['gtol'],
            current_disturbance=current.tolist(),
            current_disturbance_error=(current-data['disturbance_truth'][node]).tolist(),
            arrival_from_independent_forward_verified=True,
            coefficient_predecessor_index=None if index == 0 else index-1)
        np.testing.assert_allclose(row['baseline']['position_error'], plotted['baseline_position_error'][index], rtol=0, atol=1e-13)
        np.testing.assert_allclose(row['mhe']['position_error'], plotted['mhe_position_error'][index], rtol=0, atol=1e-13)
        assert row['clipped_count'] == int(np.count_nonzero(initial != raw))
        rows.append(row)
        if index in SELECTED:
            histories[f'iteration_{index}'] = np.array([h['iteration'] for h in fit['history']])
            histories[f'objective_{index}'] = np.array([h['objective'] for h in fit['history']])
            histories[f'projected_gradient_{index}'] = np.array([h['projected_gradient_inf'] for h in fit['history']])
    first = saved_replays[0]
    np.testing.assert_array_equal(first['arrival_x'][:3], estimator_inputs['initial_pose'])
    np.testing.assert_array_equal(first['arrival_x'][:3], data['truth'][0])
    expected = np.zeros((35, 35))
    expected[:3, :3] = estimator_inputs['initial_covariance']
    np.testing.assert_array_equal(first['arrival_covariance'], expected)
    assert not first['arrival_active'].any() and not first['arrival_x'][3:].any()
    assert data['times'][0] == 0 and not data['scheduled'][0] and not data['mask'][0].any()
    birth = birth_diagnostics(first, estimator_inputs['measurement_covariance'])
    assert birth['initialization_count'] == 6 and birth['correction_count'] == 94
    assert len(birth['algebraic_augmentation_checks']) == 6
    gate_first = gate['windows'][0]
    assert gate_first['end'] == 5. and gate_first['checked_replay'] and gate_first['arrival_node'] == 0
    probe = min(fits[0]['feasibility_probes'], key=lambda item: item['objective'])
    results = dict(first=rows[0], selected_windows=[rows[i] for i in SELECTED], early_windows=rows,
        endpoint=dict(degree=3, M=4, L=5., alpha=.8, normalized_terminal_time=4.,
                      basis=basis.tolist(), order='c=[c_v(1:7); c_omega(1:7)]',
                      supported_coefficient_indices_one_based=[5, 6, 7, 12, 13, 14]),
        arrival=dict(time=0., mean=first['arrival_x'].tolist(), covariance=expected.tolist(),
            active=first['arrival_active'].tolist(), association_ids=first['arrival_truth_ids'].tolist(),
            measurements_in_arrival=0, window_scan_times=first['times'][first['mask'].any(axis=1)].tolist(),
            window_observations=int(first['mask'].sum()), original_robot_prior_exactly_matched=True,
            true_initial_pose_matches_prior_mean=True, birth_diagnostics=birth),
        zero_replay_evidence=dict(status='confirmed by saved Stage 2 gate, not rerun',
            gate_path=str(STAGE2/'preoptimization_validation.json'), gate_passed=True,
            gate_window=gate_first, saved_forward_sha256=gate['forward_sha256'],
            historical_full_state_covariance_absolute_tolerance=2e-12,
            standalone_zero_replay_history_saved=False, new_zero_replay_performed=False),
        first_saved_probes=dict(count=len(fits[0]['feasibility_probes']), best=probe,
                               best_objective_below_optimized=probe['objective'] < rows[0]['final_objective']),
        first_point_plot_index=0, first_point_replay_index=len(first['times'])-1,
        first_point_frozen_grid_index=int(first['source_indices'][-1]),
        first_point_plot_array_and_terminal_posterior_equal=True,
        source_references=source_references(), source_revision=identity['source_revision'],
        no_new_estimator_replays=True, coefficient_optimizations_executed=0,
        missing_diagnostics=['standalone zero-coefficient innovations/covariances and history',
            'terminal pose/map errors for each accepted optimizer iterate',
            'controlled alternative-initialization solutions on an identical window',
            'evidence of local/global uniqueness or a causal warm-start effect on accuracy'])
    arrays = dict(first_window_times=first['times'], first_window_truth=data['truth'][:201],
        first_window_baseline=forward['x'][:201, :3],
        first_window_mhe_retrospective=first['x'][:, :3],
        first_arrival_x=first['arrival_x'], first_arrival_covariance=first['arrival_covariance'],
        times=np.array([r['time'] for r in rows]),
        baseline_position_error=np.array([r['baseline']['position_error'] for r in rows]),
        mhe_position_error=np.array([r['mhe']['position_error'] for r in rows]),
        baseline_heading_error=np.array([r['baseline']['heading_error_rad'] for r in rows]),
        mhe_heading_error=np.array([r['mhe']['heading_error_rad'] for r in rows]),
        current_disturbance=np.array([r['current_disturbance'] for r in rows]),
        selected_initial_coefficients=np.array([rows[i]['initial_coefficients'] for i in SELECTED]),
        selected_optimized_coefficients=np.array([rows[i]['optimized_coefficients'] for i in SELECTED]),
        selected_raw_projection=np.array([rows[i]['raw_projection'] for i in SELECTED]), **histories)
    return results, arrays


def figures(output, results, a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    with plt.rc_context({'font.size': 10, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}):
        def save(fig, name):
            for extension in ('png', 'pdf'):
                metadata = dict(CreationDate=None, ModDate=None) if extension == 'pdf' else None
                fig.savefig(output/f'{name}.{extension}', dpi=240, bbox_inches='tight', metadata=metadata)
                paths.append(f'{name}.{extension}')
            plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), layout='constrained', gridspec_kw={'width_ratios':[1.5, 1.]})
        ax = axes[0]
        ax.plot(*a['first_window_truth'][:, :2].T, c='black', label='Saved disturbed truth, 0–5 s')
        ax.plot(*a['first_window_baseline'][:, :2].T, c='#0072B2', label='Saved forward EKF, 0–5 s')
        ax.plot(*a['first_window_mhe_retrospective'][:, :2].T, c='#D55E00', ls='--', alpha=.7,
                label='MHE window interior: retrospective at 5 s')
        ax.scatter(180, 50, c='#009E73', marker='s', s=35, label='Common arrival prior at t=0')
        ax.scatter(*a['first_window_mhe_retrospective'][-1, :2], c='#D55E00', marker='^', s=80,
                   label='First causal MHE report, t=5 s', zorder=5)
        ax.set(title='Saved first-window histories · 0–5 s')
        ax = axes[1]
        for key, color, marker, label in (('first_window_truth', 'black', 'x', 'Truth'),
            ('first_window_baseline', '#0072B2', 'o', 'EKF'),
            ('first_window_mhe_retrospective', '#D55E00', '^', 'MHE')):
            xy = a[key][-1, :2]
            ax.scatter(*xy, c=color, marker=marker, s=80, zorder=5)
            ax.annotate(f'{label}\n({xy[0]:.3f}, {xy[1]:.3f})', xy, xytext=(6, 7), textcoords='offset points', fontsize=9)
        ax.set(xlim=(270, 317), ylim=(242, 282), title='Exact endpoint comparison · t=5.0 s')
        for ax in axes:
            ax.set(xlabel='x (native units)', ylabel='y (native units)', aspect='equal')
            ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncol=2, fontsize=9)
        save(fig, 'first_window_trajectory')

        fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.), sharex=True, layout='constrained')
        for method, color, label in (('baseline', '#0072B2', 'Forward EKF'), ('mhe', '#D55E00', 'Causal MHE terminal')):
            axes[0].plot(a['times'], a[method+'_position_error'], 'o-', color=color, ms=4, label=label)
            axes[1].plot(a['times'], np.rad2deg(a[method+'_heading_error']), 'o-', color=color, ms=4, label=label)
        axes[0].set(ylabel='Position error (native units)', title='Early causal reports · identical 0.1 s scan timestamps')
        axes[1].set(ylabel='Wrapped heading error (deg)', xlabel='Measurement timestamp (s)')
        for ax in axes:
            ax.grid(alpha=.2)
            ax.legend(fontsize=9)
        save(fig, 'early_causal_errors')

        fig, axes = plt.subplots(4, 2, figsize=(11., 10.), sharex=True, sharey=True, layout='constrained')
        for row, record in enumerate(results['selected_windows']):
            for channel in range(2):
                ax = axes[row, channel]
                c = np.asarray(record['optimized_coefficients']).reshape(2, 7)[channel]
                initial = np.asarray(record['initial_coefficients']).reshape(2, 7)[channel]
                raw = np.asarray(record['raw_projection']).reshape(2, 7)[channel]
                indices = np.arange(1, 8)
                ax.plot(indices, initial, 'o-', color='#0072B2', ms=4, label='Saved feasible initial')
                ax.plot(indices, c, 's-', color='#D55E00', ms=4, label='Saved optimized')
                clipped = raw != initial
                ax.scatter(indices[clipped], raw[clipped], marker='x', color='0.25', s=45, label='Raw projection where clipped')
                active = np.isclose(abs(c), .5, rtol=0, atol=1e-10)
                ax.scatter(indices[active], c[active], facecolors='none', edgecolors='black', s=90, label='Optimized active bound')
                for limit in (-.5, .5):
                    ax.axhline(limit, color='0.6', ls=':', lw=1)
                ax.set(title=f't={record["time"]:.1f} s · {"linear" if channel==0 else "angular"} · {int(active.sum())}/7 active')
                ax.grid(alpha=.2)
                ax.set(xticks=indices, ylim=(-1.4, 1.2))
        axes[-1, 0].set_xlabel('Linear coefficient index (1–7)')
        axes[-1, 1].set_xlabel('Angular coefficient index (1–7)')
        for ax in axes[:, 0]:
            ax.set_ylabel('Coefficient (channel units)')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=2, fontsize=9)
        fig.suptitle('Saved coefficient starts and solutions · bounds unchanged at ±0.5', fontsize=12)
        save(fig, 'early_coefficients')

        fig, axes = plt.subplots(2, 2, figsize=(12., 8.), layout='constrained')
        axes[0, 0].plot(a['iteration_0'], a['objective_0'], c='#D55E00')
        axes[0, 0].set(xlabel='Accepted optimizer iteration', ylabel='Innovation quadratic J',
                        title='First-window saved history · zero start')
        axes[0, 1].semilogy(a['iteration_0'], a['projected_gradient_0'], c='#D55E00')
        axes[0, 1].axhline(1e-6, ls=':', c='0.4', label='Existing gtol=1e-6')
        axes[0, 1].set(xlabel='Accepted optimizer iteration', ylabel='Projected-gradient infinity norm',
                        title='First window · function-reduction stop')
        axes[0, 1].legend(fontsize=8)
        records = results['selected_windows']
        positions = np.arange(4)
        axes[1, 0].bar(positions-.18, [r['initial_objective'] for r in records], width=.36, color='#0072B2', label='Recorded starting J')
        axes[1, 0].bar(positions+.18, [r['final_objective'] for r in records], width=.36, color='#D55E00', label='Recorded final J')
        axes[1, 0].set(xticks=positions, xticklabels=[f'{r["time"]:.1f}' for r in records],
                        xlabel='Window endpoint (s)', ylabel='Innovation quadratic J',
                        title='5 s starts at zero; later starts are projected')
        axes[1, 0].legend(fontsize=8)
        ax = axes[1, 1]
        ax.axis('off')
        table = ax.table(cellText=[[f'{r["time"]:.1f}', r['iterations'], r['function_evaluations'],
            f'{r["projected_gradient_inf"]:.2e}', 'gtol' if r['projected_gradient_met'] else 'ftol'] for r in records],
            colLabels=['End (s)', 'Iter.', 'Calls', 'PG inf', 'Stop'], loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1., 1.7)
        ax.set_title('Saved SciPy success: 4/4 · projected gtol: 1/4')
        ax.text(.5, .1, 'ftol = function-reduction stopping\nSciPy success does not establish stationarity',
                ha='center', va='center', transform=ax.transAxes, fontsize=9)
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            ax.grid(alpha=.2, axis='y')
        save(fig, 'objective_convergence')
    return paths


def make_report(output, result, arrays, tests):
    first = result['first']
    endpoint = result['endpoint']
    birth = result['arrival']['birth_diagnostics']
    reduction = first['initial_objective']-first['final_objective']
    difference = np.asarray(first['mhe_minus_baseline'])
    lines = ['# First-window initialization and trajectory diagnostic', '',
        '**Saved-data analysis only: zero estimator replays, zero simulation regenerations, zero new coefficient optimizations. '
        'The frozen inputs, all existing Stage 2 artifacts, estimator code and solver policies are unchanged.**', '',
        '## Exact first report and plotting/indexing audit', '',
        'At t=5.0 s (native x/y units; theta in stored unwrapped radians):', '',
        '| Quantity | x | y | theta [rad] | Position error | Wrapped heading error [rad / deg] |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
        '| True pose | '+ ' | '.join(f'{v:.12f}' for v in first['truth_pose'])+' | 0 | 0 |']
    for key, label in (('baseline', 'Forward EKF posterior'), ('mhe', 'MHE terminal posterior')):
        r = first[key]
        lines.append(f'| {label} | '+ ' | '.join(f'{v:.12f}' for v in r['pose'])+
            f' | {r["position_error"]:.12f} | {r["heading_error_rad"]:.12f} / {r["heading_error_deg"]:.9f} |')
    lines += ['', f'MHE minus EKF is `{difference.tolist()}` in x, y and wrapped theta; the position separation is '
        f'{np.hypot(*difference[:2]):.12f} native units and heading difference is {np.rad2deg(difference[2]):.9f}°. '
        'The original orange point is correctly indexed: `plot_data.npz:mhe_x[0]` equals '
        '`checkpoints/000/replay.npz:x[-1]` at 5.0 s, replay row 200 and frozen grid row 200. '
        'The reporting code plots this terminal sequence; the saved plot PNG/PDF and plotting-array hashes match '
        'the Stage 2 execution record. There is no evidence of an off-by-one scan, interior-state substitution or '
        'plotting error. The 0–5 s optimized window interior below is explicitly retrospective and is excluded '
        'from causal metrics; only its terminal triangle is the first causal MHE report.', '',
        '![First window and exact endpoints](first_window_trajectory.png)', '',
        '## Arrival and measurement accounting', '',
        'The first window is `[0,5]` s. The saved augmented arrival mean is `[180,50,0,0,...,0]` (35 entries), '
        'with **P=diag(0.001,0.001,0.001,0,...,0)** (35×35); all 16 map slots are inactive. '
        'The full mean/covariance are saved in [diagnostic_arrays.npz](diagnostic_arrays.npz) and [results.json](results.json). '
        'This is exactly the frozen original robot prior and the independent zero-disturbance forward EKF at t=0. '
        'There is no scheduled t=0 scan and no measurement in this arrival. Its mean also equals the true initial '
        'pose by the stipulated prior design. An inaccurate arrival mean does not explain the first terminal error; '
        'finite prior uncertainty and subsequent pose/map coupling remain part of the estimation problem.', '',
        'Replay includes only the 50 scans at 0.1–5.0 s: 100 supplied and consumed observations, '
        '**6 exactly-once births and 94 correction terms**. The first replay row is masked. Births are:', '',
        '| Scan [s] | New IDs, source order |', '| ---: | --- |']
    for time in sorted(set(b['time'] for b in birth['births'])):
        lines.append(f'| {time:.1f} | '+', '.join(str(b['identity']) for b in birth['births'] if b['time'] == time)+' |')
    lines += ['', 'Known-ID plans match saved birth/correction masks; they are disjoint and exhaust the requested observations. '
        'All six births have no following correction at their scan, allowing independent algebraic checks of their '
        'inverse-measurement means, covariance marginals and complete cross-covariance columns from saved posteriors '
        '(absolute tolerance 1e-10). All six pass. No filter is rerun. Source inspection confirms Joseph corrections, '
        'inverse-model covariance augmentation, and exclusion of birth observations from innovation cost. '
        'Estimator construction reads only the sanitized input archive and non-truth settings; map truth and disturbance '
        'truth are absent from that archive. The shared initial pose is an explicitly supplied prior, not access to the true trajectory.', '',
        '## First coefficient start, objective and endpoint', '',
        'The **saved initial coefficients are exactly zeros(14)**, not a warm start from a prior fit. '
        'Coefficient ordering is `[c_v(1:7); c_omega(1:7)]`; complete initial and optimized vectors for all selected '
        'windows appear below and in the JSON. The first fitted vector has **10/14 active bounds**: '
        'full-vector indices **1,2,3,4,5,6,7,8,12,14** (one-based). All seven linear coefficients are at bounds.', '',
        f'The recorded objective falls **{first["initial_objective"]:.12f} → {first["final_objective"]:.12f}**, '
        f'a reduction of {reduction:.12f} ({100*reduction/first["initial_objective"]:.6f}%). '
        f'The {first["iterations"]} accepted iterations and {first["function_evaluations"]} function evaluations are saved. '
        f'SciPy succeeds through `{first["scipy_termination"]}`. '
        f'The projected-gradient infinity norm is **{first["projected_gradient_inf"]:.12e}**, '
        'so the unchanged 1e-6 threshold is **not met** (about 1.81× the threshold). This is a recorded '
        'function-reduction stop, not proof of stationarity or an unfavorable local/global optimum. '
        'The saved 71-point accepted-iterate history supplies the objective and gradient plots; no missing history is invented. '
        f'The best of 41 recorded feasibility probes has J={result["first_saved_probes"]["best"]["objective"]:.12f}, '
        'above the final J; those sparse probes cannot certify optimality.', '',
        'The historical Stage 2 gate recorded a zero-coefficient replay matching the independent forward EKF’s '
        '**entire state/covariance history** at t=5 s (atol=2e-12). Its passed record and matching source/input/forward '
        'hashes are verified here. A standalone zero-replay trajectory and innovations were not saved, so this is '
        '**saved validation evidence**, not a freshly repeated replay. The zero-start J is explicitly recorded in '
        '`fit.json`, its first history row and initial objective evaluations. The optimized J is independently '
        'recomputed here from the 94 saved correction innovations and innovation covariances using linear solves.', '',
        f'At t=5, optimization makes position error worse ({first["baseline"]["position_error"]:.6f} → '
        f'{first["mhe"]["position_error"]:.6f}) and matched map RMSE worse '
        f'({first["baseline_map"]["rmse"]:.6f} → {first["mhe_map"]["rmse"]:.6f}, same six IDs, 75% map coverage). '
        f'Its absolute heading error improves ({abs(first["baseline"]["heading_error_deg"]):.6f}° → '
        f'{abs(first["mhe"]["heading_error_deg"]):.6f}°). Distinguish these outcomes rather than calling every pose component worse.', '',
        '**Terminal disturbance:** sigma=L=5, alpha=M/L=0.8, so alpha*L=M=4. The unchanged C++ adapter gives '
        '`[0,0,0,0,1/6,2/3,1/6]`. Thus w_v uses c_v5–7 and w_omega uses c_omega5–7 '
        '(full indices 5–7 and 12–14). The direct binding basis, saved checkpoint current values, plotting arrays and '
        'independent endpoint stencil agree. These are current endpoint values, not window averages or retrospective interiors.', '',
        '| Terminal channel | True | EKF assumption | MHE current | MHE minus truth |',
        '| --- | ---: | ---: | ---: | ---: |',
        f'| Linear [native units/s] | 0.45 | 0 | {first["current_disturbance"][0]:.12f} | {first["current_disturbance_error"][0]:.12f} |',
        f'| Angular [rad/s] | -0.005 | 0 | {first["current_disturbance"][1]:.12f} | {first["current_disturbance_error"][1]:.12f} |', '',
        'The first endpoint linear estimate is closer to truth than zero, while angular error is much larger. '
        'A good single endpoint channel does not establish a correct input history.', '',
        '![Saved objective and convergence](objective_convergence.png)', '',
        '## Early warm-start lineage', '',
        '| End [s] | Start [s] | Clipped entries | Active bounds | J initial → final | Iter./calls | PG infinity norm | Stop | B/C position error | B/C heading error [deg] | Current [w_v,w_omega] |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |']
    for r in result['selected_windows']:
        lines.append(f'| {r["time"]:.1f} | {r["start"]:.1f} | {r["clipped_count"]} | {r["active_bound_count"]}/14 | '
            f'{r["initial_objective"]:.9f} → {r["final_objective"]:.9f} | {r["iterations"]}/{r["function_evaluations"]} | '
            f'{r["projected_gradient_inf"]:.6e} | {"gtol" if r["projected_gradient_met"] else "ftol"} | '
            f'{r["baseline"]["position_error"]:.6f} / {r["mhe"]["position_error"]:.6f} | '
            f'{r["baseline"]["heading_error_deg"]:.6f} / {r["mhe"]["heading_error_deg"]:.6f} | '
            f'[{r["current_disturbance"][0]:.9f}, {r["current_disturbance"][1]:.9f}] |')
    lines += ['', 'ftol denotes the recorded relative-function-reduction stop; gtol denotes the projected-gradient stop. '
        'Every selected fit reports SciPy success. Later starting objectives belong to their projected starts, not '
        'zero coefficients, and observation windows differ.', '',
        'All eleven saved links from t=5.0 through 6.0 s are verified using the existing coefficient-only projection '
        'and componentwise clipping. No EKF propagation or new candidate-objective evaluation is performed. In particular, t=5.1 '
        'initializes from the t=5.0 optimized coefficients and clips four entries; t=5.2 initializes from t=5.1 and '
        'clips five. The t=6.0 start comes from t=5.9, with five clipped entries. Raw and feasible vectors are saved '
        'in the diagnostic JSON. This proves propagation of the coefficient initialization along the chain; it does '
        'not establish that these starts cause subsequent errors. Every arrival matches the independent forward '
        'posterior at its own boundary, including the full covariance and metadata. The next arrival is at 0.1 s, '
        'not the previous MHE terminal at 5.0 s. There is no optimized-state feedback.', '',
        '![Early causal errors](early_causal_errors.png)', '',
        '![Initial and optimized coefficients](early_coefficients.png)', '',
        '*Black circles mark fitted coefficients at bounds. Gray crosses show raw projected entries that were clipped; '
        'blue markers are the actual saved starts. Channel indices are one-based.*', '',
        '### Exact saved coefficient vectors', '',
        'Each row below lists the complete vectors, grouped by channel; JSON retains their full floating-point values.', '']
    for r in result['selected_windows']:
        lines += [f'**t={r["time"]:.1f} s**', '', '```text']
        for label, key in (('initial', 'initial_coefficients'), ('optimized', 'optimized_coefficients')):
            values = np.asarray(r[key]).reshape(2, 7)
            for channel, name in enumerate(('v', 'omega')):
                lines.append(f'{label} c_{name} = '+json.dumps(values[channel].tolist()))
        lines += ['```', '']
    lines += ['## Interpretation: answers to the nine diagnostic questions', '',
        '1. **Correct first plotted point? Yes.** It is the saved t=5.0 terminal posterior, not an interior point.',
        '2. **Correct arrival? Yes.** It is the original mean/covariance with an empty map and no arrival observations; '
        'the prior mean equals the frozen true initial pose.',
        '3. **Zero replay reproduces B? Confirmed by the saved Stage 2 gate.** It was not rerun, and no separate zero history is available.',
        '4. **Does optimization lower J? Yes.** The recorded zero-start and final costs, plus the independently summed final innovations, establish the reduction.',
        '5. **Does terminal accuracy improve? Position and map worsen; absolute heading improves at t=5.** Full-interval Stage 2 RMSE is a different metric.',
        '6. **Coefficients near bounds? Yes.** Ten first-window coefficients are exactly at ±0.5, including all linear coefficients.',
        '7. **Do poor solutions propagate through starts? The coefficients propagate through verified projected/clipped starts.** '
        'Their causal effect on later accuracy is unproven; arrivals remain independent.',
        '8. **Implementation error found? None in these saved plotting, indexing, arrival, accounting or endpoint checks.** '
        'This limited audit does not rule out every possible model/numerical issue.',
        '9. **Initialization sensitivity established? No.** There is one initial-zero solve and one warm-start chain, without '
        'controlled same-window alternative starts. First-window ftol stopping is recorded, but its PG norm is only about '
        '1.81× gtol; t=5.2 meets gtol and still has poor position/map accuracy.', '',
        '**Implementation:** the checked interfaces and saved validation support correct initialization/accounting/indexing. '
        '**Optimization:** early termination or an unfavorable local solution remains a possibility, not an identified cause; '
        'SciPy success is insufficient evidence of stationarity, while stationarity is insufficient evidence of estimation accuracy. '
        '**Estimation/identifiability:** the strongest direct result is lower innovation quadratic with worse position/map '
        'accuracy and badly biased current angular disturbance. Innovations depend on both estimated state/map and S(c); '
        'this objective is not a pose-error objective. The saved data does not separate residual changes from covariance '
        'weighting changes relative to the zero replay, nor prove lack of identifiability.', '',
        'Missing evidence: the zero replay’s separate innovations/covariances, per-iterate terminal states/maps, and '
        'controlled alternative-initialization solutions. A separately approved follow-up could save those quantities '
        'and compare starts on an identical frozen window/arrival. None is generated here.', '',
        '## Validation, sources and reproduction', '',
        f'Focused extraction tests: `{tests}`. Frozen input hashes, selected checkpoint hashes, saved plotting hashes '
        'and Stage 2 source hashes verify. All pre-task files captured in [before_sha256.json](before_sha256.json) '
        'are checked unchanged. [Full values/evidence](results.json), [diagnostic arrays](diagnostic_arrays.npz), '
        '[validation](validation.json). Each figure has PNG and vector PDF versions. Source revision: '
        f'`{result["source_revision"]}` plus the preserved Stage 2 source hashes. Relevant source references:', '']
    for ref in result['source_references']:
        relative = os.path.relpath(ref['path'], output)
        lines.append(f'- [{ref["path"]}:{ref["line"]}]({relative}#L{ref["line"]}) — `{ref["function"]}`.')
    lines += ['', '```sh', 'export PYTHONPATH=build/bsplines_library', 'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m benchmarks.rectangular_initialization_diagnostic',
        'python3 -B -m pytest -q tests/test_rectangular_initialization_diagnostic.py --junitxml=artifacts/rectangular_baseline/alternative_a/stage2/initialization_diagnostic/pytest.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.rectangular_initialization_diagnostic', '```', '',
        '**STOPPED after saved-data diagnostics. No new estimation, coefficient optimization, tuning or alternative-start experiment.**', '']
    (output/'report.md').write_text('\n'.join(lines))


def preserve_before(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output/'before_sha256.json'
    if not path.exists():
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], text=True).split('\0')
        write_json(path, {name: sha256(name) for name in sorted(set(names)) if name and Path(name).is_file()
                         and not Path(name).is_relative_to(output)})


def run(output=ROOT):
    preserve_before(output)
    results, arrays = extract()
    write_json(output/'results.json', results)
    np.savez_compressed(output/'diagnostic_arrays.npz', **arrays)
    paths = figures(output, results, arrays)
    tests = {}
    if (output/'pytest.xml').exists():
        suites = list(ET.parse(output/'pytest.xml').getroot().iter('testsuite'))
        tests = {key: sum(int(s.get(key, 0)) for s in suites) for key in ('tests', 'failures', 'errors', 'skipped')}
        assert tests['failures'] == tests['errors'] == 0
    before = read_json(output/'before_sha256.json')
    for name, digest in before.items():
        assert sha256(name) == digest, name
    write_json(output/'validation.json', dict(previous_files_unchanged=len(before), tests=tests,
        source_sha256=sha256(__file__), input_and_saved_source_hashes_verified=True,
        plotting_and_terminal_index_verified=True, arrival_and_birth_accounting_verified=True,
        endpoint_and_projection_algebra_verified=True, final_objective_from_saved_residuals_verified=True,
        no_new_estimator_replays=True, no_simulation_regeneration=True, coefficient_optimizations_executed=0,
        figures=paths))
    make_report(output, results, arrays, tests)
    print(json.dumps(dict(report=str(output/'report.md'), first=results['first'],
                          tests=tests, coefficient_optimizations_executed=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.output)


if __name__ == '__main__':
    main()
