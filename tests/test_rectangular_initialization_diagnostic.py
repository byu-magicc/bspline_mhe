"""Validate read-only extraction independently; no estimator execution."""

import ast
from pathlib import Path

import numpy as np
import pytest

from benchmarks.rectangular_initialization_diagnostic import (INPUTS, ROOT, STAGE2, extract,
    load_npz, read_json, sha256)


@pytest.fixture(scope='module')
def diagnostic():
    return extract()


def test_exact_first_point_matches_terminal_and_common_physical_timestamp(diagnostic):
    result, arrays = diagnostic
    first = result['first']
    np.testing.assert_array_equal(first['truth_pose'], [300.56963824089263, 248.9431221560179, 3.1165926535898096])
    np.testing.assert_array_equal(first['baseline']['pose'], [290.71242590175336, 251.55188727148155, 3.150305748785119])
    np.testing.assert_array_equal(first['mhe']['pose'], [276.09718424946743, 269.08112315966974, 3.0951152994927313])
    plotted = load_npz(STAGE2/'plot_data.npz')
    replay = load_npz(STAGE2/'checkpoints/000/replay.npz')
    assert plotted['times'][0] == replay['times'][-1] == first['time'] == 5.
    np.testing.assert_array_equal(plotted['mhe_x'][0], replay['x'][-1])
    assert result['first_point_plot_index'] == 0 and result['first_point_replay_index'] == 200
    np.testing.assert_array_equal(arrays['first_window_mhe_retrospective'][-1], first['mhe']['pose'])
    assert arrays['times'][0] == 5. and len(arrays['times']) == 11


def test_pose_and_matched_map_errors_recompute_independently(diagnostic):
    result, _ = diagnostic
    truth = load_npz(INPUTS/'dataset.npz')
    baseline = load_npz(STAGE2/'forward.npz')
    for row in result['selected_windows']:
        node = int(np.flatnonzero(truth['times'] == row['time'])[0])
        replay = load_npz(STAGE2/'checkpoints'/f'{row["index"]:03d}'/'replay.npz')
        for method in ('baseline', 'mhe'):
            x, active, ids = ((baseline[k][node] if method == 'baseline' else replay[k][-1])
                               for k in ('x', 'active', 'truth_ids'))
            delta = x[:3]-truth['truth'][node]
            angle = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            np.testing.assert_allclose(row[method]['position_error'], np.sqrt(delta[0]**2+delta[1]**2), rtol=0, atol=1e-13)
            np.testing.assert_allclose(row[method]['heading_error_rad'], angle, rtol=0, atol=1e-14)
            squared = [sum((x[3+2*s:5+2*s]-truth['landmark_map'][ids[s]])**2) for s in np.flatnonzero(active)]
            np.testing.assert_allclose(row[method+'_map']['rmse'], np.sqrt(sum(squared)/len(squared)), rtol=0, atol=1e-13)
    first = result['first']
    assert first['mhe']['position_error'] > first['baseline']['position_error']
    assert abs(first['mhe']['heading_error_rad']) < abs(first['baseline']['heading_error_rad'])
    assert first['mhe_map']['rmse'] > first['baseline_map']['rmse']


def test_original_arrival_and_exactly_once_births_match_saved_records(diagnostic):
    result, arrays = diagnostic
    arrival = result['arrival']
    assert arrival['time'] == 0. and arrival['measurements_in_arrival'] == 0
    np.testing.assert_array_equal(arrays['first_arrival_x'][:3], [180., 50., 0.])
    np.testing.assert_array_equal(arrays['first_arrival_covariance'][:3, :3], .001*np.eye(3))
    assert not arrays['first_arrival_covariance'][3:].any() and not arrays['first_arrival_covariance'][:, 3:].any()
    assert not any(arrival['active'])
    records = arrival['birth_diagnostics']
    assert [(r['time'], r['identity']) for r in records['births']] == [(.1, 3), (.1, 2), (.9, 4), (2.1, 5), (4.1000000000000005, 7), (4.1000000000000005, 6)]
    assert records['correction_count'] == 94 and arrival['window_observations'] == 100
    assert len(records['algebraic_augmentation_checks']) == 6
    for record in records['algebraic_augmentation_checks']:
        assert max(v for k, v in record.items() if k.endswith('absolute')) < 1e-10
    assert not {'truth', 'landmark_map', 'disturbance_truth'} & load_npz(INPUTS/'estimator_inputs.npz').keys()


def test_recorded_objective_and_convergence_are_not_fresh_estimator_evaluations(diagnostic):
    result, arrays = diagnostic
    first = result['first']
    assert first['initial_objective'] == 144.97409763206434
    assert first['final_objective'] == 137.07019065274548
    replay = load_npz(STAGE2/'checkpoints/000/replay.npz')
    total = 0.
    for node, observation in np.argwhere(replay['correction_mask']):
        r = replay['innovations'][node, observation]
        S = replay['innovation_covariances'][node, observation]
        total += float(r@np.linalg.solve(S, r))
    np.testing.assert_allclose(total, first['final_objective'], rtol=0, atol=1e-12)
    assert len(arrays['objective_0']) == first['iterations']+1 == 71
    assert first['function_evaluations'] == 74 and first['scipy_success']
    assert first['projected_gradient_inf'] == 1.8079958280057935e-6
    assert not first['projected_gradient_met'] and 'REL_REDUCTION' in first['scipy_termination']
    assert result['selected_windows'][2]['projected_gradient_met']
    assert not result['zero_replay_evidence']['standalone_zero_replay_history_saved']
    assert not result['zero_replay_evidence']['new_zero_replay_performed']
    assert result['zero_replay_evidence']['gate_passed']


def test_saved_warm_starts_bound_counts_arrivals_and_endpoint_order(diagnostic):
    result, _ = diagnostic
    assert [r['clipped_count'] for r in result['selected_windows']] == [0, 4, 5, 5]
    assert [r['active_bound_count'] for r in result['selected_windows']] == [10, 10, 10, 9]
    np.testing.assert_array_equal(result['first']['initial_coefficients'], np.zeros(14))
    assert result['endpoint']['normalized_terminal_time'] == 4.
    baseline = load_npz(STAGE2/'forward.npz')
    for row in result['early_windows']:
        replay = load_npz(STAGE2/'checkpoints'/f'{row["index"]:03d}'/'replay.npz')
        n = int(np.flatnonzero(baseline['times'] == row['start'])[0])
        for key in ('x', 'covariance', 'active', 'truth_ids'):
            np.testing.assert_array_equal(replay['arrival_'+key], baseline[key][n])
        c = row['optimized_coefficients']
        expected = [(c[4]+4*c[5]+c[6])/6, (c[11]+4*c[12]+c[13])/6]
        np.testing.assert_allclose(expected, row['current_disturbance'], rtol=0, atol=1e-15)
    assert result['early_windows'][1]['coefficient_predecessor_index'] == 0
    assert result['early_windows'][10]['coefficient_predecessor_index'] == 9


def test_diagnostic_cannot_import_estimators_and_preserves_existing_files():
    path = Path('benchmarks/rectangular_initialization_diagnostic.py')
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert not node.module.startswith(('estimation', 'simulation', 'benchmarks.rectangular_stage2'))
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(('estimation', 'simulation', 'scipy', 'jax')) for a in node.names)
    for name, digest in read_json(ROOT/'before_sha256.json').items():
        assert sha256(name) == digest, name
