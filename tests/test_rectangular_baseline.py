"""Stage 1 reconstruction/measurement tests; no coefficient fits are run."""

import json

import jax
import numpy as np
import pytest

from benchmarks.rectangular_baseline import reconstruct, runtime_projection
from simulation.rectangular_baseline import configuration, original_commands, record_measurements


@pytest.fixture(scope='module')
def scenario():
    with jax.experimental.enable_x64():
        return reconstruct()


def test_source_commands_and_landmark_geometry_are_preserved():
    cfg = configuration()
    assert cfg['initial_pose'] == [180, 50, 0]
    assert cfg['steps'] == 200 and cfg['delta_t'] == .1
    assert cfg['sensor']['range_max'] is None and cfg['sensor']['field_of_view_rad'] == np.pi
    assert cfg['max_observations'] == 2 and cfg['betas'] == [10, 10*np.pi/180]
    coordinates = np.asarray(cfg['landmark_coordinates'])
    np.testing.assert_allclose(coordinates[:, 0], [21, 161+1/3, 301+2/3, 442, 442, 301+2/3, 161+1/3, 21], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(coordinates[:, 1], [0]*4+[296]*4)
    commands = original_commands()
    np.testing.assert_array_equal(np.flatnonzero(commands[:, 0]), [20, 40, 70, 90, 120, 140, 170, 190])
    np.testing.assert_array_equal(commands[20], [np.pi/4, 10, np.pi/4])
    np.testing.assert_array_equal(commands[40], [np.pi/4, 0, np.pi/4])


def test_continuous_rk4_matches_archived_original_at_scan_endpoints(scenario):
    cfg, a, checks, _ = scenario
    assert checks['original_matches_archived_nominal_exactly']
    delta = a['nominal'][a['scan_nodes']]-a['original_nominal'][1:]
    delta[:, 2] = (delta[:, 2]+np.pi) % (2*np.pi)-np.pi
    np.testing.assert_allclose(delta[:, :2], 0., rtol=0, atol=1e-9)
    np.testing.assert_allclose(delta[:, 2], 0., rtol=0, atol=1e-12)
    np.testing.assert_allclose(a['nominal'][-1, :2], [180, 50], rtol=0, atol=1e-9)


def test_truth_refines_against_independent_exact_held_input_flow(scenario):
    checks = scenario[2]
    coarse = np.asarray(checks['disturbed_rk4_vs_exact_flow_max_abs_pose_error'])
    refined = np.asarray(checks['refined_rk4_vs_exact_flow_max_abs_pose_error'])
    assert np.max(coarse[:2]) < 1e-4
    assert np.max(refined[:2]) < np.max(coarse[:2])/10.
    np.testing.assert_allclose(checks['disturbance_final_heading_departure_rad'], -.04, rtol=0, atol=1e-12)


def test_recording_is_deterministic_and_does_not_change_global_rng(scenario):
    cfg, a, _, _ = scenario
    before = np.random.get_state()
    repeated = record_measurements(a['times'], a['truth'], cfg)
    after = np.random.get_state()
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left, right)
    for key, value in repeated.items():
        np.testing.assert_array_equal(value, a[key])


def test_original_selection_order_and_sensor_masking(scenario):
    cfg, a, _, _ = scenario
    assert not a['mask'][~a['scheduled']].any()
    assert not a['measurements'][~a['mask']].any()
    assert np.all(a['mask'].sum(axis=1) <= 2)
    points = a['landmark_map']
    for node in a['scan_nodes']:
        mask = a['mask'][node]
        selected = a['ids'][node, mask]
        delta = points-a['truth'][node, :2]
        angles = (np.arctan2(delta[:, 1], delta[:, 0])-a['truth'][node, 2]+3*np.pi) % (2*np.pi)-np.pi
        candidates = np.flatnonzero(np.abs(angles) <= np.pi/2)
        # Reproduce the two documented sorting passes independently.
        by_range = candidates[np.argsort(np.linalg.norm(delta[candidates], axis=1))]
        expected = by_range[np.argsort(np.abs(angles[by_range]))][:2]
        np.testing.assert_array_equal(selected, expected)
        assert np.all(a['geometric_visible_by_id'][node, selected])


def test_births_windows_runtime_and_json_are_stage1_only(scenario):
    _, a, _, audit = scenario
    assert audit['scheduled_scans'] == 200 and audit['full_window_fits'] == 151
    assert all(w['scans'] == 50 for w in audit['windows'])
    assert audit['births'] == 8
    assert audit['births']+audit['corrections'] == audit['total_observations']
    assert not np.any(a['birth_opportunity_by_id'] & a['correction_opportunity_by_id'])
    assert json.loads(json.dumps(audit)) == audit
    estimate = runtime_projection(audit)
    assert estimate['reference_rate_total_seconds'] == estimate['reference_first_update_seconds']+150*estimate['reference_subsequent_mean_seconds']
    assert estimate['fifty_second_alternative']['fits'] == 451


def test_explicit_command_stages_hold_each_side_of_phase_boundaries(scenario):
    a = scenario[1]
    assert np.max(np.diff(a['times'])) < .025+1e-13
    np.testing.assert_array_equal(a['command_stages'], np.repeat(a['controls'][:, None, :], 4, axis=1))
    # The first held rotation phase is motionless; the next step translates.
    np.testing.assert_array_equal(a['command_stages'][0, -1], [0., 0.])
    np.testing.assert_array_equal(a['command_stages'][1, 0], [200., 0.])
