"""Geometry and saved-record gates for the single presentation scenario."""

import json

import numpy as np
import pytest

from benchmarks.continuous_visibility import configuration, prepare, verify_inputs
from simulation.continuous_visibility import arc_landmarks, generate


@pytest.fixture(scope='module')
def experiment():
    return generate(configuration())


def test_static_arc_map_has_visibility_and_separation_on_every_scan(experiment):
    data, scheduled, _, audit = experiment
    assert len(arc_landmarks()) == 14
    np.testing.assert_array_equal(data.landmark_map, arc_landmarks())
    np.testing.assert_array_equal(data.landmarks_at_times,
                                  np.broadcast_to(arc_landmarks(), data.landmarks_at_times.shape))
    assert audit['passed'] and audit['scheduled_scan_count'] == 87
    assert audit['visible_count_min_max'] == [4, 6]
    assert audit['empty_scans'] == 0
    assert audit['bearing_span_deg_min_max'][0] > 79.
    assert audit['best_triple_gap_deg_min'] > 25.
    assert audit['minimum_repeated_ids_comparison'] >= 4
    np.testing.assert_allclose(data.times[scheduled], np.arange(1, 88)/10, rtol=0, atol=2e-15)


def test_generation_is_exactly_deterministic(experiment):
    other, scheduled, truth, audit = generate(configuration())
    for a, b in zip(experiment[0], other):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(experiment[1], scheduled)
    assert experiment[2:] == (truth, audit)


def test_sensor_masks_agree_with_independent_geometry(experiment):
    data, scheduled, _, _ = experiment
    delta = data.landmark_map[None, :, :] - data.truth[:, None, :2]
    distance = np.linalg.norm(delta, axis=-1)
    angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - data.truth[:, None, 2]
    bearing = np.arctan2(np.sin(angle), np.cos(angle))
    expected = scheduled[:, None] & (distance >= .2) & (distance <= 6.) & (np.abs(bearing) <= np.pi/2)
    # At exact FOV boundaries compare the original inclusive atan2 convention.
    raw = (angle+np.pi) % (2*np.pi)-np.pi
    boundary = np.abs(np.abs(bearing)-np.pi/2) < 1e-14
    expected[boundary] = (scheduled[:, None] & (distance >= .2) &
                          (distance <= 6.) & (np.abs(raw) <= np.pi/2))[boundary]
    np.testing.assert_array_equal(data.mask, expected)
    assert not data.mask[0].any()
    assert not data.measurements[~expected].any()
    assert np.all(np.abs(data.measurements[expected, 1]) <= np.pi)


def test_masked_records_retain_the_seed7_full_slot_noise_stream(experiment):
    data, scheduled, _, _ = experiment
    cfg = configuration()
    rng = np.random.default_rng(7)
    for i in np.flatnonzero(scheduled):
        delta = data.landmark_map-data.truth[i, :2]
        clean = np.column_stack((np.hypot(delta[:, 0], delta[:, 1]),
                                 wrap(np.arctan2(delta[:, 1], delta[:, 0])-data.truth[i, 2])))
        noise = rng.multivariate_normal(np.zeros(2), cfg['measurement_covariance'], size=14)
        observed = clean[data.mask[i]]+noise[data.mask[i]]
        observed[:, 1] = wrap(observed[:, 1])
        np.testing.assert_array_equal(observed, data.measurements[i, data.mask[i]])


def test_configuration_retains_reference_estimator_and_sensor_assumptions():
    cfg = configuration()
    from pathlib import Path
    reference = json.loads(Path('artifacts/window_policies/constant/configuration.json').read_text())['configuration']
    for key in ('seed', 'disturbance_kind', 'true_disturbance_v_omega', 'command_v_omega',
                'arrival_covariance', 'initial_pose', 'measurement_covariance',
                'continuous_input_noise_spectral_density_Qc', 'coefficient_bounds',
                'capacity', 'sensor', 'degree', 'segments', 'window_length_seconds',
                'total_duration_seconds', 'integration_step_seconds', 'measurement_interval_seconds'):
        assert cfg[key] == reference[key], key


def test_inadequate_layout_is_rejected_before_filtering():
    cfg = configuration()
    cfg['landmark_coordinates'] = cfg['landmark_coordinates'][:2]
    with pytest.raises(ValueError, match='Geometry failed before estimation'):
        generate(cfg)


def test_frozen_inputs_are_idempotent_and_changes_are_detected(tmp_path):
    prepare(tmp_path)
    original = (tmp_path/'dataset.npz').read_bytes()
    prepare(tmp_path)
    assert (tmp_path/'dataset.npz').read_bytes() == original
    cfg = tmp_path/'configuration.json'
    cfg.write_text(cfg.read_text()+' ')
    with pytest.raises(ValueError, match='Frozen input changed'):
        verify_inputs(tmp_path)


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def test_report_matches_ids_and_excludes_unmatched_landmarks():
    from benchmarks.continuous_visibility_report import matched_errors
    # B's slots have IDs [1,0], C's [0,2]; only ID 0 is matched.
    bx = np.array([[0., 0., 0., 999., 999., 4., 6.]])
    cx = np.array([[0., 0., 0., 2., 5., -999., -999.]])
    active = np.array([[True, True]])
    values, counts = matched_errors(bx, active, np.array([[1, 0]]), cx, active,
                                   np.array([[0, 2]]), np.array([[1., 2.], [4., 4.], [0., 0.]]))
    assert counts == [1]
    np.testing.assert_allclose(values, [5., np.sqrt(10.)], rtol=0, atol=1e-15)
