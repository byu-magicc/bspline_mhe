"""Focused constant-input sensitivity checks; no EKF or optimizer is run."""

import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import pytest

from benchmarks.rectangular_sensitivity import (CASES, SOURCE, compute, diagnostic,
    measurement_difference, normalized_metrics)
from simulation.rectangular_baseline import analytical_truth


@pytest.fixture(scope='module')
def analysis():
    with jax.experimental.enable_x64():
        return compute()


def test_all_four_trajectories_and_illustrations_obey_known_heading_and_exact_flow(analysis):
    a, r = analysis
    with np.load(SOURCE/'dataset.npz') as frozen:
        controls = frozen['controls']
    for name, parameters in CASES.items():
        np.testing.assert_allclose(a[name+'_poses'][:, 2]-a['zero_poses'][:, 2],
                                   parameters[1]*a['times'], rtol=0, atol=1e-11)
        exact = analytical_truth(a['zero_poses'][0], a['times'], controls, np.asarray(parameters))
        # Coarse RK4 curvature error grows with angular bias; use the same
        # 1e-4 native-unit threshold fixed in the source Stage 1 validation.
        np.testing.assert_allclose(a[name+'_poses'], exact, rtol=0, atol=1e-4)
        assert np.all(np.abs(parameters) <= .5)
    assert r['cases']['linear_only']['final_position_difference'] < 1e-9
    assert r['cases']['linear_only']['maximum_position_difference'] > .7


def test_predictions_use_frozen_ids_and_match_manual_range_bearing(analysis):
    a, _ = analysis
    with np.load(SOURCE/'dataset.npz') as frozen:
        np.testing.assert_array_equal(a['fixed_ids'], frozen['ids'][frozen['scan_nodes'], :2])
    assert a['fixed_ids'].shape == (200, 2)
    for name in CASES:
        poses = a[name+'_poses'][a['scan_nodes']]
        delta = a['fixed_landmarks']-poses[:, None, :2]
        expected = np.stack((np.hypot(delta[:, :, 0], delta[:, :, 1]),
                              np.arctan2(delta[:, :, 1], delta[:, :, 0])-poses[:, None, 2]), axis=-1)
        np.testing.assert_allclose(a[name+'_predictions'], expected, rtol=0, atol=1e-12)


def test_normalization_and_bearing_branch_are_independent_of_visibility():
    a = np.array([[[12., -np.pi+.02], [8., .2]]])
    b = np.array([[[2., np.pi-.03], [18., .2]]])
    difference = measurement_difference(a, b)
    np.testing.assert_allclose(difference[0, 0], [10., .05], rtol=0, atol=1e-15)
    metrics = normalized_metrics(difference, [10., .1])
    np.testing.assert_allclose(metrics['rms_sigma'], [1., np.sqrt(.125)], rtol=0, atol=1e-14)
    np.testing.assert_allclose(metrics['max_abs_sigma'], [1., .5], rtol=0, atol=1e-14)


def test_ad_and_window_reset_tangents_pass_recorded_finite_difference_checks(analysis):
    a, r = analysis
    assert len(r['validation']['fd_checks']) == 4
    assert max(row['max_scaled_absolute_error'] for row in r['validation']['fd_checks']) < 2e-7
    assert max(row['max_physical_absolute_error'] for row in r['validation']['reset_tangent_checks']) < 2e-9
    for base in ('zero', 'proposed'):
        B = a[base+'_pose_parameter_jacobian']
        np.testing.assert_array_equal(B[:, 2, 0], 0.)
        np.testing.assert_allclose(B[:, 2, 1], a['times'], rtol=0, atol=1e-11)
        assert len(r['sensitivity'][base]['five_second_reset_windows']) == 151


def test_conditioning_does_not_imply_large_signal():
    info = diagnostic(np.diag([.02, .03]))
    assert info['rank'] == 2 and info['condition'] == pytest.approx(1.5)
    assert not info['weak_conditioning'] and info['weak_linear_amplitude']
    assert diagnostic(np.array([[1., 1.], [2., 2.]]))['rank'] == 1


def test_segment_boundaries_and_frozen_stage1_inputs_are_preserved(analysis):
    a, r = analysis
    proposed = [s for s in r['segments'] if s['case'] == 'proposed']
    assert len(proposed) == 17
    assert sum(s['kind'] == 'turn' for s in proposed) == 8
    assert proposed[0]['start'] == 0. and proposed[-1]['end'] == 20.
    for s, following in zip(proposed, proposed[1:]):
        assert s['end'] == following['start']
        assert s['exit_position_error'] == following['entry_position_error']
    for name in CASES:
        if name.startswith('illustration'):
            assert r['cases'][name]['alternative_not_selected']
    frozen = json.loads((SOURCE/'frozen_inputs.json').read_text())
    for name, expected in frozen['hashes'].items():
        assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() == expected
    assert not list((SOURCE/'sensitivity').glob('fit_*.json'))
