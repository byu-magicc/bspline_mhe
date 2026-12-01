"""Rectangular adapters and accounting; no coefficient optimization."""

from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.rectangular_stage2_validation import (build_forward, load_inputs, prepared_window,
    verify_all_windows, verify_stage_boundaries, verify_truth_propagation)
from estimation.fixed_window_objective import checked_evaluation, InvalidCandidateError
from estimation.moving_horizon import ForwardArrivals
from estimation.prepared_slam import PreparedProgramCache, prepare_slam_window
from estimation.slam import create_state, filter_slam


@pytest.fixture(scope='module', autouse=True)
def precision():
    with jax.experimental.enable_x64():
        yield


@pytest.fixture(scope='module')
def inputs():
    return load_inputs()


@pytest.fixture(scope='module')
def forward(inputs):
    return build_forward(*inputs)


def test_frozen_phase_propagation_matches_nominal_and_disturbed_truth(inputs):
    errors = verify_truth_propagation(inputs[0])
    assert max(errors.values()) < 1e-9


def test_boundary_stages_are_from_the_interval_not_the_next_phase(inputs):
    records = verify_stage_boundaries(inputs[0])
    assert len(records) > 200
    turns = [r for r in records if r['prior_endpoint'][1] != r['next_start'][1]]
    assert len(turns) == 32


def test_every_window_and_representative_replay_preserve_all_input_slices(inputs, forward):
    summaries = verify_all_windows(*inputs, forward)
    assert len(summaries) == 151
    assert sum(r['checked_replay'] for r in summaries) == 4
    assert all(r['interval_count'] == 200 and r['observations'] == 100 for r in summaries)


def test_arrivals_ignore_future_measurements_and_keep_all_cross_covariances(inputs, forward):
    a, settings = inputs
    changed = dict(a)
    changed['measurements'] = a['measurements'].copy()
    changed['measurements'][a['times'] > 10.] += [1., .01]
    later = build_forward(changed, settings)
    for left, right in zip(forward.result.states, later.result.states):
        np.testing.assert_array_equal(np.asarray(left)[:401], np.asarray(right)[:401])
    arrival = forward.at(10.)
    assert arrival.covariance.shape == (35, 35)
    assert np.linalg.norm(np.asarray(arrival.covariance)[:3, 3:19]) > 0
    assert np.linalg.norm(np.asarray(arrival.covariance)[3:5, 5:7]) > 0
    with pytest.raises(ValueError, match='saved grid'):
        forward.at(10.0125)


def test_per_interval_noise_is_checked_at_every_index_and_wrong_sizes_reject(inputs, forward):
    window = forward.window(10., 5.)
    good = prepared_window(forward, window, PreparedProgramCache())
    for index in (0, 100, 199):
        Qc = np.asarray(window.Qc).copy()
        Qc[index, 0, 0] = -1.
        data = good.data._replace(Qc=jnp.asarray(Qc))
        from estimation.slam_window_objective import evaluate_slam_window
        result = jax.jit(lambda c: evaluate_slam_window(c, data))(np.zeros(14))
        assert not result.candidate_valid and np.isnan(result.innovation_quadratic)
    with pytest.raises(ValueError, match='inconsistent grid'):
        prepare_slam_window(window.arrival, window.times, None, window.basis,
            inputs[0]['continuous_input_noise_spectral_density'], window.measurements, window.ids,
            forward.data.covariance, window.mask, command_stages=window.command_stages)


def test_constant_and_repeated_intensity_have_identical_replays_and_gradients(inputs, forward):
    window = forward.window(10., 5.)
    cache = PreparedProgramCache()
    Qc = np.diag([.01, .001])
    outputs = []
    for noise in (Qc, np.broadcast_to(Qc, (200, 2, 2))):
        bound = prepare_slam_window(window.arrival, window.times, None, window.basis,
            noise, window.measurements, window.ids, forward.data.covariance,
            window.mask, cache=cache, command_stages=window.command_stages)
        outputs.append(bound)
    coefficients = np.repeat([.01, -.0001], 7)
    for left, right in zip(outputs[0].program()[0](coefficients), outputs[1].program()[0](coefficients)):
        for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(outputs[0].program('value_gradient')[0](coefficients)[1],
                                  outputs[1].program('value_gradient')[0](coefficients)[1])


def test_explicit_commands_bypass_callback_and_invalid_shapes_reject(inputs):
    a, settings = inputs
    def forbidden(t):
        raise AssertionError('a global callback must not be used')
    initial = create_state(a['initial_pose'], a['initial_covariance'], settings['capacity'])
    arguments = (initial, a['times'][:5], forbidden, np.zeros((4, 4, 7)), np.zeros(14),
        a['continuous_input_noise_spectral_density'][:4], a['measurements'][:5], a['ids'][:5],
        a['measurement_covariance'], a['mask'][:5])
    result = jax.jit(lambda: filter_slam(*arguments, command_stages=a['command_stages'][:4]))()
    assert np.isfinite(result.states.x).all()
    with pytest.raises(ValueError, match='command stages'):
        filter_slam(*arguments, command_stages=a['command_stages'][:3])


def test_full_objective_gradient_with_phase_commands_and_sliced_noise(inputs, forward):
    window = forward.window(10., 5.)
    bound = prepared_window(forward, window, PreparedProgramCache())
    coefficients = np.repeat([.01, -.0001], 7)
    value = bound.program()[0]
    gradient = np.asarray(bound.program('value_gradient')[0](coefficients)[1])
    step = 1e-5
    finite = np.array([(float(value(coefficients+d).innovation_quadratic)-
                       float(value(coefficients-d).innovation_quadratic))/(2*step)
                       for d in np.eye(14)*step])
    np.testing.assert_allclose(gradient, finite, rtol=2e-5, atol=2e-6)

