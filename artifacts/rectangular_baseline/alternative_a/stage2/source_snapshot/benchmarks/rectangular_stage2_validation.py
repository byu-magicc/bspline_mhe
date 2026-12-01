"""Mandatory no-optimization gate for the frozen rectangular Alternative A."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.milestone4c import covariance_summary
from benchmarks.rectangular_alternative_a import load_npz, verify_frozen
from estimation.fixed_window_objective import checked_evaluation
from estimation.moving_horizon import ForwardArrivals, ReplayData
from estimation.prepared_slam import PreparedProgramCache, prepare_slam_window
from estimation.propagation import rk4_stage_times
from estimation.slam import INITIALIZED, UPDATED, create_state, filter_slam, SlamState
from splines import UniformBasis


INPUTS = Path('artifacts/rectangular_baseline/alternative_a')
ROOT = INPUTS/'stage2'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def source_hashes():
    paths = [p for folder in ('estimation', 'models', 'splines') for p in Path(folder).glob('*.py')]
    paths += [Path(__file__), Path('tests/test_rectangular_stage2.py'), Path('tests/test_prepared_slam.py')]
    return {str(p): sha256(p) for p in sorted(paths)}


def input_hashes():
    frozen = verify_frozen(INPUTS)
    return {str(INPUTS/name): digest for name, digest in frozen['hashes'].items()}


def load_inputs():
    """Estimation receives only this archive and non-truth algorithm settings."""
    input_hashes()
    a = load_npz(INPUTS/'estimator_inputs.npz')
    cfg = json.loads((INPUTS/'configuration.json').read_text())
    settings = {k: cfg[k] for k in ('capacity', 'degree', 'segments', 'window_length_seconds',
                                   'integration_step_seconds', 'coefficient_bounds')}
    return a, settings


def build_forward(a, settings):
    data = ReplayData(a['times'], a['measurements'], a['ids'], a['measurement_covariance'],
                      a['mask'], a['scheduled'])
    initial = create_state(a['initial_pose'], a['initial_covariance'], settings['capacity'])
    return ForwardArrivals(data, initial, None, a['continuous_input_noise_spectral_density'],
        degree=settings['degree'], M=settings['segments'], max_step=settings['integration_step_seconds'],
        command_stages=a['command_stages'])


def prepared_window(forward, window, cache):
    return prepare_slam_window(window.arrival, window.times, None, window.basis, window.Qc,
        window.measurements, window.ids, forward.data.covariance, window.mask,
        coefficient_count=2*(forward.degree+forward.M), cache=cache,
        command_stages=window.command_stages)


def save_forward(path, forward):
    np.savez_compressed(path, times=forward.data.times,
        **{k: np.asarray(v) for k, v in forward.result.states._asdict().items()},
        statuses=np.asarray(forward.result.observations.status),
        slots=np.asarray(forward.result.observations.slot))


def verify_truth_propagation(a):
    """Isolated simulation check; these truth arrays never enter build_forward."""
    reference = load_npz(INPUTS/'dataset.npz')
    B = UniformBasis(3, 4).evaluate(rk4_stage_times(a['times']), 20.)
    initial = create_state(a['initial_pose'], np.zeros((3, 3)), 1)
    empty_y = np.zeros((len(a['times']), 1, 2))
    empty_mask = np.zeros((len(a['times']), 1), bool)
    empty_ids = np.zeros((len(a['times']), 1), np.int64)
    propagate = jax.jit(lambda c: filter_slam(initial, a['times'], None, B, c, np.zeros((2, 2)),
        empty_y, empty_ids, a['measurement_covariance'], empty_mask, command_stages=a['command_stages']))
    errors = {}
    for name, coefficients in (('nominal', np.zeros(14)),
                                ('truth', np.repeat([.45, -.005], 7))):
        result = propagate(coefficients)
        actual = np.asarray(result.states.x)[:, :3]
        np.testing.assert_allclose(actual, reference[name], rtol=0, atol=1e-9)
        errors[name+'_max_absolute'] = float(np.max(abs(actual-reference[name])))
    return errors


def verify_stage_boundaries(a):
    stages, commands = a['command_stages'], a['controls']
    np.testing.assert_array_equal(stages, np.repeat(commands[:, None, :], 4, axis=1))
    changes = np.flatnonzero(np.any(commands[1:] != commands[:-1], axis=1))+1
    records = []
    for index in changes:
        np.testing.assert_array_equal(stages[index-1, -1], commands[index-1])
        np.testing.assert_array_equal(stages[index, 0], commands[index])
        records.append(dict(time=float(a['times'][index]), prior_endpoint=stages[index-1, -1].tolist(),
                            next_start=stages[index, 0].tolist()))
    assert any(r['prior_endpoint'][1] == 0 and r['next_start'][1] != 0 for r in records)
    assert any(r['prior_endpoint'][1] != 0 and r['next_start'][1] == 0 for r in records)
    return records


def verify_all_windows(a, settings, forward):
    ends = a['times'][a['scheduled'] & (a['times'] >= 5.)]
    assert len(ends) == 151
    cache = PreparedProgramCache()
    summaries = []
    before = [np.asarray(v).copy() for v in forward.result.states]
    representative = {0, 50, 100, 150}
    for index, end in enumerate(ends):
        w = forward.window(float(end), settings['window_length_seconds'])
        selected = w.source_indices
        start_node = int(np.flatnonzero(a['times'] == w.start)[0])
        np.testing.assert_array_equal(selected, np.arange(start_node+1, selected[-1]+1))
        np.testing.assert_array_equal(w.times, a['times'][start_node:selected[-1]+1])
        np.testing.assert_array_equal(w.command_stages, a['command_stages'][selected-1])
        np.testing.assert_array_equal(w.Qc, a['continuous_input_noise_spectral_density'][selected-1])
        np.testing.assert_array_equal(w.measurements[1:], a['measurements'][selected])
        np.testing.assert_array_equal(w.ids[1:], a['ids'][selected])
        np.testing.assert_array_equal(w.mask[1:], a['mask'][selected])
        assert not w.mask[0].any() and w.mask.sum() == 100
        for actual, expected in zip(w.arrival, forward.result.states):
            np.testing.assert_array_equal(actual, expected[start_node])
        bound = prepared_window(forward, w, cache)
        np.testing.assert_array_equal(bound.data.Qc, w.Qc)
        np.testing.assert_array_equal(bound.data.commands, w.command_stages)
        if index in representative:
            result = checked_evaluation(bound.program()[0], np.zeros(14))
            # Full history, all covariance blocks and metadata, not pose alone.
            for actual, expected in zip(result.states, forward.result.states):
                np.testing.assert_allclose(actual, np.asarray(expected)[start_node:selected[-1]+1],
                                           rtol=0, atol=2e-12)
            np.testing.assert_array_equal(result.statuses[1:], forward.result.observations.status[selected])
            assert int(result.requested_count) == int(result.valid_count) == 100
            assert int(result.initialization_count)+int(result.correction_count) == 100
            assert not np.any(np.asarray(result.initialization_mask) & np.asarray(result.valid_mask))
            covariance_summary(result.states)
            nonzero = checked_evaluation(bound.program()[0], np.repeat([.01, -.0001], 7))
            assert bool(nonzero.candidate_valid)
            for actual, expected in zip(forward.result.states, before):
                np.testing.assert_array_equal(actual, expected)
        summaries.append(dict(end=float(end), start=w.start, arrival_node=start_node,
            interval_count=len(w.Qc), observations=int(w.mask.sum()),
            births=int(np.sum(np.asarray(bound.data.expected) == INITIALIZED)),
            corrections=int(np.sum(np.asarray(bound.data.expected) == UPDATED)),
            checked_replay=index in representative))
    return summaries


def validate(output=ROOT):
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = dict(passed=False, coefficient_optimizations_executed=0,
                  input_hashes=input_hashes(), source_hashes=source_hashes())
    try:
        a, settings = load_inputs()
        result['truth_propagation'] = verify_truth_propagation(a)
        result['command_boundary_checks'] = verify_stage_boundaries(a)
        begin = time.perf_counter()
        forward = build_forward(a, settings)
        result['forward_seconds_including_compilation_and_checks'] = time.perf_counter()-begin
        result['forward_covariance'] = covariance_summary(forward.result.states)
        statuses = np.asarray(forward.result.observations.status)
        assert np.sum(statuses == INITIALIZED) == 8 and np.sum(statuses == UPDATED) == 392
        assert np.sum((statuses == INITIALIZED) | (statuses == UPDATED)) == a['mask'].sum() == 400
        assert forward.result.states.x.shape == (801, 35)
        assert forward.result.states.covariance.shape == (801, 35, 35)
        P = np.asarray(forward.result.states.covariance[-1])
        assert np.linalg.norm(P[:3, 3:19]) > 0 and np.linalg.norm(P[3:5, 5:7]) > 0
        save_forward(output/'forward.npz', forward)
        result['windows'] = verify_all_windows(a, settings, forward)
        result['forward_sha256'] = sha256(output/'forward.npz')
        result['passed'] = True
    except Exception as error:
        result['failure'] = dict(type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
    result['gate_seconds'] = time.perf_counter()-start
    write_json(output/'preoptimization_validation.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('windows', 'source_hashes', 'input_hashes', 'command_boundary_checks')}, indent=2), flush=True)
    if not result['passed']:
        raise RuntimeError('Mandatory pre-optimization gate failed; STOP. No coefficient fits may run.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    validate(args.output)


if __name__ == '__main__':
    main()
