"""One frozen Alternative A paired experiment, checkpointed after every fit."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import time
import xml.etree.ElementTree as ET

import jax
import numpy as np
import scipy

from benchmarks.milestone4c import covariance_summary
from benchmarks.rectangular_alternative_a import load_npz
from benchmarks.rectangular_stage2_validation import (INPUTS, ROOT, build_forward, input_hashes,
    load_inputs, prepared_window, save_forward, sha256, source_hashes, write_json)
from benchmarks.window_policy_comparison import save_replay
from estimation.coefficient_optimization import DEFAULT_OPTIONS, optimize_coefficients
from estimation.fixed_window_objective import InvalidCandidateError, checked_evaluation
from estimation.moving_horizon import initial_guess
from estimation.prepared_slam import PreparedProgramCache, prepare_slam_window
from splines import UniformBasis


def execution_identity():
    sources = source_hashes()
    for name in ('benchmarks/rectangular_stage2.py', 'benchmarks/milestone4c.py',
                 'benchmarks/window_policy_comparison.py'):
        sources[name] = sha256(name)
    return dict(input_sha256=input_hashes(), source_sha256=sources,
        source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        policy='one projected-start full-window fit at every scan from 5.0 through 20.0 seconds',
        optimizer_options=DEFAULT_OPTIONS, bounds=[[-.5, .5]]*14,
        arrival_policy='independent zero-disturbance forward EKF posterior through t-L')


def require_gate(output):
    gate = json.loads((output/'preoptimization_validation.json').read_text())
    assert gate['passed'] and gate['input_hashes'] == input_hashes()
    assert gate['source_hashes'] == source_hashes(), 'gate sources have changed'
    suites = list(ET.parse(output/'preoptimization_pytest.xml').getroot().iter('testsuite'))
    tests = {k: sum(int(s.get(k, 0)) for s in suites) for k in ('tests', 'failures', 'errors', 'skipped')}
    assert tests['tests'] > 0 and tests['failures'] == tests['errors'] == tests['skipped'] == 0, tests
    return gate, tests


def completed_checkpoints(output, identity):
    roots = sorted((output/'checkpoints').glob('[0-9][0-9][0-9]'))
    a, _ = load_inputs()
    endpoints = a['times'][a['scheduled'] & (a['times'] >= 5.)]
    assert [p.name for p in roots] == [f'{i:03d}' for i in range(len(roots))], 'checkpoint gap'
    for index, path in enumerate(roots):
        record = json.loads((path/'checkpoint.json').read_text())
        assert record['index'] == index and record['identity'] == identity, 'checkpoint source/input mismatch'
        for name, digest in record['hashes'].items():
            assert sha256(path/name) == digest, f'checkpoint changed: {path/name}'
        assert record['completed'] and record['time'] == float(endpoints[index]), 'checkpoint endpoint mismatch'
    return roots


def profile_baseline(a, forward):
    """One chronological replay, same posteriors, with per-scan latency timing."""
    rows = []
    cache = PreparedProgramCache()
    previous = 0
    for node in np.flatnonzero(a['scheduled']):
        begin = time.perf_counter()
        selected = slice(previous, node+1)
        state = forward.at(float(a['times'][previous]))
        mask = a['mask'][selected].copy()
        mask[0] = False
        bound = prepare_slam_window(state, a['times'][selected], None,
            np.zeros((node-previous, 4, 7)), a['continuous_input_noise_spectral_density'][previous:node],
            a['measurements'][selected], a['ids'][selected], a['measurement_covariance'], mask,
            cache=cache, command_stages=a['command_stages'][previous:node])
        program, compilation = bound.program()
        result = checked_evaluation(program, np.zeros(14))
        jax.block_until_ready(result)
        elapsed = time.perf_counter()-begin
        for actual, expected in zip(result.final_state, forward.at(float(a['times'][node]))):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)
        rows.append(dict(time=float(a['times'][node]), update_seconds=elapsed, program=compilation))
        previous = node
    return dict(rows=rows, programs=cache.diagnostics(),
                scope='prepared chronological scan updates; loading, checkpoint I/O and independent validation excluded')


def run(output=ROOT, *, resume=False):
    session_start = time.perf_counter()
    gate, tests = require_gate(output)
    identity = execution_identity()
    identity_path = output/'execution_identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, 'execution source/input mismatch'
    else:
        write_json(identity_path, identity)
    (output/'checkpoints').mkdir(exist_ok=True)
    completed = completed_checkpoints(output, identity)
    if len(completed) == 151:
        return  # Reporting a completed run never refits it.
    if completed and not resume:
        raise RuntimeError('Completed fits preserved. Use --resume to continue without rerunning them.')
    if list((output/'checkpoints').glob('*.pending')) or (output/'failure.json').exists():
        raise RuntimeError('An incomplete checkpoint or numerical failure is preserved; no silent retry.')
    a, settings = load_inputs()
    begin = time.perf_counter()
    forward = build_forward(a, settings)
    forward_seconds = time.perf_counter()-begin
    saved = load_npz(output/'forward.npz')
    for name, value in forward.result.states._asdict().items():
        np.testing.assert_array_equal(value, saved[name])
    if not (output/'baseline_profile.json').exists():
        write_json(output/'baseline_profile.json', profile_baseline(a, forward))
    ends = a['times'][a['scheduled'] & (a['times'] >= 5.)]
    assert len(ends) == 151
    previous_coefficients = None
    if completed:
        previous_coefficients = np.asarray(json.loads((completed[-1]/'fit.json').read_text())['coefficients'])
    cache = PreparedProgramCache()
    session = dict(resumed=resume, skipped_completed_fits=len(completed),
        forward_seconds_including_compilation_and_checks=forward_seconds,
        gate_tests=tests, identity=identity,
        environment=dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
                         scipy=scipy.__version__, platform=platform.platform(), precision='float64'))
    sessions = json.loads((output/'sessions.json').read_text()) if (output/'sessions.json').exists() else []
    sessions.append(session)
    write_json(output/'sessions.json', sessions)
    endpoint_basis = UniformBasis(3, 4).evaluate(5., 5.)
    for index in range(len(completed), 151):
        end = float(ends[index])
        if index:
            delta = end-float(ends[index-1])
        else:
            delta = 0.
        start = time.perf_counter()
        window = forward.window(end, 5.)
        evaluate = prepared_window(forward, window, cache)
        coefficients, clipping = initial_guess(previous_coefficients, delta)
        preparation_seconds = time.perf_counter()-start
        write_json(output/'active_fit.json', dict(index=index, time=end, identity=identity,
                                                  completed=False, initial=coefficients.tolist()))
        fit = optimize_coefficients(evaluate, coefficients)
        if fit['invalid_trials'] or fit['coefficients'] is None:
            write_json(output/'failure.json', dict(index=index, time=end, fit=fit, identity=identity))
            raise InvalidCandidateError(f'Fit {index} at {end}: {fit["status"]}; no retry or tuning')
        replay_begin = time.perf_counter()
        result = checked_evaluation(evaluate.program()[0], np.asarray(fit['coefficients']))
        jax.block_until_ready(result)
        replay_seconds = time.perf_counter()-replay_begin
        update_seconds = time.perf_counter()-start
        covariance = covariance_summary(result.states)
        # Prepare the complete checkpoint before one atomic directory rename.
        pending = output/'checkpoints'/f'{index:03d}.pending'
        pending.mkdir()
        write_json(pending/'fit.json', fit)
        save_replay(pending/'replay.npz', result, window, np.asarray(fit['coefficients']))
        current = np.asarray(fit['coefficients']).reshape(2, 7)@endpoint_basis
        record = dict(index=index, time=end, start=window.start, completed=True, identity=identity,
            coefficients=fit['coefficients'], current_disturbance=current.tolist(),
            objective=fit['objective_final'], success=fit['success'], status=fit['status'],
            projected_gradient_inf=fit['projected_gradient_inf'],
            projected_gradient_converged=fit['projected_gradient_inf'] <= DEFAULT_OPTIONS['gtol'],
            iterations=fit['iterations'], function_evaluations=fit['function_evaluations'],
            gradient_evaluations=fit['gradient_evaluations'], clipping=clipping,
            preparation_seconds=preparation_seconds, terminal_replay_seconds=replay_seconds,
            total_update_seconds=update_seconds, covariance=covariance,
            supplied_observations=int(window.mask.sum()), consumed_observations=int(result.valid_count),
            births=int(result.initialization_count), corrections=int(result.correction_count),
            terminal_births=int(np.asarray(result.initialization_mask)[-1].sum()),
            terminal_corrections=int(np.asarray(result.valid_mask)[-1].sum()),
            hashes={name: sha256(pending/name) for name in ('fit.json', 'replay.npz')})
        write_json(pending/'checkpoint.json', record)
        pending.rename(output/'checkpoints'/f'{index:03d}')
        write_json(output/'progress.json', dict(completed_fits=index+1, total_fits=151,
                                               last_time=end, identity=identity))
        write_json(output/'program_cache.json', cache.diagnostics())
        print(json.dumps({k: record[k] for k in ('index', 'time', 'success', 'status', 'objective',
             'projected_gradient_inf', 'iterations', 'function_evaluations', 'total_update_seconds')}), flush=True)
        previous_coefficients = np.asarray(fit['coefficients'])
    assert len(completed_checkpoints(output, identity)) == 151
    assert input_hashes() == identity['input_sha256']
    sessions[-1]['session_wall_seconds_including_checkpoint_and_validation_overhead'] = time.perf_counter()-session_start
    write_json(output/'sessions.json', sessions)
    write_json(output/'run.json', dict(completed=True, fits=151, methods=['baseline_b', 'mhe_c'],
                                      identity=identity, gate_sha256=sha256(output/'preoptimization_validation.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    if not args.report_only:
        run(args.output, resume=args.resume)
    from benchmarks.rectangular_stage2_report import report
    report(args.output)


if __name__ == '__main__':
    main()
