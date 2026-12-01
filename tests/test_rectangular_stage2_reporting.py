"""Saved Stage 2 accuracy, checkpoint safety and deterministic reporting."""

import json
from pathlib import Path
import shutil
from unittest.mock import patch

import jax
import numpy as np
import pytest

from benchmarks.rectangular_alternative_a import load_npz
from benchmarks.rectangular_stage2 import completed_checkpoints, execution_identity, run
from benchmarks.rectangular_stage2_report import report
from benchmarks.rectangular_stage2_validation import (INPUTS, ROOT, build_forward, load_inputs,
    prepared_window, sha256)
from estimation.coefficient_optimization import gradient_norms
from estimation.prepared_slam import PreparedProgramCache


@pytest.fixture(scope='module', autouse=True)
def precision():
    with jax.experimental.enable_x64():
        yield


def partial_copy(tmp_path, count=3):
    for name in ('preoptimization_validation.json', 'preoptimization_pytest.xml', 'forward.npz',
                 'baseline_profile.json', 'execution_identity.json'):
        shutil.copy2(ROOT/name, tmp_path/name)
    (tmp_path/'checkpoints').mkdir()
    for index in range(count):
        shutil.copytree(ROOT/'checkpoints'/f'{index:03d}', tmp_path/'checkpoints'/f'{index:03d}')
    return tmp_path


def test_completed_execution_never_calls_an_optimizer():
    before = {p: sha256(p) for p in (ROOT/'checkpoints').rglob('*') if p.is_file()}
    with patch('benchmarks.rectangular_stage2.optimize_coefficients', side_effect=AssertionError('no refits')):
        run(ROOT)
    assert before == {p: sha256(p) for p in before}


def test_resume_skips_completed_fits_and_preserves_projected_start(tmp_path):
    output = partial_copy(tmp_path)
    before = {p: sha256(p) for p in (output/'checkpoints').rglob('*') if p.is_file()}
    from estimation.moving_horizon import initial_guess
    previous = json.loads((output/'checkpoints/002/fit.json').read_text())['coefficients']
    a, _ = load_inputs()
    endpoints = a['times'][a['scheduled'] & (a['times'] >= 5.)]
    expected, _ = initial_guess(np.asarray(previous), float(endpoints[3]-endpoints[2]))
    def halt_before_solve(evaluator, initial):
        np.testing.assert_array_equal(initial, expected)
        assert json.loads((output/'active_fit.json').read_text())['index'] == 3
        raise InterruptedError('intentional pre-solve checkpoint-resume test')
    with pytest.raises(RuntimeError, match='--resume'):
        run(output)
    with patch('benchmarks.rectangular_stage2.optimize_coefficients', side_effect=halt_before_solve):
        with pytest.raises(InterruptedError, match='intentional pre-solve'):
            run(output, resume=True)
    assert before == {p: sha256(p) for p in before}


def test_checkpoint_identity_hash_and_contiguous_prefix_are_required(tmp_path):
    output = partial_copy(tmp_path)
    identity = execution_identity()
    assert len(completed_checkpoints(output, identity)) == 3
    altered = dict(identity, source_revision='different-source')
    with pytest.raises(AssertionError, match='mismatch'):
        completed_checkpoints(output, altered)
    fit_path = output/'checkpoints/001/fit.json'
    content = fit_path.read_text()
    fit_path.write_text(content+' ')
    with pytest.raises(AssertionError, match='checkpoint changed'):
        completed_checkpoints(output, identity)
    fit_path.write_text(content)
    (output/'checkpoints/001').rename(output/'checkpoints/not-a-completed-fit')
    with pytest.raises(AssertionError, match='gap'):
        completed_checkpoints(output, identity)


def test_saved_accuracy_metrics_recompute_independently_at_matching_timestamps():
    a, d, f = (load_npz(p) for p in (ROOT/'plot_data.npz', INPUTS/'dataset.npz', ROOT/'forward.npz'))
    metrics = json.loads((ROOT/'summary.json').read_text())
    squared = {method: dict(position=[], heading=[], landmarks=[], linear=[], angular=[]) for method in ('baseline', 'mhe')}
    counts = []
    for index, time in enumerate(a['times']):
        node = int(np.flatnonzero(d['times'] == time)[0])
        replay = load_npz(ROOT/'checkpoints'/f'{index:03d}'/'replay.npz')
        np.testing.assert_array_equal(a['mhe_x'][index], replay['x'][-1])
        np.testing.assert_array_equal(a['mhe_covariance'][index], replay['covariance'][-1])
        np.testing.assert_array_equal(a['baseline_x'][index], f['x'][node])
        coeff = replay['coefficients'].reshape(2, 7)
        current = (coeff[:, 4]+4*coeff[:, 5]+coeff[:, 6])/6
        np.testing.assert_allclose(a['current_disturbance'][index], current, rtol=0, atol=1e-15)
        true = d['truth'][node]
        count = 0
        for method in squared:
            x, active, ids = (a[method+'_'+key][index] for key in ('x', 'active', 'truth_ids'))
            error = x[:3]-true
            squared[method]['position'].append(error[0]**2+error[1]**2)
            angle = np.arctan2(np.sin(error[2]), np.cos(error[2]))
            squared[method]['heading'].append(angle**2)
            for slot, present in enumerate(active):
                if present:
                    delta = x[3+2*slot:5+2*slot]-d['landmark_map'][ids[slot]]
                    squared[method]['landmarks'].append(sum(v*v for v in delta))
            estimate = np.zeros(2) if method == 'baseline' else current
            squared[method]['linear'].append((estimate[0]-.45)**2)
            squared[method]['angular'].append((estimate[1]+.005)**2)
        counts.append(int(a['mhe_active'][index].sum()))
    names = dict(position='position_rmse_native', heading='heading_rmse_rad', landmarks='matched_landmark_rmse_native',
                 linear='current_linear_disturbance_rmse', angular='current_angular_disturbance_rmse')
    for method, measures in squared.items():
        for measure, values in measures.items():
            expected = np.sqrt(np.mean(values))
            np.testing.assert_allclose(metrics[method][names[measure]], expected, rtol=1e-12, atol=1e-12)
    assert metrics['matched_map']['coverage'] == sum(counts)/(8*151)


def test_saved_objective_gradient_and_convergence_diagnostics_at_representative_fits():
    a, settings = load_inputs()
    forward = build_forward(a, settings)
    cache = PreparedProgramCache()
    for index in (0, 75, 150):
        root = ROOT/'checkpoints'/f'{index:03d}'
        fit = json.loads((root/'fit.json').read_text())
        checkpoint = json.loads((root/'checkpoint.json').read_text())
        bound = prepared_window(forward, forward.window(checkpoint['time'], 5.), cache)
        coefficients = np.asarray(fit['coefficients'])
        value, gradient = bound.program('value_gradient')[0](coefficients)
        np.testing.assert_allclose(value, fit['objective_final'], rtol=1e-12, atol=1e-12)
        norms = gradient_norms(coefficients, gradient, fit['bounds'])
        for name, expected in norms.items():
            np.testing.assert_allclose(fit[name], expected, rtol=1e-10, atol=1e-10)
        assert checkpoint['projected_gradient_converged'] == (norms['projected_gradient_inf'] <= 1e-6)
        assert fit['iterations'] == len(fit['history'])-1
        assert fit['function_evaluations'] == sum(h['phase'] == 'optimization' for h in fit['evaluation_history'])


def test_reporting_is_deterministic_and_never_invokes_estimation():
    def hashes():
        names = ['report.md', 'summary.json', 'validation.json', 'plot_data.npz']
        names += [p.name for p in ROOT.glob('*.png')]+[p.name for p in ROOT.glob('*.pdf')]
        return {name: sha256(ROOT/name) for name in names}
    with patch('benchmarks.rectangular_stage2.optimize_coefficients', side_effect=AssertionError('no optimization')):
        report(ROOT)
        first = hashes()
        report(ROOT)
    assert hashes() == first
    for path in ROOT.glob('*.pdf'):
        content = path.read_bytes()
        assert content.startswith(b'%PDF-') and b'/Subtype /Image' not in content
