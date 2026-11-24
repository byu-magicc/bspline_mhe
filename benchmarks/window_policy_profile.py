"""Synchronized saved-window profiling; never changes the production path."""

import argparse
import json
import platform
from pathlib import Path
import time
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from benchmarks.stage5c_cache import ProgramCache, CachedBridge, optimize_cached
from benchmarks.stage5c_feasibility import load_window
from estimation.coefficient_optimization import CheckedScipyObjective, optimize_coefficients
from estimation.fixed_window_objective import checked_evaluation
from estimation.slam import filter_slam, SlamState
from estimation.slam_window_objective import _state_flags


ROOT = Path('artifacts/window_policies')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def timed(fn):
    start = time.perf_counter()
    value = fn()
    jax.block_until_ready(value)
    return value, time.perf_counter()-start


def samples(fn, count=5):
    return [timed(fn)[1] for _ in range(count)]


def preparation_profile():
    """Post-run attribution using saved states, with no coefficient fitting."""
    from types import SimpleNamespace
    from estimation.moving_horizon import ReplayData
    from estimation.window_policies import (SplineDomain, evaluator_for,
        interval_window, prediction_extension)
    with np.load(ROOT/'constant/dataset.npz') as saved:d={k:saved[k] for k in saved.files}
    cfg=json.loads((ROOT/'constant/configuration.json').read_text())['configuration']
    forward=SimpleNamespace(data=ReplayData(d['times'],d['measurements'],d['ids'],
        d['measurement_covariance'],d['mask'],d['scheduled']),
        command=lambda t:jnp.asarray(cfg['command_v_omega']),
        Qc=jnp.asarray(cfg['continuous_input_noise_spectral_density_Qc']))
    rows=[]
    for policy in ('knot_time','reserved_interval'):
        folder=ROOT/'constant'/policy
        with np.load(folder/'causal.npz') as saved:
            state=SlamState(*(jnp.asarray(saved[k][0]) for k in SlamState._fields))
        row=json.loads((folder/'results.json').read_text())['solves'][0]
        domain=SplineDomain(row['start']);c=np.asarray(row['full_coefficients'])
        if policy=='knot_time':domain,c=prediction_extension(domain,c)
        cache=ProgramCache()
        for repeat in range(6):
            begin=time.perf_counter();window=interval_window(forward,state,5.,5.1,domain)
            window_seconds=time.perf_counter()-begin
            begin=time.perf_counter();evaluate=evaluator_for(forward,window)
            factory_seconds=time.perf_counter()-begin
            # Measure the adapter's actual string-key construction, not just its
            # reported trace/lower/compile subcategories. No algorithm is changed.
            strings=[];original=jax.core.Jaxpr.__str__;depth=0
            def timed_string(graph):
                nonlocal depth
                depth+=1
                begin=time.perf_counter();value=original(graph)
                depth-=1
                if depth==0:strings.append(dict(seconds=time.perf_counter()-begin,characters=len(value)))
                return value
            with patch.object(jax.core.Jaxpr,'__str__',timed_string):
                begin=time.perf_counter();entry,data,prep,key=cache.prepare(evaluate,c)
                cache_seconds=time.perf_counter()-begin
            _,execution=timed(lambda:checked_evaluation(lambda z:entry['compiled_evaluate'](z,data),c))
            rows.append(dict(policy=policy,repeat=repeat,cold=repeat==0,
                window_seconds=window_seconds,objective_factory_seconds=factory_seconds,
                cache_prepare_total_seconds=cache_seconds,reported_cache_preparation=prep,
                jaxpr_string_calls=strings,checked_execution_seconds=execution,
                dimensions=dict(times=list(window.times.shape),basis=list(window.basis.shape))))
    write_json(ROOT/'preparation_profile.json',dict(records=rows,
        interpretation='Separate post-run isolated remeasurement on saved constant-case first between-solve update; no fits rerun.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--hardware', required=True, help='CPU model from read-only system query')
    parser.add_argument('--preparation-only',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    jax.config.update('jax_enable_x64', True)
    if args.preparation_only:
        preparation_profile()
        return
    evaluator, w = load_window('forward_smooth', 0)
    c = np.zeros(14)
    env = dict(python=platform.python_version(), jax=jax.__version__, numpy=np.__version__,
               scipy=scipy.__version__, platform=platform.platform(), devices=str(jax.devices()),
               hardware=args.hardware,
               precision='float64', dimensions={k:list(w[k].shape) for k in ('times','basis','measurements','mask')},
               coefficients=14, state_dimension=len(w['arrival_x']))
    record = {'environment':env, 'saved_window':'milestone5b/forward_smooth/window_000.npz'}
    # Separate tracing, lowering and compilation on the unchanged production evaluator.
    compiled = {}
    for name, fn in [('evaluation',evaluator), ('value_gradient',jax.value_and_grad(lambda z:evaluator(z).innovation_quadratic))]:
        wrapped = jax.jit(fn)
        start = time.perf_counter(); traced = wrapped.trace(c)
        trace = time.perf_counter()-start
        start = time.perf_counter(); lowered = traced.lower()
        lower = time.perf_counter()-start
        start = time.perf_counter(); executable = lowered.compile()
        compile_time = time.perf_counter()-start
        compiled[name] = executable
        record[name] = dict(trace_seconds=trace, lower_seconds=lower, compile_seconds=compile_time,
                            cold_execution_seconds=timed(lambda:executable(c))[1],
                            warm_execution_seconds=samples(lambda:executable(c)))
    bridge, bridge_time = timed(lambda:CheckedScipyObjective(evaluator, lambda z:z, c))
    _, ref_time = timed(lambda:bridge.reference_check(c))
    record['production_bridge'] = dict(construction_seconds=bridge_time, reference_check_seconds=ref_time,
        internal=bridge.timings, checked_objective_seconds=samples(lambda:bridge.check(c,'profile')),
        checked_pair_seconds=samples(lambda:bridge(c,'profile')), calls=bridge.evaluation_history)
    cache = ProgramCache()
    entry, constants, cold, key = cache.prepare(evaluator,c)
    _, _, reuse, _ = cache.prepare(evaluator,c)
    expected = compiled['evaluation'](c)
    actual = entry['compiled_evaluate'](c,constants)
    for a,b in zip(jax.tree_util.tree_leaves(expected),jax.tree_util.tree_leaves(actual)):
        np.testing.assert_array_equal(a,b)
    for a,b in zip(compiled['value_gradient'](c),entry['compiled_pair'](c,constants)):
        np.testing.assert_array_equal(a,b)
    record['cache'] = dict(cold=cold, reuse=reuse, full_result_and_gradient_bitwise_equal=True)
    cfg=json.loads(Path('artifacts/milestone5b/forward_smooth/results.json').read_text())['configuration']
    arrival=SlamState(*(w['arrival_'+k] for k in SlamState._fields))
    raw=jax.jit(lambda z:filter_slam(arrival,w['times'],lambda t:jnp.asarray(cfg['command_v_omega']),
        w['basis'],z,cfg['continuous_input_noise_spectral_density_Qc'],w['measurements'],w['ids'],
        cfg['measurement_covariance'],w['mask']))
    raw(c).states.x.block_until_ready()
    flags=jax.jit(jax.vmap(lambda state:_state_flags(state,1e-10)))
    flags(actual.states).block_until_ready()
    eig=jax.jit(jnp.linalg.eigvalsh)
    eig(actual.states.covariance).block_until_ready()
    record['diagnostic_microbenchmarks'] = dict(
        unchecked_filter_seconds=samples(lambda:raw(c)),
        batch_state_flags_seconds=samples(lambda:flags(actual.states)),
        batch_covariance_eigenvalues_seconds=samples(lambda:eig(actual.states.covariance)),
        interpretation='Overlapping diagnostic workloads, not additive components; unchecked filter is never used for optimization.')
    print(json.dumps({'phase':'profile_solve','status':'starting'}),flush=True)
    checks=[]
    original_check=CheckedScipyObjective.check
    def tracked_check(self,x,phase):
        start=time.perf_counter()
        result=original_check(self,x,phase)
        jax.block_until_ready(result)
        checks.append(dict(phase=phase,seconds=time.perf_counter()-start))
        return result
    with patch.object(CheckedScipyObjective,'check',tracked_check):
        fit, solve_seconds = timed(lambda:optimize_cached(cache,evaluator,c))
    record['cached_solve'] = dict(wall_seconds=solve_seconds,optimization=fit,checks=checks.copy())
    # Full reference solve validates the cache adapter, including solver trajectory.
    checks.clear()
    with patch.object(CheckedScipyObjective,'check',tracked_check):
        reference, reference_seconds = timed(lambda:optimize_coefficients(evaluator,c))
    np.testing.assert_array_equal(fit['coefficients'], reference['coefficients'])
    assert fit['objective_final']==reference['objective_final']
    record['production_solve'] = dict(wall_seconds=reference_seconds,optimization=reference,checks=checks.copy())
    record['cache']['complete_solve_bitwise_equal']=True
    record['final_replay_seconds']=samples(lambda:checked_evaluation(lambda z:entry['compiled_evaluate'](z,constants),np.asarray(fit['coefficients'])))
    record['cost_estimate'] = dict(duration_seconds=8.75, reference_solves_per_case=38,
        knot_solves_per_case=4, reserved_solves_per_case=4, scenarios=2, total_solves=92,
        estimated_seconds=92*solve_seconds,
        interpretation='One representative cold cached solve times 92; shorter reserved windows and warm starts may reduce cost; iteration counts may increase it.')
    write_json(args.output/'profile.json',record)
    print(json.dumps({'profile_complete':True,'solve_seconds':solve_seconds,'estimated_seconds':92*solve_seconds}),flush=True)


if __name__=='__main__':
    main()
