"""Bounded saved-input equivalence and preparation benchmark (three full fits)."""

import argparse
import importlib.util
import json
import platform
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from benchmarks.stage5c_cache import ProgramCache, optimize_cached
from estimation.coefficient_optimization import CheckedScipyObjective, optimize_coefficients
from estimation.fixed_window_objective import checked_evaluation
from estimation.moving_horizon import ReplayData
from estimation.prepared_slam import PreparedProgramCache, PreparedSlamWindow, prepare_slam_window
from estimation.slam import SlamState
from estimation.window_policies import (SplineDomain, interval_window, prediction_extension,
    fitted_parameters, repeated_future)


ROOT=Path('artifacts/preparation_reuse')
SAVED=Path('artifacts/window_policies')


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def reference_module(name):
    spec=importlib.util.spec_from_file_location('preparation_reference_'+name,ROOT/'reference'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def load_npz(path):
    with np.load(path) as saved:return {k:saved[k] for k in saved.files}


def full_inputs(kind='smooth',policy='existing',index=0):
    w=load_npz(SAVED/kind/policy/f'replay_{index:03d}.npz')
    cfg=json.loads((SAVED/kind/'configuration.json').read_text())['configuration']
    return dict(arrival=SlamState(*(w['arrival_'+k] for k in SlamState._fields)),
        times=w['times'],command=lambda t:jnp.asarray(cfg['command_v_omega']),basis_stages=w['basis'],
        Qc=cfg['continuous_input_noise_spectral_density_Qc'],measurements=w['measurements'],
        truth_ids=w['ids'],Sigma=cfg['measurement_covariance'],mask=w['mask'])


def short_input_factory(kind='constant',policy='knot_time',index=0):
    d=load_npz(SAVED/kind/'dataset.npz');a=load_npz(SAVED/kind/policy/'causal.npz')
    cfg=json.loads((SAVED/kind/'configuration.json').read_text())['configuration']
    solves=json.loads((SAVED/kind/policy/'results.json').read_text())['solves']
    t=float(a['times'][index]);end=float(a['times'][index+1])
    row=max((s for s in solves if s['time']<=t),key=lambda s:s['time'])
    c=np.asarray(row['full_coefficients']);domain=SplineDomain(row['start'])
    if policy=='knot_time':domain,c=prediction_extension(domain,c)
    forward=SimpleNamespace(data=ReplayData(d['times'],d['measurements'],d['ids'],d['measurement_covariance'],d['mask'],d['scheduled']))
    state=SlamState(*(a[k][index] for k in SlamState._fields))
    def make():
        w=interval_window(forward,state,t,end,domain)
        return dict(arrival=w.arrival,times=w.times,command=lambda t:jnp.asarray(cfg['command_v_omega']),
            basis_stages=w.basis,Qc=cfg['continuous_input_noise_spectral_density_Qc'],
            measurements=w.measurements,truth_ids=w.ids,Sigma=cfg['measurement_covariance'],mask=w.mask,
            coefficient_count=len(c))
    return make,c


def short_inputs(kind='constant',policy='knot_time',index=0):
    make,c=short_input_factory(kind,policy,index)
    return make(),c


def compare_trees(reference,actual):
    a,b=jax.tree_util.tree_leaves(reference),jax.tree_util.tree_leaves(actual)
    assert len(a)==len(b)
    maximum=0.;bitwise=True
    for x,y in zip(a,b):
        x,y=np.asarray(x),np.asarray(y)
        bitwise &= np.array_equal(x,y,equal_nan=True)
        if np.issubdtype(x.dtype,np.inexact):
            np.testing.assert_allclose(x,y,rtol=2e-12,atol=2e-12,equal_nan=True)
            maximum=max(maximum,float(np.max(np.abs(x-y),initial=0.)))
        else:np.testing.assert_array_equal(x,y)
    return dict(bitwise_equal=bool(bitwise),max_absolute_difference=maximum)


def timed(fn):
    start=time.perf_counter();value=fn()
    jax.block_until_ready(value.data if isinstance(value,PreparedSlamWindow) else value)
    return value,time.perf_counter()-start


def time_samples(fn,n=5):
    return [timed(fn)[1] for _ in range(n)]


def warm_solve_only(warm=True):
    """One repeat of the same saved solve, with explicit cold/warm conditioning."""
    jax.config.update('jax_enable_x64',True)
    cache=PreparedProgramCache();z=np.zeros(14)
    prepared,factory=timed(lambda:prepare_slam_window(**full_inputs(),cache=cache))
    prewarm_compile=prewarm_execution=0.
    if warm:
        bridge,prewarm_compile=timed(lambda:CheckedScipyObjective(prepared,lambda x:x,z,mapping_kind='identity'))
        _,prewarm_execution=timed(lambda:bridge.reference_check(z))
    counts=cache.diagnostics()['programs']
    fit,wall=timed(lambda:optimize_coefficients(prepared,z))
    if warm:assert cache.diagnostics()['programs']==counts
    fits=json.loads((ROOT/'fits.json').read_text())
    expected=fits['preserved_production']['optimization']
    for key in ('coefficients','objective_final','status','message','iterations','function_evaluations','gradient_evaluations'):
        assert fit[key]==expected[key],key
    assert len(fit['evaluation_history'])==len(expected['evaluation_history'])
    for a,b in zip(fit['evaluation_history'],expected['evaluation_history']):
        assert a['phase']==b['phase'] and a['parameters']==b['parameters'] and a['objective']==b['objective']
    label='prepared_warm' if warm else 'prepared_cold'
    fits[label]=dict(wall_seconds=wall,optimization=fit,checks=[],factory_seconds=factory,
        prewarm_compile_seconds_excluded=prewarm_compile,prewarm_execution_seconds_excluded=prewarm_execution,
        no_new_tracing_or_compilation=warm,prewarm_cache=cache.diagnostics())
    write_json(ROOT/'fits.json',fits)
    result=json.loads((ROOT/'equivalence.json').read_text())
    result['full_optimization'][label]=dict(coefficients_objective_termination_and_trial_history_bitwise_equal=True)
    write_json(ROOT/'equivalence.json',result)
    print(json.dumps({label+'_seconds':wall,'bitwise_full_solve_equivalence':True}),flush=True)


def filter_updates_only():
    """Direct before/after complete filtering updates, no optimizations."""
    jax.config.update('jax_enable_x64',True)
    old=reference_module('slam_window_objective')
    previous=ProgramCache();cache=PreparedProgramCache();records=[]
    for kind in ('constant','smooth'):
        make,c=short_input_factory(kind)
        for path in ('prior_adapter','prepared'):
            for repeat in range(6):
                start=time.perf_counter()
                inputs=make()  # include window buffers and C++ stage basis work
                if path=='prior_adapter':
                    evaluator=old.make_slam_window_objective(**inputs)
                    entry,data,preparation,_=previous.prepare(evaluator,c)
                    result=checked_evaluation(lambda z:entry['compiled_evaluate'](z,data),c)
                else:
                    evaluator=prepare_slam_window(**inputs,cache=cache)
                    fn,preparation=evaluator.program(initial=c)
                    result=checked_evaluation(fn,c)
                jax.block_until_ready(result)
                wall=time.perf_counter()-start
                records.append(dict(case=kind,path=path,repeat=repeat,wall_seconds=wall,
                    preparation=preparation,observations=int(result.requested_count)))
                if path=='prior_adapter':reference=result
                else:compare_trees(reference,result)
    assert cache.counts['value_gradient']['traces']==cache.counts['reference']['traces']==0
    write_json(ROOT/'filter_updates.json',dict(records=records,cache=cache.diagnostics(),
        all_replays_bitwise_equal=True))
    print(json.dumps({'filter_updates_complete':True,'no_gradient_programs':True}),flush=True)


def run(windows_only=False):
    jax.config.update('jax_enable_x64',True)
    old=reference_module('slam_window_objective');oldopt=reference_module('coefficient_optimization')
    cache=PreparedProgramCache();legacy_cache=ProgramCache();rows=[]
    cases=[('full_0',full_inputs(index=0),'identity',np.zeros(14)),
           ('full_1',full_inputs(index=1),'identity',np.linspace(-.01,.02,14)),
           ('full_2',full_inputs(kind='constant',index=10),'identity',np.zeros(14)),
           ('reserved_non_scan',full_inputs(policy='reserved_interval',index=1),'reserved',np.linspace(-.01,.02,12))]
    for name,kind in [('empty_scan','constant'),('observed_scan','smooth')]:
        inputs,c=short_inputs(kind)
        cases.append((name,inputs,'identity',c))
    for name,inputs,mapping,z in cases:
        start=time.perf_counter();reference=old.make_slam_window_objective(**inputs)
        old_factory=time.perf_counter()-start
        if mapping=='reserved':
            full=reference;reference=lambda z:full(repeated_future(z))
        begin=time.perf_counter();entry,constants,legacy_prep,_=legacy_cache.prepare(reference,z)
        legacy_prep_wall=time.perf_counter()-begin
        old_result,old_first=timed(lambda:checked_evaluation(lambda z:entry['compiled_evaluate'](z,constants),z))
        new,new_factory=timed(lambda:prepare_slam_window(**inputs,parameterization=mapping,cache=cache))
        fn,preparation=new.program('evaluation',z)
        result,first=timed(lambda:checked_evaluation(fn,z))
        equivalence=compare_trees(old_result,result)
        if not name.endswith('scan') or name=='reserved_non_scan':
            pair,gradient_preparation=new.program('value_gradient',z)
            v,g=pair(z);rv,rg=entry['compiled_pair'](z,constants)
            np.testing.assert_allclose(g,rg,rtol=1e-10,atol=1e-10)
            equivalence.update(gradient_bitwise_equal=bool(np.array_equal(g,rg)),
                gradient_max_absolute_difference=float(np.max(np.abs(np.asarray(g)-rg))))
            gradient_times=time_samples(lambda:pair(z))
        else:gradient_preparation=None;gradient_times=None
        warm=[]
        for _ in range(5):
            begin=time.perf_counter();bound=prepare_slam_window(**inputs,parameterization=mapping,cache=cache)
            program,event=bound.program('evaluation',z)
            checked_evaluation_result=checked_evaluation(program,z)
            jax.block_until_ready(checked_evaluation_result)
            warm.append(time.perf_counter()-begin)
        # Isolate cache lookup, checked execution, and complete single-update wall.
        lookup=time_samples(lambda:new.program('evaluation',z))
        checked=time_samples(lambda:checked_evaluation(fn,z))
        legacy_lookup=time_samples(lambda:legacy_cache.prepare(reference,z),3)
        row=dict(name=name,requested_observations=int(result.requested_count),births=int(result.initialization_count),
            equivalence=equivalence,legacy_factory_seconds=old_factory,prepared_factory_seconds=new_factory,
            legacy_prepare_seconds=legacy_prep_wall,legacy_prepare_details=legacy_prep,
            prepared_program=preparation,legacy_first_execution_seconds=old_first,first_execution_seconds=first,
            prepared_gradient=gradient_preparation,gradient_execution_seconds=gradient_times,
            warm_complete_update_seconds=warm,warm_cache_lookup_seconds=lookup,
            warm_checked_execution_seconds=checked,legacy_warm_prepare_seconds=legacy_lookup)
        rows.append(row);write_json(ROOT/'windows.json',dict(windows=rows,cache=cache.diagnostics()))
        print(json.dumps({'window':name,'equivalence':equivalence,'warm_update_median':float(np.median(warm))}),flush=True)
    if windows_only:return
    # Exactly one representative optimization repeated on three implementations.
    inputs=full_inputs();reference=old.make_slam_window_objective(**inputs);z=np.zeros(14)
    fits={};phases={}
    def profile_fit(label,call):
        checks=[];original=CheckedScipyObjective.check
        # Legacy production uses the preserved class, the other paths inherit
        # or invoke the current checked boundary. Instrument both without edits.
        classes=[CheckedScipyObjective,oldopt.CheckedScipyObjective]
        originals={cls:cls.check for cls in classes}
        def wrapper(cls):
            def check(self,x,phase):
                begin=time.perf_counter();r=originals[cls](self,x,phase);jax.block_until_ready(r)
                checks.append(dict(phase=phase,seconds=time.perf_counter()-begin));return r
            return check
        with patch.object(classes[0],'check',wrapper(classes[0])),patch.object(classes[1],'check',wrapper(classes[1])):
            fit,wall=timed(call)
        fits[label]=dict(wall_seconds=wall,optimization=fit,checks=checks)
        write_json(ROOT/'fits.json',fits)
    profile_fit('preserved_production',lambda:oldopt.optimize_coefficients(reference,z))
    profile_fit('prior_adapter',lambda:optimize_cached(legacy_cache,reference,z))
    prepared=prepare_slam_window(**inputs,cache=cache)
    profile_fit('prepared',lambda:optimize_coefficients(prepared,z))
    # Measure reuse of checked-reference AD on different actual window data,
    # without running another optimization.
    before=cache.diagnostics()['programs']
    changed=prepare_slam_window(**full_inputs(index=1),cache=cache)
    bridge,construction=timed(lambda:CheckedScipyObjective(changed,lambda x:x,z,mapping_kind='identity'))
    _,execution=timed(lambda:bridge.reference_check(z))
    assert before==cache.diagnostics()['programs']
    write_json(ROOT/'reference_reuse.json',dict(construction_seconds=construction,
        checked_reference_seconds=execution,timing=bridge.timings,no_new_tracing_or_compilation=True))
    reference_fit=fits['preserved_production']['optimization']
    comparisons={}
    for label,row in fits.items():
        f=row['optimization']
        for key in ('iterations','function_evaluations','gradient_evaluations','status','message','scipy_status'):
            assert f[key]==reference_fit[key],(label,key,f[key],reference_fit[key])
        np.testing.assert_array_equal(f['coefficients'],reference_fit['coefficients'])
        assert f['objective_final']==reference_fit['objective_final']
        for a,b in zip(f['evaluation_history'],reference_fit['evaluation_history']):
            assert a['phase']==b['phase'] and a['objective']==b['objective']
            np.testing.assert_array_equal(a['parameters'],b['parameters'])
        comparisons[label]=dict(coefficients_objective_termination_and_trial_history_bitwise_equal=True)
    write_json(ROOT/'equivalence.json',dict(passed=True,full_optimization=comparisons))
    write_json(ROOT/'cache.json',cache.diagnostics())
    write_json(ROOT/'environment.json',dict(python=platform.python_version(),jax=jax.__version__,
        numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),devices=str(jax.devices()),
        hardware=json.loads((SAVED/'profile.json').read_text())['environment']['hardware'],precision='float64'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--windows-only',action='store_true')
    group.add_argument('--warm-solve-only',action='store_true')
    group.add_argument('--cold-solve-only',action='store_true')
    group.add_argument('--filter-updates-only',action='store_true')
    args=parser.parse_args()
    if args.warm_solve_only:warm_solve_only()
    elif args.cold_solve_only:warm_solve_only(False)
    elif args.filter_updates_only:filter_updates_only()
    else:run(args.windows_only)
