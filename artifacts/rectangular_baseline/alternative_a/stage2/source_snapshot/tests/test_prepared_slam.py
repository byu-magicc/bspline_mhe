"""No stale runtime data, lazy AD, preserved replay/optimizer boundaries."""

from dataclasses import replace
import ast
import inspect
import textwrap
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.preparation_reuse import full_inputs, short_inputs, reference_module, compare_trees
from estimation.coefficient_optimization import CheckedScipyObjective
from estimation.fixed_window_objective import InvalidCandidateError, checked_evaluation
from estimation.prepared_slam import (PreparedProgramCache, ProgramSettings,
    prepare_slam_window)
from estimation.slam import SlamState


@pytest.fixture(scope='module',autouse=True)
def precision():
    with jax.experimental.enable_x64():yield


@pytest.fixture(scope='module')
def old():
    return reference_module('slam_window_objective')


def test_numerical_body_was_extracted_without_equation_changes(old):
    from estimation.slam_window_objective import evaluate_slam_window
    source=ast.parse(inspect.getsource(old.make_slam_window_objective)).body[0]
    original=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='evaluate')
    current=ast.parse(inspect.getsource(evaluate_slam_window)).body[0]
    # Shared body adds only its docstring, runtime-data unpack and dimension.
    for node in ast.walk(current):
        # The rectangular adapter selects an interval Qc and validates every
        # intensity using the same checks. Normalize only these exact calls;
        # all propagation, correction and objective arithmetic stays pinned.
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='_intensity_flags':
            assert ast.unparse(node)=='_intensity_flags(Qc, covariance_tolerance)'
            node.func.id='_covariance_flags'
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='rk4_slam_step':
            node.keywords=[k for k in node.keywords if k.arg!='command_stages']
            selected=node.args[6]
            assert isinstance(selected,ast.Call) and selected.func.id=='_interval_intensity'
            assert ast.unparse(selected)=='_interval_intensity(Qc, index - 1)'
            node.args[6]=ast.Name(id='Qc',ctx=ast.Load())
    assert ast.dump(ast.Module(body=current.body[3:],type_ignores=[]))==ast.dump(ast.Module(body=original.body,type_ignores=[]))
    previous=reference_module('coefficient_optimization')
    original_trial=ast.parse(textwrap.dedent(inspect.getsource(previous.CheckedScipyObjective.__call__)))
    current_trial=ast.parse(textwrap.dedent(inspect.getsource(CheckedScipyObjective.__call__)))
    assert ast.dump(original_trial)==ast.dump(current_trial)


def test_full_replay_births_gradient_and_reusable_checked_reference(old):
    inputs=full_inputs();cache=PreparedProgramCache();z=np.linspace(-.01,.02,14)
    prepared=prepare_slam_window(**inputs,cache=cache)
    reference=old.make_slam_window_objective(**inputs)
    fn,event=prepared.program('evaluation',z)
    result=checked_evaluation(fn,z)
    assert int(result.initialization_count)>0 and int(result.correction_count)>0
    assert compare_trees(jax.jit(reference)(z),result)['bitwise_equal']
    bridge=CheckedScipyObjective(prepared,lambda x:x,z,mapping_kind='identity')
    bridge.reference_check(z)
    value,g=bridge(z)
    rv,rg=jax.jit(jax.value_and_grad(lambda x:reference(x).innovation_quadratic))(z)
    np.testing.assert_array_equal(g,rg);assert value==float(rv)
    before=cache.diagnostics()['programs']
    changed=dict(inputs);changed['measurements']=inputs['measurements'].copy()
    changed['measurements'][inputs['mask']]+=[.01,.001]
    other=prepare_slam_window(**changed,cache=cache)
    next_bridge=CheckedScipyObjective(other,lambda x:x,z,mapping_kind='identity')
    next_bridge.reference_check(z)
    assert next_bridge(z)[0]!=value
    assert cache.diagnostics()['programs']==before
    # Every repeated trial still checks and still executes the separate pair.
    with patch.object(next_bridge,'check',wraps=next_bridge.check) as check:
        next_bridge(z);next_bridge(z)
        assert check.call_count==2
    with pytest.raises(InvalidCandidateError):next_bridge(np.full(14,np.nan))
    assert next_bridge.invalid_trials[-1]['phase']=='optimization'


def test_compatible_actual_data_changes_never_retrace_or_capture_previous_data(old):
    inputs,c=short_inputs('smooth');cache=PreparedProgramCache()
    original=prepare_slam_window(**inputs,cache=cache)
    first,_=original.program(initial=c);baseline=first(c)
    variants=[]
    x=inputs['arrival'].x.copy();x[:2]+=[.02,-.01]
    variants.append(dict(inputs,arrival=inputs['arrival']._replace(x=x)))
    P=inputs['arrival'].covariance.copy()*1.05
    variants.append(dict(inputs,arrival=inputs['arrival']._replace(covariance=P)))
    y=inputs['measurements'].copy();y[inputs['mask']]+=[.03,.002]
    variants.append(dict(inputs,measurements=y))
    mask=inputs['mask'].copy();mask[:]=False
    variants.append(dict(inputs,mask=mask))
    times=inputs['times'].copy();times+=.0125
    variants.append(dict(inputs,times=times))
    B=inputs['basis_stages'].copy();B[...,0]+=.01
    variants.append(dict(inputs,basis_stages=B))
    ids=inputs['truth_ids'].copy();ids[inputs['mask']]=99
    variants.append(dict(inputs,truth_ids=ids))  # new birth, different frozen plan
    variants.append(dict(inputs,command=lambda t:jnp.array([.9,.19])))
    changed_results=[]
    for changed in variants:
        prepared=prepare_slam_window(**changed,cache=cache)
        with patch('jax.jit',side_effect=AssertionError('unexpected warm tracing')),patch('jax.make_jaxpr',side_effect=AssertionError('no JAX program keys')):
            fn,event=prepared.program(initial=c)
        assert event['program_reused'] and event['trace_seconds']==event['compile_seconds']==0.
        result=fn(c)
        assert compare_trees(jax.jit(old.make_slam_window_objective(**changed))(c),result)['bitwise_equal']
        changed_results.append(np.array_equal(np.asarray(result.final_state.x),np.asarray(baseline.final_state.x)))
    # A pure translation of absolute time can be invariant with constant inputs.
    # Time-dependent commands are exercised separately below.
    assert not any(changed_results[:4]+changed_results[5:])
    assert cache.diagnostics()['programs']['evaluation']['traces']==1
    # Holding an earlier handle still evaluates the earlier snapshot.
    assert compare_trees(baseline,first(c))['bitwise_equal']


@pytest.mark.parametrize('kind',['constant','smooth'])
def test_short_evaluation_only_never_constructs_gradient_program(old,kind):
    inputs,c=short_inputs(kind);cache=PreparedProgramCache()
    bound=prepare_slam_window(**inputs,cache=cache)
    with patch('jax.value_and_grad',side_effect=AssertionError('AD forbidden for evaluation-only')):
        fn,_=bound.program(initial=c)
        a=checked_evaluation(fn,c)
        b=checked_evaluation(fn,c)
    assert (int(a.requested_count)==0)==(kind=='constant')
    assert compare_trees(jax.jit(old.make_slam_window_objective(**inputs))(c),a)['bitwise_equal']
    assert cache.diagnostics()['programs']['value_gradient']['compilations']==0
    assert cache.diagnostics()['programs']['reference']['traces']==0


def test_reserved_mapping_non_scan_boundary_and_gradient(old):
    inputs=full_inputs(policy='reserved_interval',index=1);cache=PreparedProgramCache()
    assert inputs['times'][-1]==6.25 and not inputs['mask'][-1].any()
    z=np.linspace(-.01,.02,12)
    prepared=prepare_slam_window(**inputs,parameterization='reserved',cache=cache)
    from estimation.window_policies import repeated_future
    reference=old.make_slam_window_objective(**inputs)
    fn,_=prepared.program(initial=z);a=fn(z)
    assert compare_trees(jax.jit(lambda z:reference(repeated_future(z)))(z),a)['bitwise_equal']
    pair,_=prepared.program('value_gradient',z)
    g=pair(z)[1]
    expected=jax.jit(jax.grad(lambda z:reference(repeated_future(z)).innovation_quadratic))(z)
    np.testing.assert_array_equal(g,expected)


def test_incompatible_settings_shapes_and_bounded_lru():
    inputs,c=short_inputs();cache=PreparedProgramCache(maxsize=2)
    for minimum in (1e-8,2e-8,3e-8):
        bound=prepare_slam_window(**inputs,min_range=minimum,cache=cache)
        bound.program(initial=c)
    assert cache.diagnostics()['size']==2 and cache.evictions==1
    assert cache.counts['evaluation']['compilations']==3
    # Same settings, different data precision/shape are distinct signatures.
    bound=prepare_slam_window(**inputs,min_range=3e-8,cache=cache)
    changed=bound.data._replace(commands=bound.data.commands.astype(jnp.float32))
    cache.acquire(bound.settings,c,changed)
    assert cache.counts['evaluation']['compilations']==4
    observed,_=short_inputs('smooth',index=12)  # 6.2→6.25 off-scan, fewer steps
    other=prepare_slam_window(**observed,cache=cache);other.program(initial=c)
    assert cache.counts['evaluation']['compilations']==5
    with jax.experimental.disable_x64():
        with pytest.raises(RuntimeError,match='float64'):cache.acquire(bound.settings,c,bound.data)


def test_absolute_stage_times_and_time_varying_command(old):
    inputs,c=short_inputs('smooth');seen=[]
    def command(t):
        seen.append(float(t))
        return jnp.array([1.+.05*jnp.sin(t),.2+.01*jnp.cos(2*t)])
    bound=prepare_slam_window(**dict(inputs,command=command),cache=PreparedProgramCache())
    t=inputs['times'][:-1];dt=np.diff(inputs['times'])
    np.testing.assert_array_equal(np.asarray(seen).reshape(-1,4),np.stack((t,t+dt/2,t+dt/2,t+dt),axis=1))
    reference=old.make_slam_window_objective(**dict(inputs,command=lambda t:jnp.array([1.+.05*jnp.sin(t),.2+.01*jnp.cos(2*t)])))
    result=bound.program(initial=c)[0](c)
    compare_trees(jax.jit(reference)(c),result)


def test_invalid_data_rejection_and_input_snapshot(old):
    inputs,c=short_inputs('smooth');cache=PreparedProgramCache()
    inputs['measurements']=inputs['measurements'].copy()
    bound=prepare_slam_window(**inputs,cache=cache);fn,_=bound.program(initial=c)
    baseline=fn(c);inputs['measurements'][:]=999
    assert compare_trees(fn(c),baseline)['bitwise_equal']
    corrupted=dict(inputs);y=inputs['measurements'].copy();y[inputs['mask']]=-1
    corrupted['measurements']=y
    actual=prepare_slam_window(**corrupted,cache=cache).program(initial=c)[0]
    legacy=jax.jit(old.make_slam_window_objective(**corrupted))
    for evaluate in (actual,legacy):
        with pytest.raises(InvalidCandidateError):checked_evaluation(evaluate,c)
    compare_trees(legacy(c),actual(c))
