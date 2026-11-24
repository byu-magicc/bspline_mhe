"""Policy geometry, fixed coefficient maps and causal replay invariants."""

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from estimation.fixed_window_objective import checked_evaluation
from estimation.moving_horizon import ForwardArrivals, ReplayData, canonical_time
from estimation.slam import create_state, filter_slam, SlamState
from estimation.window_policies import (SplineDomain, evaluator_for, fitted_parameters,
    interval_window, observation_interval, policy_window, prediction_extension,
    repeated_future, schedules)
from splines.warm_start import make_warm_start_projection


@pytest.fixture(scope='module',autouse=True)
def precision():
    with jax.experimental.enable_x64():yield


@pytest.fixture(scope='module')
def forward():
    times=np.linspace(0.,.6,25)
    y=np.broadcast_to([[3.,.2],[4.,-.4]],(25,2,2)).copy()
    mask=np.zeros((25,2),bool);mask[4,0]=True;mask[8,0]=True;mask[12]=True;mask[16:25:4]=True
    scheduled=np.arange(25)%4==0;scheduled[0]=False
    data=ReplayData(times,y,np.broadcast_to([42,7],mask.shape).astype(np.int64),
        np.diag([.0025,.0003]),mask,scheduled)
    return ForwardArrivals(data,create_state([0.,0.,0.],np.diag([.0025,.0025,.001]),3),
        lambda t:jnp.array([.4,.15]),np.diag([.001,.0002]))


def test_exact_shift_retains_overlap_and_each_terminal_channel():
    rng=np.random.default_rng(7);c=rng.uniform(-.5,.5,(2,7))
    shifted=make_warm_start_projection(3,4,5.,1.25).apply(c)
    np.testing.assert_array_equal(shifted[:,:-1],c[:,1:])
    np.testing.assert_array_equal(shifted[:,-1],c[:,-1])
    old=SplineDomain(0.);new=SplineDomain(1.25)
    t=np.linspace(1.25,5.,101)
    np.testing.assert_allclose(old.basis(t)@c.T,new.basis(t)@shifted.T,atol=3e-16,rtol=1e-14)


def test_extension_preserves_fitted_curve_and_spacing_without_immediate_constant():
    domain=SplineDomain(0.);c=np.linspace(-.3,.4,14)
    extended,continued=prediction_extension(domain,c)
    assert extended.spacing==domain.spacing
    t=np.linspace(0.,5.,201)
    np.testing.assert_allclose(domain.basis(t)@c.reshape(2,7).T,
        extended.basis(t)@continued.reshape(2,8).T,atol=3e-16,rtol=1e-14)
    prediction=extended.basis([5.,5.5,6.25])@continued.reshape(2,8).T
    assert not np.allclose(prediction[0],prediction[-1])
    with pytest.raises(ValueError):extended.basis(6.25001)


def test_reserved_basis_unsupported_exactly_and_time_scaling():
    domain=SplineDomain(1.25)
    observed=domain.basis(np.linspace(1.25,5.,151))
    np.testing.assert_array_equal(observed[:,-1],0.)
    c=np.linspace(-.2,.2,14).reshape(2,7);changed=c.copy();changed[:,-1]+=[.3,-.4]
    np.testing.assert_array_equal(observed@c.T,observed@changed.T)
    assert domain.basis(5.)[-2]>0
    assert domain.basis(5.1)[-1]>0
    # t_j corresponds to s=3, never s=4.
    np.testing.assert_allclose(domain.basis(5.),SplineDomain(0.).basis(3.75),atol=0,rtol=0)


def test_reference_window_is_identical_to_existing(forward):
    old=forward.window(.5,.4);new,domain=policy_window(forward,.5,'existing',.4)
    for key in ('times','basis','measurements','ids','mask','source_indices'):
        np.testing.assert_array_equal(getattr(old,key),getattr(new,key))
    for a,b in zip(old.arrival,new.arrival):np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(new.basis,domain.basis(np.stack((new.times[:-1],
        (new.times[:-1]+new.times[1:])/2,(new.times[:-1]+new.times[1:])/2,new.times[1:]),axis=1)),atol=5e-16)
    c=np.linspace(-.01,.02,14)
    a=checked_evaluation(jax.jit(evaluator_for(forward,old)),c)
    b=checked_evaluation(jax.jit(evaluator_for(forward,new)),c)
    for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):np.testing.assert_array_equal(x,y)


@pytest.mark.parametrize('end',[.45,.4625])
def test_non_scan_and_non_grid_knot_boundaries(forward,end):
    with pytest.raises(ValueError,match='scheduled scan'):forward.window(end,.4)
    w,domain=policy_window(forward,end,'knot_time',.4)
    assert w.times[-1]==canonical_time(end,forward.data.times) and w.source_indices[-1] in (-1,18)
    np.testing.assert_array_equal(w.measurements[w.mask],forward.data.measurements[
        (forward.data.times>w.start)&(forward.data.times<=end)][
        forward.data.mask[(forward.data.times>w.start)&(forward.data.times<=end)]])
    assert not w.mask[0].any() and not w.mask[-1].any()
    assert max(np.diff(w.times))<=.025+1e-15
    np.testing.assert_allclose(w.arrival.covariance,forward.at(w.start).covariance,atol=0,rtol=0)


def test_causal_arrivals_boundary_births_and_between_solve_update(forward):
    w,domain=policy_window(forward,.5,'reserved_interval',.4)
    assert w.start==forward.data.times[8]  # birth/correction at .2 already in arrival
    assert not w.mask[0].any() and list(np.asarray(w.arrival.truth_ids)[w.arrival.active])==[42]
    assert np.linalg.norm(np.asarray(w.arrival.covariance)[:3,3:5])>0
    result=checked_evaluation(jax.jit(evaluator_for(forward,w)),np.zeros(14))
    assert int(result.initialization_count)==1
    assert np.linalg.norm(np.asarray(result.final_state.covariance)[3:5,5:7])>0
    live=interval_window(forward,result.final_state,.5,.6,domain)
    live_result=checked_evaluation(jax.jit(evaluator_for(forward,live)),np.zeros(14))
    assert int(live_result.requested_count)==2
    direct=filter_slam(result.final_state,live.times,forward.command,live.basis,np.zeros(14),forward.Qc,
        live.measurements,live.ids,forward.data.covariance,live.mask)
    for a,b in zip(live_result.final_state,direct.states):np.testing.assert_allclose(a,b[-1],atol=2e-14,rtol=0)
    np.testing.assert_array_equal(w.arrival.covariance,forward.at(w.start).covariance)
    changed=forward.data.measurements.copy();changed[forward.data.times>.2]+=[.2,.02]
    independent=ForwardArrivals(replace(forward.data,measurements=changed),
        create_state([0.,0.,0.],np.diag([.0025,.0025,.001]),3),forward.command,forward.Qc)
    for a,b in zip(forward.at(.2),independent.at(.2)):np.testing.assert_array_equal(a,b)


def test_reserved_full_objective_independence_and_reduced_gradient(forward):
    w,domain=policy_window(forward,.5,'reserved_interval',.4)
    evaluate=jax.jit(evaluator_for(forward,w))
    c=np.linspace(-.01,.02,14)
    result=checked_evaluation(evaluate,c)
    changed=c.copy();changed[[6,13]]+=[.3,-.3]
    perturbed=checked_evaluation(evaluate,changed)
    for a,b in zip(jax.tree_util.tree_leaves(result),jax.tree_util.tree_leaves(perturbed)):
        np.testing.assert_array_equal(a,b)
    z=fitted_parameters(c)
    fn=jax.jit(lambda p:evaluate(repeated_future(p)).innovation_quadratic)
    gradient=np.asarray(jax.jit(jax.grad(fn))(z))
    h=1e-5
    fd=np.array([(float(fn(z+d))-float(fn(z-d)))/(2*h) for d in np.eye(12)*h])
    np.testing.assert_allclose(gradient,fd,atol=2e-7,rtol=2e-5)
    assert np.linalg.norm(gradient[:6])>1e-5 and np.linalg.norm(gradient[6:])>1e-5
    np.testing.assert_array_equal(np.asarray(repeated_future(z)).reshape(2,7)[:,-1],z.reshape(2,6)[:,-1])


def test_schedule_first_common_horizon_and_three_shifts():
    times=np.arange(351)*.025
    data=SimpleNamespace(times=times,scheduled=(np.arange(351)%4==0)&(times>0))
    scans,knots=schedules(data)
    np.testing.assert_array_equal(knots,[5.,6.25,7.5,8.75])
    assert scans[0]==knots[0] and len(scans)==38
    assert 6.25 not in scans and 8.75 not in scans
    assert scans[-1]==pytest.approx(8.7)


def test_empty_reserved_history_keeps_all_twelve_fitted_directions(forward):
    # Preserve the arrival map, but suppress all observations after its boundary.
    changed_mask=forward.data.mask.copy();changed_mask[forward.data.times>.2]=False
    empty=SimpleNamespace(data=replace(forward.data,mask=changed_mask),degree=3,M=4,
        command=forward.command,Qc=forward.Qc,at=forward.at)
    w,domain=policy_window(empty,.5,'reserved_interval',.4)
    assert not w.mask.any()
    evaluate=evaluator_for(empty,w)
    z=np.linspace(-.02,.03,12)
    result=checked_evaluation(jax.jit(lambda p:evaluate(repeated_future(p))),z)
    assert int(result.requested_count)==0 and float(result.innovation_quadratic)==0.
    gradient=jax.jit(jax.grad(lambda p:evaluate(repeated_future(p)).innovation_quadratic))(z)
    np.testing.assert_array_equal(gradient,np.zeros(12))
    assert np.asarray(repeated_future(z)).shape==(14,)
