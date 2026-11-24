"""Bounded paired experiment, checkpointed independently of reporting."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.milestone4c import configuration
from benchmarks.window_policy_profile import ROOT, write_json
from estimation.coefficient_optimization import optimize_coefficients
from estimation.prepared_slam import PreparedProgramCache
from estimation.fixed_window_objective import InvalidCandidateError, checked_evaluation
from estimation.moving_horizon import ForwardArrivals, ReplayData, initial_guess
from estimation.slam import SlamState, create_state
from estimation.window_policies import (POLICIES, evaluator_for, fitted_parameters,
    interval_window, policy_window, prediction_extension, repeated_future, schedules,
    prepared_evaluator_for)
from simulation.moving_horizon import simulate_moving, true_disturbance
from simulation.slam_window import sensor_settings


def checked_cached(cache,evaluate,c):
    entry,constants,timing,key=cache.prepare(evaluate,c)
    result=checked_evaluation(lambda z:entry['compiled_evaluate'](z,constants),c)
    jax.block_until_ready(result)
    return result,timing


def checked_prepared(evaluate,c):
    program,timing=evaluate.program('evaluation',c)
    result=checked_evaluation(program,c)
    jax.block_until_ready(result)
    return result,timing


def save_replay(path,result,w,c):
    np.savez_compressed(path,times=w.times,mask=w.mask,ids=w.ids,basis=w.basis,measurements=w.measurements,
        source_indices=w.source_indices,coefficients=c,
        **{'arrival_'+k:np.asarray(v) for k,v in w.arrival._asdict().items()},
        **{k:np.asarray(v) for k,v in result.states._asdict().items()},
        initialization_mask=np.asarray(result.initialization_mask),
        correction_mask=np.asarray(result.valid_mask),statuses=np.asarray(result.statuses),
        innovations=np.asarray(result.innovations),innovation_covariances=np.asarray(result.innovation_covariances))


def run_policy(name,forward,kind,out,cache):
    dest=out/name;dest.mkdir(exist_ok=True)
    if (dest/'results.json').exists():
        return
    scans,knots=schedules(forward.data)
    solve_times=scans if name=='existing' else knots
    events=np.union1d(scans,solve_times)
    previous_c=None;previous_solve=None;previous_time=None;state=None;prediction=None
    rows=[];states=[];predictions=[];solves=[];live_times=[];live_c=[]
    for t in events:
        is_solve=bool(np.any(solve_times==t))
        begin=time.perf_counter()
        if is_solve:
            w,domain=policy_window(forward,float(t),name)
            evaluate=prepared_evaluator_for(forward,w,cache,
                parameterization='reserved' if name=='reserved_interval' else 'identity')
            delta=0. if previous_solve is None else float(t-previous_solve)
            initial,clipping=initial_guess(previous_c,delta)
            prep=time.perf_counter()-begin
            mapping=repeated_future if name=='reserved_interval' else lambda z:z
            if name=='reserved_interval':
                # Exactly unsupported throughout observed history, not thresholded.
                assert np.all(w.basis[:,:,-1]==0.)
                initial=fitted_parameters(initial)
            reduced=evaluate
            index=len(solves);fit_path=dest/f'fit_{index:03d}.json'
            if fit_path.exists():
                fit=json.loads(fit_path.read_text())
                recovered=True
            else:
                fit=optimize_coefficients(reduced,initial,coefficients_per_channel=len(initial)//2)
                write_json(fit_path,fit)
                recovered=False
            if fit['invalid_trials'] or fit['coefficients'] is None:
                raise InvalidCandidateError(f'{name}/{kind}/{t}: {fit["status"]}')
            c=np.asarray(mapping(np.asarray(fit['coefficients'])))
            replay_begin=time.perf_counter()
            result,extra=checked_prepared(reduced,np.asarray(fit['coefficients']))
            replay_seconds=time.perf_counter()-replay_begin
            state=result.final_state
            record=dict(time=float(t),start=w.start,domain_end=domain.start+domain.length,
                history_seconds=float(t-w.start),coefficient_count=len(c),parameter_count=len(initial),
                unsupported_future_indices=[6,13] if name=='reserved_interval' else [],
                full_coefficients=c.tolist(),clipping=clipping,optimization=fit,
                preparation_seconds=prep,final_replay_seconds=replay_seconds,final_replay_preparation=extra,
                estimator_seconds=time.perf_counter()-begin,
                recovered_checkpoint=recovered,active_bounds=np.flatnonzero(np.abs(np.abs(c)-.5)<=1e-10).tolist(),
                requested_count=int(result.requested_count),initialization_count=int(result.initialization_count),
                correction_count=int(result.correction_count))
            solves.append(record)
            save_replay(dest/f'replay_{index:03d}.npz',result,w,c)
            previous_c=c;previous_solve=float(t)
            if name=='knot_time':
                live_domain,continued=prediction_extension(domain,c)
            else:
                live_domain,continued=domain,c
            prediction=state
            estimator_seconds=record['estimator_seconds']
            diagnostic_seconds=0.
            print(json.dumps({'case':kind,'policy':name,'time':float(t),'iterations':fit['iterations'],
                'status':fit['status'],'seconds':estimator_seconds}),flush=True)
        else:
            w=interval_window(forward,state,previous_time,float(t),live_domain)
            result,live_prepare=checked_prepared(prepared_evaluator_for(forward,w,cache),continued)
            state=result.final_state
            estimator_seconds=time.perf_counter()-begin
            # Observation-free forecast since the last fit is a separate diagnostic.
            diag_begin=time.perf_counter()
            forecast=replace(w,arrival=prediction,mask=np.zeros_like(w.mask))
            forecast_result,_=checked_prepared(prepared_evaluator_for(forward,forecast,cache),continued)
            prediction=forecast_result.final_state
            diagnostic_seconds=time.perf_counter()-diag_begin
        previous_time=float(t)
        rows.append(dict(time=float(t),solve=is_solve,age=float(t-previous_solve),
            scheduled_scan=bool(np.any(scans==t)),estimator_seconds=estimator_seconds,
            forecast_diagnostic_seconds=diagnostic_seconds))
        states.append(state);predictions.append(prediction)
        live_times.append(float(t))
        live_c.append(np.asarray(live_domain.basis(t)@continued.reshape(2,-1).T))
        # Cheap checkpoint each event; report generation never invokes a solve.
        write_json(dest/'updates.json',dict(solves=solves,events=rows))
        np.savez_compressed(dest/'causal.npz',times=live_times,disturbances=live_c,
            **{k:np.stack([np.asarray(getattr(s,k)) for s in states]) for k in SlamState._fields},
            **{'forecast_'+k:np.stack([np.asarray(getattr(s,k)) for s in predictions]) for k in SlamState._fields})
    write_json(dest/'results.json',dict(policy=name,solves=solves,events=rows,
        total_estimator_seconds=sum(r['estimator_seconds'] for r in rows),
        forecast_diagnostic_seconds=sum(r['forecast_diagnostic_seconds'] for r in rows)))


def run_case(kind,cache):
    out=ROOT/kind;out.mkdir(exist_ok=True)
    cfg=configuration(kind)
    cfg.update(sensor=sensor_settings('forward'),disturbance_kind=kind,total_duration_seconds=8.75,
        initialization_seconds=0.,disturbance_start_seconds=0.)
    cfg.pop('arrival_a',None)
    if kind=='smooth':cfg['true_disturbance_functions']=['0.15*sin(2*pi*t/5)','0.05*cos(2*pi*t/5)']
    data,scheduled,truth_check=simulate_moving(cfg)
    ids=np.broadcast_to(np.arange(len(data.landmark_map),dtype=np.int64),data.mask.shape)
    arrays=dict(**data._asdict(),scheduled=scheduled,ids=ids,
        disturbance_truth=true_disturbance(data.times,kind))
    if (out/'dataset.npz').exists():
        with np.load(out/'dataset.npz') as saved:
            for key,value in arrays.items():np.testing.assert_array_equal(saved[key],value)
    else:np.savez_compressed(out/'dataset.npz',**arrays)
    # Assert the immutable prefix is the existing Stage 5C seed/noise realization.
    with np.load(Path('artifacts/milestone5c')/('forward_'+kind)/'dataset.npz') as old:
        for key in ('times','truth','measurements','mask'):
            # Smooth independent ODE replay can differ at roundoff with a new t_span.
            np.testing.assert_allclose(arrays[key][:len(old[key])],old[key],rtol=0,atol=1e-12)
    replay=ReplayData(data.times,data.measurements,ids,data.measurement_covariance,data.mask,scheduled)
    start=time.perf_counter()
    forward=ForwardArrivals(replay,create_state(cfg['initial_pose'],cfg['arrival_covariance'],cfg['capacity']),
        lambda t:jnp.asarray(cfg['command_v_omega']),cfg['continuous_input_noise_spectral_density_Qc'])
    forward_seconds=time.perf_counter()-start
    np.savez_compressed(out/'forward.npz',**{k:np.asarray(v) for k,v in forward.result.states._asdict().items()})
    write_json(out/'configuration.json',dict(configuration=cfg,truth_check=truth_check,
        dataset_sha256=hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest(),
        forward_seconds_including_compile=forward_seconds))
    for name in POLICIES:
        run_policy(name,forward,kind,out,cache)
        write_json(ROOT/'cache_events.json',cache.diagnostics())


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['constant','smooth','all'],default='all')
    parser.add_argument('--output',type=Path,default=Path('artifacts/preparation_reuse/window_policies'))
    args=parser.parse_args();jax.config.update('jax_enable_x64',True)
    if not (ROOT/'profile.json').exists():raise RuntimeError('Profile and cost estimate must be saved first')
    if args.output.resolve()==ROOT.resolve():raise ValueError('preserve the prior window-policy artifacts; select a new output')
    ROOT=args.output;ROOT.mkdir(exist_ok=True,parents=True)
    cache=PreparedProgramCache()
    for kind in (('constant','smooth') if args.case=='all' else (args.case,)):
        run_case(kind,cache)


if __name__=='__main__':main()
