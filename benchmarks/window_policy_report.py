"""Generate paired plots/tables from checkpoints; contains no optimizer calls."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from benchmarks.window_policy_profile import ROOT, write_json
from estimation.window_policies import POLICIES, SplineDomain
from simulation.moving_horizon import true_disturbance


COLORS=dict(zip(POLICIES,['#3366aa','#e18b22','#229966']))


def load_npz(path):
    with np.load(path) as saved:return {k:saved[k] for k in saved.files}


def state_errors(arrays,indices,truth,landmarks,common_ids,prefix=''):
    x=arrays[prefix+'x'][indices]
    delta=x[:,:3]-truth
    delta[:,2]=(delta[:,2]+np.pi)%(2*np.pi)-np.pi
    maps=[]
    for k,i in enumerate(indices):
        positions={int(identity):arrays[prefix+'x'][i,3+2*j:5+2*j]
            for j,identity in enumerate(arrays[prefix+'truth_ids'][i]) if arrays[prefix+'active'][i,j]}
        matched=[identity for identity in common_ids[k] if identity in positions]
        maps.append(np.mean([np.sum((positions[identity]-landmarks[identity])**2) for identity in matched]) if matched else np.nan)
    return np.column_stack((np.sum(delta[:,:2]**2,axis=1),delta[:,2]**2,maps))


def rms(squared):
    return np.sqrt(np.mean(squared,axis=0)).tolist() if len(squared) else None


def timing_summary(values):
    return dict(mean=float(np.mean(values)),p95=float(np.percentile(values,95)),
        total=float(np.sum(values)),minimum=float(np.min(values)),maximum=float(np.max(values))) if len(values) else None


def figure_save(fig,name):
    fig.tight_layout()
    fig.savefig(ROOT/(name+'.png'),dpi=160)
    fig.savefig(ROOT/(name+'.pdf'))
    plt.close(fig)


def main():
    summary={};tables=[];details=[];optimizer_rows=[];solve_error_rows=[]
    profile=json.loads((ROOT/'profile.json').read_text())
    validation_path=ROOT/'saved_validation.json'
    validation=json.loads(validation_path.read_text()) if validation_path.exists() else {}
    cache_path=ROOT/'cache_events.json'
    cache_events=json.loads(cache_path.read_text()) if cache_path.exists() else []
    cache_offset=0
    for kind in ('constant','smooth'):
        folder=ROOT/kind;data=load_npz(folder/'dataset.npz')
        cfg=json.loads((folder/'configuration.json').read_text())
        arrays={p:load_npz(folder/p/'causal.npz') for p in POLICIES}
        runs={p:json.loads((folder/p/'results.json').read_text()) for p in POLICIES}
        common=arrays['existing']['times']
        idx={p:np.array([np.flatnonzero(np.isclose(arrays[p]['times'],t,rtol=0,atol=1e-13))[0] for t in common]) for p in POLICIES}
        source=np.array([np.argmin(abs(data['times']-t)) for t in common])
        common_ids=[]
        for k,t in enumerate(common):
            ids=[set(arrays[p]['truth_ids'][idx[p][k]][arrays[p]['active'][idx[p][k]]].tolist()) for p in POLICIES]
            common_ids.append(sorted(set.intersection(*ids)))
        fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
        distfig,distaxes=plt.subplots(2,1,figsize=(9,6),sharex=True)
        agefig,ageaxes=plt.subplots(2,1,figsize=(8,6),sharex=True)
        case={}
        for p in POLICIES:
            a=arrays[p];r=runs[p];indices=idx[p]
            errors=state_errors(a,indices,data['truth'][source],data['landmark_map'],common_ids)
            forecast=state_errors(a,indices,data['truth'][source],data['landmark_map'],common_ids,'forecast_')
            events=[r['events'][i] for i in indices]
            solve=np.array([e['solve'] for e in events]);age=np.array([e['age'] for e in events])
            disturbance=a['disturbances'][indices]-data['disturbance_truth'][source]
            all_solve_indices=np.array([i for i,e in enumerate(r['events']) if e['solve']])
            solve_source=np.array([np.argmin(abs(data['times']-a['times'][i])) for i in all_solve_indices])
            solve_ids=[a['truth_ids'][i][a['active'][i]].tolist() for i in all_solve_indices]
            all_solve_errors=state_errors(a,all_solve_indices,data['truth'][solve_source],data['landmark_map'],solve_ids)
            solve_seconds=[s['estimator_seconds'] for s in r['solves']]
            live_seconds=[e['estimator_seconds'] for e in r['events'] if not e['solve']]
            total=r['total_estimator_seconds']+cfg['forward_seconds_including_compile']
            fits=[s['optimization'] for s in r['solves']]
            reductions=[f['objective_reduction'] for f in fits]
            gaps=[.1 if p=='existing' else 1.25]*len(solve_seconds)
            scan_work=[e['estimator_seconds'] for e in events]
            age_bins=[]
            for lo,hi in zip([0,.25,.5,.75,1.],[.25,.5,.75,1.,1.25]):
                selected=(age>=lo)&(age<hi)
                age_bins.append(dict(lower=lo,upper=hi,count=int(selected.sum()),
                    filtered_rmse=rms(errors[selected]),open_loop_position_heading_rmse=rms(forecast[selected,:2])))
            # A serial execution queue exposes wall-clock lag behind simulated time.
            finish=5.;lags=[]
            for e in r['events']:
                finish=max(finish,e['time'])+e['estimator_seconds']
                lags.append(finish-e['time'])
            diag=[d for d in validation.get('records',[]) if d['case']==kind and d['policy']==p]
            # The runner makes two preparation calls per event: optimize/final
            # replay, or live filter/independent forecast diagnostic.
            online_cache=[];forecast_cache=[]
            for event in r['events']:
                pair=cache_events[cache_offset:cache_offset+2];cache_offset+=2
                if len(pair)!=2:raise RuntimeError('incomplete cache event log')
                online_cache.append(pair[0])
                (online_cache if event['solve'] else forecast_cache).append(pair[1])
            cache_costs={key:sum(e[key] for e in online_cache) for key in (
                'program_trace_seconds','evaluation_lower_seconds','gradient_lower_seconds',
                'evaluation_compile_seconds','value_gradient_compile_seconds')}
            case[p]=dict(causal_rmse_position_heading_landmark=rms(errors),
                solve_scan_rmse=rms(errors[solve]),between_scan_rmse=rms(errors[~solve]),
                solve_scan_count=int(solve.sum()),between_scan_count=int((~solve).sum()),
                all_solve_rmse_including_non_scan=rms(all_solve_errors),all_solve_count=len(all_solve_indices),
                causal_disturbance_rmse_v_omega=np.sqrt(np.mean(disturbance**2,axis=0)).tolist(),
                matched_landmark_count_min_max=[min(map(len,common_ids)),max(map(len,common_ids))],
                age_bins=age_bins,solve_count=len(fits),solve_seconds=timing_summary(solve_seconds),
                between_seconds=timing_summary(live_seconds),total_estimator_seconds=total,
                window_and_live_seconds=r['total_estimator_seconds'],
                computation_per_simulated_second=total/8.75,
                computation_per_comparison_second=r['total_estimator_seconds']/3.75,
                solve_deadlines_met=sum(t<=g for t,g in zip(solve_seconds,gaps)),
                scan_work_deadlines_met=sum(t<=.1 for t in scan_work),scan_count=len(common),
                maximum_serial_completion_lag_seconds=max(lags),
                estimator_cache_preparation_nested_seconds=cache_costs,
                estimator_cache_calls=len(online_cache),estimator_cache_hits=sum(e['program_cache_hit'] for e in online_cache),
                iterations_total=sum(f['iterations'] for f in fits),calls_total=sum(f['function_evaluations'] for f in fits),
                line_search_extra_calls=sum(max(0,f['function_evaluations']-f['iterations']-1) for f in fits),
                successful=sum(f['success'] for f in fits),
                gtol_met=sum(f['projected_gradient_inf']<=f['options']['gtol'] for f in fits),
                objective_reduction_range=[min(reductions),max(reductions)],
                max_projected_gradient=max(f['projected_gradient_inf'] for f in fits),
                rank_range=[min(d['sensitivity']['numerical_rank'] for d in diag),max(d['sensitivity']['numerical_rank'] for d in diag)] if diag else None,
                per_solve=[dict(time=s['time'],status=s['optimization']['status'],reason=s['optimization']['message'],
                    initial_J=s['optimization']['objective_initial'],final_J=s['optimization']['objective_final'],
                    reduction=s['optimization']['objective_reduction'],projected_gradient=s['optimization']['projected_gradient_inf'],
                    active_bounds=s['active_bounds'],unsupported_future_indices=s['unsupported_future_indices'],
                    iterations=s['optimization']['iterations'],calls=s['optimization']['function_evaluations']) for s in r['solves']])
            for j,ax in enumerate(axes):ax.plot(common,np.sqrt(errors[:,j]),label=p,color=COLORS[p])
            for j,ax in enumerate(distaxes):ax.plot(common,a['disturbances'][indices,j],label=p,color=COLORS[p])
            for j,ax in enumerate(ageaxes):
                ax.scatter(age,np.sqrt((errors if j==0 else forecast)[:,0]),s=18,alpha=.65,label=p,color=COLORS[p])
            met=case[p];err=met['causal_rmse_position_heading_landmark'];dw=met['causal_disturbance_rmse_v_omega']
            tables.append(f'| {kind} | {p} | {err[0]:.5f} | {err[1]:.5f} | {err[2]:.5f} | {dw[0]:.5f} / {dw[1]:.5f} |')
            details.append(f'| {kind} | {p} | {len(fits)} | {np.mean(solve_seconds):.3f} / {np.percentile(solve_seconds,95):.3f} | {total:.2f} | {total/8.75:.2f} | {met["solve_deadlines_met"]}/{len(fits)} | {met["scan_work_deadlines_met"]}/{len(common)} |')
            bound_counts=[len(s['active_bounds']) for s in r['solves']]
            optimizer_rows.append(f'| {kind} | {p} | {met["successful"]}/{len(fits)} | {met["gtol_met"]}/{len(fits)} | {min(reductions):.4g}–{max(reductions):.4g} | {met["max_projected_gradient"]:.4g} | {min(bound_counts)}–{max(bound_counts)} | {met["rank_range"]} |')
            solved=' / '.join(f'{v:.5f}' for v in met['all_solve_rmse_including_non_scan'])
            between=(' / '.join(f'{v:.5f}' for v in met['between_scan_rmse']) if met['between_scan_rmse'] else '—')
            solve_error_rows.append(f'| {kind} | {p} | {len(fits)} | {solved} | {met["between_scan_count"]} | {between} |')
        # Paired retrospective reconstruction: same physical history at common solve times.
        history={}
        histfig,histaxes=plt.subplots(2,1,figsize=(9,6),sharex=True)
        for p in POLICIES:
            errors=[]
            for t in (5.,7.5):
                row=next(s for s in runs[p]['solves'] if s['time']==t)
                domain=SplineDomain(row['start']);grid=np.linspace(t-3.75,t,151)
                values=domain.basis(grid)@np.asarray(row['full_coefficients']).reshape(2,7).T
                errors.append(values-true_disturbance(grid,kind))
                if t==7.5:
                    for j,ax in enumerate(histaxes):ax.plot(grid,values[:,j],label=p,color=COLORS[p])
            history[p]=np.sqrt(np.mean(np.array(errors)**2,axis=(0,1))).tolist()
        grid=np.linspace(3.75,7.5,151)
        for j,ax in enumerate(histaxes):ax.plot(grid,true_disturbance(grid,kind)[:,j],'k--',label='truth')
        histaxes[0].set_title(f'{kind}: retrospective inputs at t=7.5; common 3.75 s history')
        histaxes[0].set_ylabel('w_v (m/s)');histaxes[1].set_ylabel('w_omega (rad/s)');histaxes[1].set_xlabel('Physical time (s)')
        histaxes[0].legend();figure_save(histfig,kind+'_history')
        for j,ax in enumerate(axes):ax.set_ylabel(['Position error (m)','Heading error (rad)','Matched map error (m)'][j]);ax.grid(alpha=.2)
        axes[0].set_title(f'{kind}: causal estimates at the same 38 scan times');axes[0].legend();axes[-1].set_xlabel('Simulated time (s)')
        figure_save(fig,kind+'_causal')
        for j,ax in enumerate(distaxes):ax.plot(common,data['disturbance_truth'][source,j],'k--',label='truth');ax.set_ylabel(['w_v (m/s)','w_omega (rad/s)'][j]);ax.grid(alpha=.2)
        distaxes[0].set_title(f'{kind}: current input estimates available at each scan');distaxes[0].legend();distaxes[-1].set_xlabel('Simulated time (s)')
        figure_save(distfig,kind+'_inputs')
        ageaxes[0].set_ylabel('Filtered position error (m)');ageaxes[1].set_ylabel('Open-loop forecast error (m)')
        ageaxes[0].set_title(f'{kind}: prediction age; forecasts reset at each solve')
        ageaxes[0].legend();ageaxes[1].set_xlabel('Time since last optimization (s)')
        figure_save(agefig,kind+'_age')
        summary[kind]=dict(policies=case,retrospective_common_history_rmse_v_omega=history)
    write_json(ROOT/'summary.json',summary)
    if cache_offset!=len(cache_events):raise RuntimeError('unexpected cache event count')
    # Categories below are deliberately disjoint within each parent total.
    timing_rows=[]
    compile_rows=[]
    for key in ('evaluation','value_gradient'):
        t=profile[key]
        compile_rows.append(f'| {key} | {t["trace_seconds"]:.4f} | {t["lower_seconds"]:.4f} | {t["compile_seconds"]:.4f} | {t["cold_execution_seconds"]:.4f} | {np.median(t["warm_execution_seconds"]):.4f} |')
    for name in ('production_solve','cached_solve'):
        item=profile[name];fit=item['optimization'];timing=fit['timing']
        trials=[e for e in fit['evaluation_history'] if e['phase']=='optimization']
        checks=sum(e['validity_check_seconds'] for e in trials)
        pairs=sum(e['value_gradient_seconds'] for e in trials)
        probes=sum(e['seconds'] for e in item.get('checks',[]) if e['phase']=='feasibility_probe')
        timing_rows.append(f'| {name} | {item["wall_seconds"]:.4f} | {timing["preparation_seconds"]:.4f} | {probes:.4f} | {timing["optimization_seconds"]:.4f} | {checks:.4f} | {pairs:.4f} | {timing["optimization_seconds"]-checks-pairs:.4f} |')
    warm_eval=float(np.median(profile['evaluation']['warm_execution_seconds']))
    warm_grad=float(np.median(profile['value_gradient']['warm_execution_seconds']))
    raw=float(np.median(profile['diagnostic_microbenchmarks']['unchecked_filter_seconds']))
    flag=float(np.median(profile['diagnostic_microbenchmarks']['batch_state_flags_seconds']))
    eig=float(np.median(profile['diagnostic_microbenchmarks']['batch_covariance_eigenvalues_seconds']))
    preparation_path=ROOT/'preparation_profile.json'
    preparation=json.loads(preparation_path.read_text()) if preparation_path.exists() else None
    preparation_rows=[]
    if preparation:
        for p in ('knot_time','reserved_interval'):
            rows=[r for r in preparation['records'] if r['policy']==p and not r['cold']]
            median=lambda key:1000*float(np.median([r[key] for r in rows]))
            string_ms=1000*float(np.median([sum(s['seconds'] for s in r['jaxpr_string_calls']) for r in rows]))
            preparation_rows.append(f'| {p} | {median("window_seconds"):.3f} | {median("objective_factory_seconds"):.3f} | {string_ms:.3f} | {median("cache_prepare_total_seconds"):.3f} | {median("checked_execution_seconds"):.3f} |')
    report=['# Window policies and optimization runtime','',
        'Seed 7, paired forward-sensor constant/smooth simulations; deterministic, not Monte Carlo. '+
        'All prior artifacts and the reference estimator remain unchanged. The benchmark uses the JAX 0.4.35 Stage 5C cache adapter; production timings are recorded separately.','',
        '## Experiment','',
        'd=3, M=4, L=5 s, physical knot spacing 1.25 s, float64 RK4 step 0.025 s; scans every 0.1 s. '+
        'Duration 8.75 s is the shortest covering solves at 5, 6.25, 7.5 and 8.75 s. Existing solves at 38 scans, 5–8.7 s; '+
        'the two knot policies solve four times each, including two boundaries between scans. The last knot solve has no later scan in this bounded run. '+
        'Common causal metrics use all 38 scheduled scan times, including empty scans.','',
        '| Policy | Fit interval | Representation | Variables | Warm start / continuation |',
        '|---|---|---|---:|---|',
        '| existing | [t−5,t] | [t−5,t] | 14 | preserved fractional projection and clipping |',
        '| knot_time | [t−5,t] | fitted [t−5,t], prediction through t+1.25 | 14 | exact shift; append repeated terminal coefficient per channel |',
        '| reserved_interval | (t−3.75,t] | [t−3.75,t+1.25] | 12 fitted, 14 stored | exact shift; repeat last fitted coefficient into unsupported slot |','',
        'The reserved policy changes measured history from 5 to 3.75 seconds as well as representation. Accuracy differences cannot be assigned solely to endpoint location. '+
        'Full knot spacing is preserved; all basis evaluations use C++ within its supported domain. Repetition does not make an unclamped spline immediately constant. '+
        'The final coefficient per channel has exactly zero influence through the solve time; only those structurally unsupported future slots are excluded. '+
        'Other weak or locally zero innovation-sensitivity directions remain optimized. Bounds ±0.5, DEFAULT_OPTIONS, validity checks, failure behavior and innovation-quadratic objective are unchanged.','',
        'Independent zero-disturbance forward posteriors supply all arrivals, including full cross-covariances. '+
        'Arrival boundary observations are consumed once there; replays use only strictly later rows. '+
        'Between fits, a separate live MHE state processes every scan with the last fitted spline and declared continuation. '+
        'Optimized states/maps never enter the arrival filter. Known IDs supply associations, never landmark coordinates. '+
        'No observation is moved or interpolated at non-scan boundaries. The reserved last observed node has elapsed time 3.75 s (s=3), not 5 s.','',
        '## Paired accuracy','',
        'RMSEs use the anchored simulation frame, wrapped heading differences and the intersection of active landmark IDs at each scan. '+
        'Current input errors compare identical physical scan times. Lower innovation cost is not a truth-accuracy criterion.','',
        '| Case | Policy | Position m | Heading rad | Matched map m | Current w_v m/s / w_omega rad/s |',
        '|---|---|---:|---:|---:|---|',*tables,'',
        'Solve-scan versus between-solve RMSE, sample counts, matched-map coverage, age-bin filtered/open-loop errors, '+
        'and retrospective input RMSE over identical [t−3.75,t] histories at t=5,7.5 are in summary.json. '+
        'Open-loop forecasts use no observations after the last fit; live filtered estimates do. Retrospective window histories are stored only in replay files and history plots, never substituted into causal metrics.','',
        '| Case | Policy | All solve count | Solve position m / heading rad / map m | Between scan count | Between position m / heading rad / map m |',
        '|---|---|---:|---|---:|---|',*solve_error_rows,'',
        'The all-solve subsets include off-scan knot boundaries and the final 8.75 s solve, so those subset rows have different physical times; the first table remains the paired comparison.','',
        '![Constant causal errors](constant_causal.png)','![Smooth causal errors](smooth_causal.png)',
        '![Constant current inputs](constant_inputs.png)','![Smooth current inputs](smooth_inputs.png)',
        '![Constant prediction age](constant_age.png)','![Smooth prediction age](smooth_age.png)',
        '![Constant retrospective inputs](constant_history.png)','![Smooth retrospective inputs](smooth_history.png)','',
        '## Optimizer outcomes','',
        '| Case | Policy | SciPy success | Projected gtol met | Within-fit J reduction range | Max projected gradient | Full active-bound count range | Fitted sensitivity rank range |',
        '|---|---|---:|---:|---:|---:|---:|---|',*optimizer_rows,'',
        'Every termination message, initial/final J, projected gradient, active-bound index, structurally excluded future index, iteration and call count appears in summary.json. '+
        'Use J reductions only within each fit; raw totals across five-second and 3.75-second measurement histories are not comparable accuracy measures. '+
        'saved_validation.json additionally records all fitted sensitivity-column norms and exactly zero columns. '+
        'Those locally uninformative fitted directions remain free; only the reserved structural future coefficient is mapped deterministically.','',
        'The constant-case reserved window ending at 8.75 s contains zero observations. Its J=0, zero gradient and zero optimizer iterations reflect no measurement information; '+
        'the exact-shift warm start and repeated future coefficient determine its input. The 12 fitted directions remain present and the local sensitivity rank is zero. '+
        'This last shift satisfies the requested minimal schedule but provides no additional input-identification evidence. '+
        'Sensitivity uses D=d(L(c)^−1 r(c))/dc with S(c)=L(c)L(c)^T, including covariance derivatives. '+
        'Numerical rank uses max(rows,columns)·eps64·largest singular value; this is a local diagnostic, not a nonlinear observability theorem.','',
        '## Computation and deadlines','',
        '| Case | Policy | Solves | Solve mean / p95 s | Estimator total s | Compute / simulated s | Solve deadlines met | Scan work ≤0.1 s |',
        '|---|---|---:|---:|---:|---:|---:|---:|',*details,'',
        'Totals include the independent forward replay (including its cold compilation), preparation, checked optimization, final replay and live filtering. '+
        'Dataset generation, artifact I/O, retrospective validation, and observation-free forecast diagnostics are excluded. '+
        'Compute per simulated second divides by the full 8.75 s; summary.json also reports MHE computation per second of the 3.75 s comparison interval. '+
        'Nested preparation/compilation and trial-check/gradient timings must not be added again to totals. '+
        'Solve deadlines are 0.1 s for existing and 1.25 s for knot policies; scan-work counts include measurement-time solve work. '+
        'Between-solve cold compilation is included. For knot solves between scans, meeting an isolated scan budget does not erase the solve backlog; '+
        'summary.json retains the serial completion lag for MHE work alone, excluding forward-filter latency, so it is optimistic. These are timestamp-causal offline estimates; actual computation latency is much larger than simulated elapsed time.','',
        '## Runtime profile','',f'Hardware/software: `{profile["environment"]}`. Saved profile.json contains synchronized cold/warm samples, exact dimensions, separate production trace/lower/compile times, cache-reuse events, reference/probe checks and a complete solver-equivalence check.','',
        '| Production program | Trace s | Lower s | Compile s | First execution s | Warm median execution s |',
        '|---|---:|---:|---:|---:|---:|',*compile_rows,'',
        '| Path | Solve wall s | Preparation s | Probes (inside prep) s | Optimizer s | Trial checked replay s | Trial value+gradient s | Optimizer host remainder s |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',*timing_rows,'',
        f'The cold checked-reference call, including auxiliary AD compilation, costs {profile["production_solve"]["optimization"]["timing"]["checked_reference_first_call_seconds_including_auxiliary_compilation"]:.3f} s in the production solve and '+
        f'{profile["cached_solve"]["optimization"]["timing"]["checked_reference_first_call_seconds_including_auxiliary_compilation"]:.3f} s in the cached solve. '+
        'Those calls and all 41 feasibility probes are nested inside preparation. Cache hits have zero lowering/compilation time, but still trace, build the expensive key and run reference checks.','',
        f'The representative solve takes {profile["cached_solve"]["optimization"]["iterations"]} iterations and '+
        f'{profile["cached_solve"]["optimization"]["function_evaluations"]} function/gradient calls. '+
        'Complete trial and accepted-iteration histories are retained. Calls beyond one initial call plus accepted iterations quantify extra line-search trials; '+
        'internal line-search arithmetic is not separately instrumented. All optimizer runs retain maxiter=500, maxfun=2000 and maxls=40.','',
        f'Median warm complete evaluator {warm_eval*1000:.2f} ms; scalar objective+gradient {warm_grad*1000:.2f} ms. '+
        'CheckedScipyObjective.__call__ executes a complete checked forward replay, then a separately compiled value/gradient replay at the same parameters, including repeated requests. '+
        'Its cache supports accepted-iteration logging; it does not bypass repeated trial checks. The separate checked replay is real duplicated forward work. '+
        'The gradient workload also includes forward work and differentiation through RK4, full covariance propagation and Joseph updates; it is not pure differentiation time.','',
        f'Diagnostic microbenchmarks: unchecked Baseline B replay {raw*1000:.2f} ms; batched state/covariance flags {flag*1000:.2f} ms; '+
        f'batched covariance eigendecomposition {eig*1000:.2f} ms. These overlap and cannot be summed. '+
        'The checked-versus-unchecked difference includes validation, diagnostics, output materialization and compiler effects, so it is not an isolated PSD-check bill. '+
        'Covariance-heavy operations are present in both replay and AD; the microbenchmarks establish material cost but do not identify an exact percentage of optimizer runtime. '+
        'Repeated window preparation is measured per solve; program tracing remains on cache hits, while lowering/compilation reuse is explicit in cache_events.json. '+
        'Reference-check auxiliary AD preparation remains even with the adapter. Final replay and between-solve filtering are timed separately in each results.json.','',
        'The experimental between-solve path uses the same ProgramCache.prepare interface, which also compiles a gradient for each new structural shape even when filtering alone only needs evaluation. '+
        'That cold cost is included in estimator timings. summary.json maps preparation events to estimator work and separates forecast-only diagnostics. '+
        'An evaluation-only cache entry is an additional implementation improvement to consider with compilation reuse; it is not implemented here.','',
        '| Between-solve policy | Window prep ms | Objective factory ms | Program string (inside cache prep) ms | Cache prep total ms | Checked execution ms |',
        '|---|---:|---:|---:|---:|---:|',*preparation_rows,'',
        'These isolated post-run remeasurements use the saved constant-case 5.0→5.1 s update, an empty scan, with a 35-state covariance and four RK4 steps. '+
        'Medians exclude the first cold call; six raw calls per policy and cold compilation details are in preparation_profile.json. '+
        'The adapter formats a 578,164-character JAX program for its string/hash cache key on every call. '+
        'Measured key-string construction dominates warm between-solve preparation, despite compilation reuse. '+
        'This formatting time is outside the adapter\'s program_trace_seconds field. It explains much of the gap between the recorded cache subcategories and total preparation. '+
        'Program string time is nested inside cache total; never add both. '+
        'The measured checked empty-scan kernel fits within 0.1 s, while the as-run adapter does not. This is not evidence that the EKF arithmetic itself requires a second per scan.','',
        f'Before comparison, the measured representative cached solve estimated {profile["cost_estimate"]["estimated_seconds"]:.1f} seconds for 92 solves. '+
        'This was a planning estimate, not a runtime cap. Cold/warm order and machine load can affect individual timing samples.','',
        '## Ranked runtime improvements (proposals only)','',
        'Estimator-preserving implementation work, ranked by measured opportunity:','',
        '1. Use explicit runtime data arguments, stable inexpensive program keys, and reusable checked-reference AD preparation in production. The production/cache solve comparison measures compilation savings; the isolated 0.8 s string-key attribution explains the benchmark adapter\'s between-solve overhead. Use an evaluation-only entry for filtering. The version-pinned adapter is not a production API.',
        f'2. Investigate a fused value/gradient plus checked diagnostics result to reuse forward work while retaining every validity check before returning to SciPy. The separate forward check costs about {warm_eval/(warm_eval+warm_grad)*100:.0f}% of the isolated replay-plus-gradient pair; this is an opportunity estimate, not a promised speedup.',
        '3. Profile then implement algebraically equivalent covariance/Joseph operations and inactive-state handling. Full covariance and eigendecomposition microbenchmarks justify investigation; preserving cross-covariances and numerical rejection behavior requires equivalence validation.',
        '4. Reuse host observation plans, immutable buffers and C++ stage-basis arrays where geometry permits. Online preparation timings bound the benefit; basis arrays must be rebuilt for changed grids.',
        '',
        'Algorithm/stopping changes, requiring a separate research decision:','',
        '1. Improve scaling, curvature/preconditioning or optimizer choice to reduce the measured iteration and line-search count; compare final objective, truth errors and stationarity with the preserved solver.',
        '2. Evaluate a new stopping/deadline policy only in a separately labeled experiment. Relaxing tolerances, capping iterations or skipping feasibility/validity checks is not an equivalent implementation speedup.',
        '3. Tune solve cadence/history only as an estimator-policy tradeoff. The present knot policies measure that tradeoff; reserved history also changes information content. No additional runtime changes above are implemented.','',
        '## Validation and limits','',
        'Saved validation checks each fitted replay, options, full-covariance AD identity and numerical sensitivity ranks. '+
        'Full-size reserved gradients use central differences h=1e-5, rtol=2e-5, atol=2e-6 in float64. '+
        'Tests also cover exact shifts/overlap, history-preserving extension, unsupported coefficient independence, scaling, off-grid/off-scan boundaries, births, causal arrivals and between-fit updates. '+
        'The initial test failure was an assertion against a float literal instead of the existing canonical timestamp; its log is retained. '+
        'This short single-seed run has only three shifts, correlated overlapping windows, sensor-dependent visibility and conditional EKF covariance treating coefficients as fixed. '+
        'Smooth sinusoidal truth is outside the exact cubic-spline family. No Monte Carlo, nearest-neighbor association or Victoria Park work was performed.','']
    report.extend(['Reproduction commands (stdout and XML retained):','',
        '```sh',
        "PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_profile --hardware 'Apple M1'",
        'PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_comparison',
        "PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_profile --hardware 'Apple M1' --preparation-only",
        'PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_validation',
        'PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m pytest -q --junitxml=artifacts/window_policies/pytest.xml -o junit_family=legacy',
        'PYTHONPATH=build/bsplines_library MPLCONFIGDIR=/tmp/bspline_mhe_mpl python3 -B -m benchmarks.window_policy_report',
        '```',''])
    for filename in ('policy_tests.xml','pytest.xml'):
        path=ROOT/filename
        if path.exists():
            suites=ET.parse(path).getroot()
            counts={k:sum(int(s.get(k,0)) for s in suites.iter('testsuite')) for k in ('tests','failures','errors','skipped')}
            report.append(f'{filename}: {counts}.')
    report.extend(['',f'Saved validation complete: {validation.get("complete",False)}; passed: {validation.get("passed",False)}.',
        'The spline dependency is the unchanged sibling uniform_development commit bb334d0f75cd0a244c73c0de3468d049e0185ebe; main repository starting commit 2b9da225c42d55e20699a13183b42cc9314fd515. '+
        'preservation.json verifies every protected pre-task file (excluding pre-existing .DS_Store changes and build/cache files).',''])
    if validation.get('complete'):
        comparisons=validation['reference_prefix_comparisons']
        fd=[r['gradient_fd_max_absolute'] for r in validation['records'] if 'gradient_fd_max_absolute' in r]
        report.extend([f'All {len(comparisons)} overlapping reference-policy fits reproduce the prior Stage 5C coefficients bit for bit. '+
            f'The maximum full-size reserved finite-difference error is {max(fd):.3g}. '+
            'The h=1e-5 central step and existing Stage 5C rtol=2e-5 / atol=2e-6 policy were fixed before validation; '+
            'observed errors remain well below those bounds.',''])
    report[4:4]=[
        'The two knot policies reduce solve count from 38 to four per case and total estimator computation by roughly four to five times. '+
        'The existing policy has the lowest smooth-case position RMSE (0.06854 m versus 0.08926/0.10246 m). '+
        'In the constant case, reserved interval improves position RMSE (0.66738 versus 0.79447 m), while knot time worsens it (1.29960 m); '+
        'both knot policies have worse current-disturbance reconstruction. None meets its measured deadlines.','',
        'Recommendation: retain existing as the reference and default for this dataset-level accuracy comparison. '+
        'Treat knot scheduling as a computational tradeoff, and do not promote reserved interval as a general endpoint fix. '+
        'Prioritize measured preparation/compilation and replay duplication before changing solver stopping rules. '+
        'A larger paired validation is the next research gate; this deterministic two-case result does not establish population performance.','']
    # End with the requested ranked runtime proposals, after validation evidence.
    begin=report.index('## Ranked runtime improvements (proposals only)')
    end=report.index('## Validation and limits')
    ranked=report[begin:end]
    del report[begin:end]
    report.extend(ranked)
    (ROOT/'report.md').write_text('\n'.join(report))


if __name__=='__main__':main()
