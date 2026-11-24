"""Validate saved experiment results without repeating any optimization."""

import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.stage5c_cache import ProgramCache, whitened_residual
from benchmarks.window_policy_profile import ROOT, write_json
from estimation.coefficient_optimization import DEFAULT_OPTIONS, singular_value_diagnostics
from estimation.fixed_window_objective import checked_evaluation
from estimation.slam import SlamState
from estimation.slam_window_objective import make_slam_window_objective
from estimation.window_policies import POLICIES, fitted_parameters, repeated_future


def main():
    jax.config.update('jax_enable_x64',True)
    cache=ProgramCache();records=[];prefix_comparisons=[]
    for kind in ('constant','smooth'):
        cfg=json.loads((ROOT/kind/'configuration.json').read_text())['configuration']
        prior=json.loads((Path('artifacts/milestone5c')/('forward_'+kind)/'results.json').read_text())
        for policy in POLICIES:
            out=ROOT/kind/policy
            run=json.loads((out/'results.json').read_text())
            for i,row in enumerate(run['solves']):
                start=time.perf_counter()
                with np.load(out/f'replay_{i:03d}.npz') as saved:w={k:saved[k] for k in saved.files}
                arrival=SlamState(*(w['arrival_'+k] for k in SlamState._fields))
                full=make_slam_window_objective(arrival,w['times'],lambda t:jnp.asarray(cfg['command_v_omega']),
                    w['basis'],cfg['continuous_input_noise_spectral_density_Qc'],w['measurements'],w['ids'],
                    cfg['measurement_covariance'],w['mask'])
                c=np.asarray(row['full_coefficients'])
                if policy=='existing' and i<len(prior['updates']):
                    old=prior['updates'][i]['methods']['projected']['optimization']
                    delta=float(np.max(np.abs(c-np.asarray(old['coefficients']))))
                    cost_delta=abs(row['optimization']['objective_final']-old['objective_final'])
                    prefix_comparisons.append(dict(case=kind,window=i,coefficient_max_difference=delta,
                        objective_difference=cost_delta,coefficients_bitwise_equal=delta==0.))
                if policy=='reserved_interval':
                    z=fitted_parameters(c);evaluator=lambda z:full(repeated_future(z))
                else:z=c;evaluator=full
                entry,data,_,_=cache.prepare(evaluator,z)
                result=checked_evaluation(lambda z:entry['compiled_evaluate'](z,data),z)
                assert row['optimization']['options']==DEFAULT_OPTIONS
                assert row['optimization']['invalid_trials']==[]
                np.testing.assert_allclose(result.innovation_quadratic,row['optimization']['objective_final'],rtol=1e-13,atol=1e-12)
                np.testing.assert_array_equal(result.final_state.x,w['x'][-1])
                D,timing=cache.sensitivity(entry,data,z)
                q=np.asarray(whitened_residual(result));_,g=entry['compiled_pair'](z,data)
                np.testing.assert_allclose(2*D.T@q,g,rtol=2e-9,atol=2e-8)
                D=D[np.repeat(np.asarray(result.valid_mask).ravel(),2)]
                sensitivity=(singular_value_diagnostics(D) if len(D) else dict(
                    shape=list(D.shape),singular_values=[],numerical_rank=0,practical_rank=0,
                    rank_tolerance=0.,condition_number=None,rank_rule='empty correction set: rank zero'))
                diagnostic=dict(case=kind,policy=policy,solve=i,time=row['time'],
                    column_norms=np.linalg.norm(D,axis=0).tolist(),
                    exactly_zero_sensitivity_columns=np.flatnonzero(np.all(D==0,axis=0)).tolist(),
                    sensitivity=sensitivity,
                    diagnostic_seconds=time.perf_counter()-start)
                if policy=='reserved_interval' and i==0:
                    changed=c.copy();changed[[6,13]]=np.where(c[[6,13]]>.1,-.1,.1)
                    direct=jax.jit(full)
                    a=checked_evaluation(direct,c);b=checked_evaluation(direct,changed)
                    for x,y in zip(jax.tree_util.tree_leaves(a),jax.tree_util.tree_leaves(b)):np.testing.assert_array_equal(x,y)
                    # Entire reduced 12-dimensional map, including EKF covariance AD.
                    h=1e-5
                    value=lambda p:float(entry['compiled_evaluate'](p,data).innovation_quadratic)
                    fd=np.array([(value(z+d)-value(z-d))/(2*h) for d in np.eye(len(z))*h])
                    np.testing.assert_allclose(g,fd,rtol=2e-5,atol=2e-6)
                    diagnostic.update(unsupported_full_replay_bitwise_independent=True,fd_step=h,
                        gradient_fd_max_absolute=float(np.max(np.abs(fd-np.asarray(g)))),gradient_fd_atol=2e-6,gradient_fd_rtol=2e-5)
                records.append(diagnostic)
                write_json(ROOT/'saved_validation.json',dict(records=records,complete=False))
    before=json.loads((ROOT/'before_sha256.json').read_text())
    cache_paths=[p for p in before if '.pytest_cache' in Path(p).parts]
    protected={p:d for p,d in before.items() if p not in cache_paths}
    changed=[p for p,digest in protected.items() if not Path(p).exists() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=digest]
    assert not changed,changed
    write_json(ROOT/'preservation.json',dict(protected_files=len(protected),changed=changed,all_preserved=True,
        excluded_test_cache_paths=cache_paths))
    write_json(ROOT/'saved_validation.json',dict(records=records,reference_prefix_comparisons=prefix_comparisons,complete=True,passed=True))
    print(json.dumps({'passed':True,'validated_solves':len(records),'preserved_files':len(protected)}))


if __name__=='__main__':main()
