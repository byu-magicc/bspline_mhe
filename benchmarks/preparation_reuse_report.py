"""Report saved preparation-reuse measurements; never rerun estimation."""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from benchmarks.preparation_reuse import ROOT, write_json


ALLOWED_CHANGED={
    'estimation/slam_window_objective.py','estimation/slam.py',
    'estimation/coefficient_optimization.py','estimation/moving_horizon.py',
    'estimation/window_policies.py','benchmarks/window_policy_comparison.py',
    'tests/test_stage5c_diagnostics.py','tests/test_moving_horizon.py',
}


def load(name):
    return json.loads((ROOT/name).read_text())


def test_counts(filename):
    root=ET.parse(ROOT/filename).getroot()
    return {k:sum(int(s.get(k,0)) for s in root.iter('testsuite')) for k in ('tests','failures','errors','skipped')}


def main():
    windows=load('windows.json');fits=load('fits.json');filters=load('filter_updates.json')
    reference=load('reference_reuse.json');environment=load('environment.json');equivalence=load('equivalence.json')
    original=fits['preserved_production']['optimization']
    for row in fits.values():
        fit=row['optimization']
        for history_name in ('history','evaluation_history'):
            assert len(fit[history_name])==len(original[history_name])
            for a,b in zip(fit[history_name],original[history_name]):
                assert a['parameters']==b['parameters'] and a['objective']==b['objective']
        assert fit['options']==original['options'] and fit['bounds']==original['bounds']
        assert fit['feasibility_probes']==original['feasibility_probes']
    tests=test_counts('pytest_final.xml')
    if tests['failures'] or tests['errors']:raise RuntimeError('Full regression suite must pass')
    before=load('before_sha256.json')
    changed=[p for p,d in before.items() if not Path(p).exists() or hashlib.sha256(Path(p).read_bytes()).hexdigest()!=d]
    unexpected=sorted(set(changed)-ALLOWED_CHANGED)
    assert not unexpected,unexpected
    preservation=dict(protected_files=len(before)-len(ALLOWED_CHANGED),authorized_source_changes=sorted(changed),
        unexpected_changes=unexpected,all_prior_artifacts_and_other_protected_files_preserved=True)
    write_json(ROOT/'preservation.json',preservation)
    window_rows=[]
    for row in windows['windows']:
        lookup=1e6*np.median(row['warm_cache_lookup_seconds'])
        update=1e3*np.median(row['warm_complete_update_seconds'])
        previous=np.median(row['legacy_warm_prepare_seconds'])
        window_rows.append(f'| {row["name"]} | {row["requested_observations"]} / {row["births"]} | {previous:.4f} | {lookup:.1f} | {update:.3f} |')
    filter_rows=[];filter_metrics={}
    for kind in ('constant','smooth'):
        for path in ('prior_adapter','prepared'):
            rows=[r for r in filters['records'] if r['case']==kind and r['path']==path]
            values=np.array([r['wall_seconds'] for r in rows[1:]])
            metric=dict(first_seconds=rows[0]['wall_seconds'],warm_mean_seconds=float(values.mean()),
                warm_p95_seconds=float(np.percentile(values,95)),warm_deadlines_met=int(np.sum(values<=.1)),samples=len(values))
            filter_metrics[kind+'_'+path]=metric
            filter_rows.append(f'| {kind} | {path} | {rows[0]["observations"]} | {metric["first_seconds"]:.4f} | {1000*metric["warm_mean_seconds"]:.3f} | {1000*metric["warm_p95_seconds"]:.3f} | {metric["warm_deadlines_met"]}/{len(values)} |')
    fit_rows=[];phase_rows=[]
    labels=['preserved_production','prior_adapter','prepared','prepared_cold','prepared_warm']
    for label in labels:
        r=fits[label];f=r['optimization'];t=f['timing']
        trials=[x for x in f['evaluation_history'] if x['phase']=='optimization']
        replay=sum(x['validity_check_seconds'] for x in trials)
        gradient=sum(x['value_gradient_seconds'] for x in trials)
        probes=sum(x['seconds'] for x in r['checks'] if x['phase']=='feasibility_probe') if r['checks'] else None
        fit_rows.append(f'| {label} | {r["wall_seconds"]:.4f} | {t["preparation_seconds"]:.4f} | {t["optimization_seconds"]:.4f} | {f["iterations"]} / {f["function_evaluations"]} |')
        probe_label=f'{probes:.4f}' if probes is not None else 'not separately instrumented'
        phase_rows.append(f'| {label} | {probe_label} | {replay:.4f} | {gradient:.4f} | {t["optimization_seconds"]-replay-gradient:.4f} |')
    cold=fits['prepared_cold']['optimization']['timing']['prepared_programs']
    compile_rows=[]
    for kind,t in cold.items():
        compile_rows.append(f'| {kind} | {t["trace_seconds"]:.4f} | {t["lower_seconds"]:.4f} | {t["compile_seconds"]:.4f} |')
    summary=dict(tests=tests,targeted_tests=test_counts('targeted.xml'),filtering=filter_metrics,
        full_solve_seconds={k:v['wall_seconds'] for k,v in fits.items()},
        all_full_solve_paths_bitwise_equivalent=equivalence['passed'],preservation=preservation,
        window_program_counts=windows['cache']['programs'],filter_program_counts=filters['cache']['programs'])
    write_json(ROOT/'summary.json',summary)
    warm=fits['prepared_warm']['wall_seconds'];all_cold=fits['prepared_cold']['wall_seconds']
    lines=['# Prepared JAX program reuse','',
        f'Warm filtering preparation and execution now fit within the measured 0.1 s scan budget for both saved empty and observed updates. '+
        f'The representative full optimization takes **{warm:.2f} s fully warm** and **{all_cold:.2f} s with all prepared programs cold**. '+
        'Full optimization remains slower than the 0.1 s scan and 1.25 s knot budgets. '+
        'All saved replay/gradient comparisons and every repeated full-solve coefficient, objective, termination and trial history match the preserved implementation bit for bit.','',
        '## Change and scope','',
        '`estimation/prepared_slam.py` adds explicit runtime data, immutable per-window snapshots, a bounded LRU of public-JAX executables, and lazy evaluation, value/gradient and checked-reference AD preparation. '+
        'Compatibility keys contain the complete PyTree, shape, dtype, weak-type and sharding signature; parameter mapping, coefficient dimension, minimum range, covariance threshold, backend/device and relevant JAX precision/promotion/debug configuration. '+
        'Keys contain no numerical data values, program strings, traced JAX programs or result arrays. Cache entries hold only executable programs. '+
        'Default capacity is 16 entries, with 128 diagnostic events; hits/misses, evictions and per-kind tracing/compilation counts are exposed. Live external handles may retain an evicted executable. The cache is single-threaded.','',
        'The captured-data compatibility factory and prepared path share the extracted replay body. An AST check verifies the numerical body extraction, and another verifies that `CheckedScipyObjective.__call__` is unchanged. '+
        'RK4 accepts either its existing command callback or four explicit stage values; its state/covariance arithmetic is unchanged. Commands are evaluated at absolute t, t+dt/2, t+dt/2, t+dt. '+
        'The C++ basis values, covariance/geometry checks, thresholds, observation order, masks, known-ID/slot/birth plans, arrival posteriors, full cross-covariances, float64, bounds and DEFAULT_OPTIONS remain. '+
        'Every trial, including repeated requests, still runs a checked replay followed by a separate value/gradient replay. Reference checks still validate the actual window twice before AD and compare the independent checked-reference gradient at the existing tolerances.','',
        'Production `MovingHorizonSLAM` owns its prepared cache. The experimental window-policy driver uses the same optimizer and evaluation-only filtering path, with the original schedules, continuations, coefficient mapping and causal measurement boundaries. '+
        'Its default output is now `artifacts/preparation_reuse/window_policies/`; it refuses the old artifact destination. **No full 92-fit experiment was rerun.** '+
        'The version-pinned Stage 5C adapter remains an unchanged benchmark reference; production uses no `jax.core.eval_jaxpr`.','',
        '## Saved-window preparation','',
        '| Input | Observations / births | Prior adapter warm preparation s | Prepared warm cache lookup µs | Prepared warm factory+check ms |',
        '|---|---:|---:|---:|---:|',*window_rows,'',
        'Five warm samples per input; lookup and complete factory/check timings are separate measurements, not additive categories. '+
        'Full windows use 201 nodes, 200×4×7 basis values, 14 coefficients and 6 observation slots. Reserved replay uses 151 nodes and the unchanged 12→14 coefficient map, including a non-scan endpoint at 6.25 s. '+
        'Short updates use five nodes, 4×4×8 extended-basis values and 16 coefficients. All use a 35-dimensional state/full covariance (capacity 16). '+
        'All data are the saved seed-7 forward-sensor records. No truth, commands, observations or noise were regenerated.','',
        'Changing measurements, masks, times, basis arrays, arrival means/covariances, command values and birth/correction plans changes the appropriate results without retracing compatible programs. '+
        'Tests compare all replay state/covariance/diagnostic leaves, objective, gradients, invalid-domain flags and exceptions; an earlier bound handle continues using its own snapshot. '+
        'Factory inputs normalize to float64 as before; different actual compiled settings, shapes and dtypes compile separately, and LRU eviction is tested. '+
        'Non-autonomous command stages also match bit for bit (nonautonomous_equivalence.json); both coefficient channels are tested.','',
        f'Window-only compilation counts: `{windows["cache"]["programs"]}`. '+
        f'Isolated short-filter counts: `{filters["cache"]["programs"]}`. '+
        'In particular, empty→observed data reuse the same short-update evaluation executable and prepare no gradient or reference AD programs.','',
        '## Complete filtering updates','',
        '| Saved case | Path | Observations | First call s | Warm mean ms | Warm p95 ms | Warm 0.1 s budget met |',
        '|---|---|---:|---:|---:|---:|---:|',*filter_rows,'',
        'The complete-update timer includes original-row window buffers, C++ stage-basis evaluation, command-stage/snapshot preparation, program lookup/compilation as applicable, checked replay and synchronization. '+
        'Saved-file reading and diagnostic/artifact writing are outside the timer. There are five warm samples per row. '+
        'The constant-case first call compiles each path; the smooth case then changes the measurements/masks using compatible programs. '+
        'The prepared first cold update still misses 0.1 s. Observed scans are included, so this result is broader than an empty-scan kernel timing; it is still a small saved-input microbenchmark, not a real-time deployment or sustained-load guarantee.','',
        '## One representative full optimization','',
        '| Path / conditioning | Optimizer wrapper wall s | Preparation s | SciPy iteration phase s | Iterations / function calls |',
        '|---|---:|---:|---:|---:|',*fit_rows,'',
        'All rows repeat the same saved smooth five-second window from zero coefficients. Each reports 79 accepted iterations, 85 function/gradient calls and the same function-reduction termination. '+
        'All coordinates, per-trial costs, accepted path, final coefficients and final objective are bitwise identical; only timing fields differ. '+
        '`prepared` reuses evaluation/gradient programs from the saved-window profiling pass but pays the first reference-AD compilation. '+
        '`prepared_cold` starts with an empty cache. `prepared_warm` explicitly prewarms all three programs; that preparation cost is separately recorded and excluded from its warm wall time. '+
        'The prior adapter reuses its evaluator/gradient executables but repeats tracing, string-key work and checked-reference AD preparation. '+
        'The preserved production wrapper compiles its captured-data evaluator and gradient anew. These conditions must accompany timing comparisons.','',
        '| Prepared cold program | Trace s | Lower s | Compile s |',
        '|---|---:|---:|---:|',*compile_rows,'',
        'Each prepared program compiles once for this cold full-solve signature. Subsequent compatible full windows request the same evaluation, gradient and checked-reference programs without tracing or compilation. '+
        'First checked-evaluation execution and warm samples are in windows.json. First compiled-pair execution is recorded under compiled_value_gradient_warmup_seconds in fits.json. '+
        'Checked-reference first execution includes its required replay/finite checks, and is separate from the explicit reference-program compilation.','',
        f'On another actual compatible window, all three program lookups/construction took {reference["construction_seconds"]:.6f} s, '+
        f'and the complete checked-reference comparison took {reference["checked_reference_seconds"]:.4f} s, with no new tracing/compilation. '+
        'Every solve still runs its full feasibility set and per-window reference comparisons. No prior reference value or gradient is cached.','',
        '| Path | Feasibility probes s | Trial checked replays s | Trial value+gradient s | Optimizer host remainder s |',
        '|---|---:|---:|---:|---:|',*phase_rows,'',
        'Probe time is nested in preparation; checked-replay and value/gradient times are nested in the SciPy phase. Do not add nested categories to wrapper totals. '+
        'The five additional trial calls beyond one initial evaluation plus 79 iterations represent extra line-search work; internal line-search arithmetic is not separately instrumented. '+
        'Wrapper wall time includes compilation/preparation, checks, probes and optimization, but excludes saved-input loading, the already-built window factory and any downstream final replay. Those boundaries match across paths. '+
        'Factory preparation is reported separately. All JAX execution timers synchronize outputs, and no other tests or benchmarks ran during timing collection.','',
        '## Validation, preservation and reproduction','',
        f'Complete repository suite: **{tests["tests"]} tests**, {tests["failures"]} failures, {tests["errors"]} errors, {tests["skipped"]} skips. '+
        f'Targeted suite: `{test_counts("targeted.xml")}`. '+
        'The preserved source is in reference/. Numeric bodies, gradients and complete optimizer paths are checked independently against it and the old adapter. '+
        'Existing replay tolerance rtol=2e-12 / atol=2e-12 and gradient comparison rtol=atol=1e-10 remain; all reported saved-data comparisons attain bitwise equality. '+
        'Tests also exercise the existing rejection thresholds, including negative range and nonfinite coefficients.','',
        f'All previous artifacts/datasets and {preservation["protected_files"]} other protected files remain unchanged; preservation.json lists the eight authorized source/test edits. '+
        'The original discrete EKF-SLAM baseline, spline implementation/dependency and saved experiment results were not modified. '+
        'Initial failed-test logs retain two corrected test assumptions (constant-input time-translation invariance and immutable replay data), the old API hash gate replacement with preserved-reference hashes, and corrected syntax/indentation parsing in an added structural assertion. No tolerance was relaxed.','',
        '```sh',
        'export PYTHONPATH=build/bsplines_library',
        'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m pytest -q tests/test_prepared_slam.py tests/test_stage5c_diagnostics.py tests/test_moving_horizon.py --junitxml=artifacts/preparation_reuse/targeted.xml',
        'python3 -B -m benchmarks.preparation_reuse',
        'python3 -B -m benchmarks.preparation_reuse --windows-only',
        'python3 -B -m benchmarks.preparation_reuse --warm-solve-only',
        'python3 -B -m benchmarks.preparation_reuse --cold-solve-only',
        'python3 -B -m benchmarks.preparation_reuse --filter-updates-only',
        'python3 -B -m pytest -q --junitxml=artifacts/preparation_reuse/pytest_final.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.preparation_reuse_report',
        '```','',
        f'Hardware/software: `{environment}`. Hardware model follows the prior same-workspace hardware record; current platform and library versions are recorded by this run. '+
        'These are deterministic measurements with five warm filter samples and one representative optimization input repeated under explicit cache conditions, not statistical accuracy results.','',
        '## Remaining costs and limits','',
        'Warm optimization remains dominated by the unchanged separate checked replay plus value/gradient replay over 85 trial points, followed by feasibility probes and per-window reference execution. '+
        'Fresh structures still pay cold tracing/lowering/compilation. Runtime-data snapshotting and scalar command callbacks also remain measurable, especially on full windows. '+
        'Arbitrary outer JAX transformations of a bound object and the compatibility factory remain available but do not opt into the explicit program cache automatically. '+
        'The independent forward-arrival filter itself is not accelerated in this change.','',
        'The measured empty and observed between-solve paths now fit the scan budget when warm; a complete solve still fails both scan-time and knot-time deadlines. '+
        'Stop here for this preparation-reuse task. Replay/gradient fusion, covariance algebra changes, solver/stopping changes, cadence changes and additional accuracy experiments remain separate future work.','']
    (ROOT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':main()
