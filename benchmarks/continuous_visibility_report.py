"""Professor-meeting figures and metrics from checkpoints, without fitting."""

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from estimation.slam import INITIALIZED, UPDATED
from splines import UniformBasis


COLORS = {'truth': '#222222', 'baseline': '#0072B2', 'mhe': '#D55E00'}


def load_npz(path):
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def timing(values):
    return dict(mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
                total=float(np.sum(values)))


def matched_errors(bx, ba, bi, cx, ca, ci, landmarks):
    """Match active IDs at each common time; pool landmark/time pairs equally."""
    sums = [0., 0.]
    counts = []
    for values in zip(bx, ba, bi, cx, ca, ci):
        maps = [{int(i): x[3+2*s:5+2*s] for s, i in enumerate(ids) if active[s]}
                for x, active, ids in (values[:3], values[3:])]
        common = sorted(maps[0].keys() & maps[1].keys())
        counts.append(len(common))
        for method in range(2):
            sums[method] += sum(float(np.sum((maps[method][i]-landmarks[i])**2)) for i in common)
    total = sum(counts)
    return [float(np.sqrt(v/total)) if total else None for v in sums], counts


def collect(output):
    """Use terminal window posteriors only; do not splice interior solutions."""
    data, forward = load_npz(output/'dataset.npz'), load_npz(output/'forward.npz')
    cfg = json.loads((output/'configuration.json').read_text())
    records = json.loads((output/'updates.json').read_text())
    scans = np.flatnonzero(data['scheduled'])
    selected = scans[data['times'][scans] >= cfg['window_length_seconds']]
    times = data['times'][selected]
    np.testing.assert_array_equal([r['time'] for r in records], times)
    assert len(times) == 38
    states = {k: [] for k in ('x', 'covariance', 'active', 'truth_ids')}
    current, births, corrections, fits = [], [], [], []
    endpoint = UniformBasis(cfg['degree'], cfg['segments']).evaluate(5., 5.)
    for i, record in enumerate(records):
        replay = load_npz(output/f'replay_{i:03d}.npz')
        fit = json.loads((output/f'fit_{i:03d}.json').read_text())
        fits.append(fit)
        np.testing.assert_array_equal(replay['coefficients'], fit['coefficients'])
        assert replay['times'][-1] == record['time']
        assert not replay['mask'][0].any()
        assert np.all(data['times'][replay['source_indices']] > record['start'])
        arrival_index = np.argmin(abs(data['times']-record['start']))
        assert abs(data['times'][arrival_index]-record['start']) < 1e-12
        for key in states:
            np.testing.assert_array_equal(replay['arrival_'+key], forward[key][arrival_index])
            np.testing.assert_array_equal(replay[key][0], replay['arrival_'+key])
            states[key].append(replay[key][-1])
        np.testing.assert_array_equal(replay['active'][-1], forward['active'][selected[i]])
        np.testing.assert_array_equal(replay['truth_ids'][-1], forward['truth_ids'][selected[i]])
        assert not np.any(replay['initialization_mask'] & replay['correction_mask'])
        assert record['initializations'] == int(replay['initialization_mask'].sum())
        assert record['corrections'] == int(replay['correction_mask'].sum())
        assert record['initializations']+record['corrections'] == int(replay['mask'].sum())
        np.testing.assert_array_equal(replay['mask'][1:], data['mask'][replay['source_indices']])
        np.testing.assert_array_equal(replay['measurements'][1:], data['measurements'][replay['source_indices']])
        if i:
            from estimation.moving_horizon import initial_guess
            initial, _ = initial_guess(np.asarray(fits[i-1]['coefficients']), times[i]-times[i-1])
        else:
            initial = np.zeros(14)
        np.testing.assert_array_equal(fit['initial_parameters'], initial)
        assert fit['bounds'] == [[-.5, .5]]*14
        from estimation.coefficient_optimization import DEFAULT_OPTIONS
        assert fit['options'] == DEFAULT_OPTIONS and not fit['invalid_trials']
        current.append(replay['coefficients'].reshape(2, 7) @ endpoint)
        births.append(int(replay['initialization_mask'][-1].sum()))
        corrections.append(int(replay['correction_mask'][-1].sum()))
    a = dict(times=times, truth=data['truth'][selected], truth_disturbance=data['disturbance_truth'][selected],
             current_disturbance=np.asarray(current), scan_times=data['times'][scans],
             scan_truth=data['truth'][scans], scan_baseline_x=forward['x'][scans],
             visible_counts=data['mask'][scans].sum(axis=1),
             baseline_births=(forward['statuses'][scans] == INITIALIZED).sum(axis=1),
             baseline_corrections=(forward['statuses'][scans] == UPDATED).sum(axis=1),
             mhe_births=np.asarray(births), mhe_corrections=np.asarray(corrections),
             landmark_truth=data['landmark_map'])
    for key in states:
        a['mhe_'+key] = np.asarray(states[key])
        a['baseline_'+key] = forward[key][selected]
    for method in ('baseline', 'mhe'):
        error = a[method+'_x'][:, :3]-a['truth']
        a[method+'_position_error'] = np.linalg.norm(error[:, :2], axis=1)
        a[method+'_heading_error'] = wrap(error[:, 2])
    map_rmse, counts = matched_errors(*(a['baseline_'+k] for k in ('x', 'active', 'truth_ids')),
                                      *(a['mhe_'+k] for k in ('x', 'active', 'truth_ids')), data['landmark_map'])
    metrics = {}
    for i, method in enumerate(('baseline', 'mhe')):
        disturbance_error = (np.zeros_like(a['current_disturbance']) if method == 'baseline'
                             else a['current_disturbance'])-a['truth_disturbance']
        metrics[method] = dict(position_rmse_m=float(np.sqrt(np.mean(a[method+'_position_error']**2))),
                               heading_rmse_rad=float(np.sqrt(np.mean(a[method+'_heading_error']**2))),
                               matched_landmark_rmse_m=map_rmse[i],
                               current_disturbance_rmse_v_omega=np.sqrt(np.mean(disturbance_error**2, axis=0)).tolist())
    metrics['matched_map'] = dict(counts=counts, count_min_max=[min(counts), max(counts)],
        denominator='all 14 layout IDs at each scan',
        coverage=float(sum(counts)/(14*len(times))), paired_landmark_time_count=sum(counts))
    np.savez_compressed(output/'plot_data.npz', **a)
    return data, forward, a, metrics, fits, records


def verify_plot_data(output, metrics):
    """Independently recompute plotted values directly from original files."""
    a, d, f = (load_npz(output/name) for name in ('plot_data.npz', 'dataset.npz', 'forward.npz'))
    sums = dict(baseline=[0., 0., 0., 0., 0.], mhe=[0., 0., 0., 0., 0.])
    map_count = 0
    for i, t in enumerate(a['times']):
        j = int(np.argmin(abs(d['times']-t)))
        r = load_npz(output/f'replay_{i:03d}.npz')
        np.testing.assert_array_equal(a['mhe_x'][i], r['x'][-1])
        np.testing.assert_array_equal(a['baseline_x'][i], f['x'][j])
        np.testing.assert_array_equal(a['truth'][i], d['truth'][j])
        cv, cw = r['coefficients'].reshape(2, 7)
        direct = np.array([cv[-3]/6+2*cv[-2]/3+cv[-1]/6,
                           cw[-3]/6+2*cw[-2]/3+cw[-1]/6])
        np.testing.assert_allclose(a['current_disturbance'][i], direct, rtol=0, atol=1e-15)
        maps = []
        for method, x in (('baseline', f['x'][j]), ('mhe', r['x'][-1])):
            delta = x[:3]-d['truth'][j]
            angle = np.arctan2(np.sin(delta[2]), np.cos(delta[2]))
            np.testing.assert_allclose(a[method+'_position_error'][i], np.hypot(*delta[:2]), rtol=0, atol=1e-15)
            np.testing.assert_allclose(a[method+'_heading_error'][i], angle, rtol=0, atol=1e-15)
            sums[method][0] += float(delta[:2] @ delta[:2])
            sums[method][1] += float(angle**2)
            disturbance = np.zeros(2) if method == 'baseline' else direct
            sums[method][3] += float((disturbance[0]-.15)**2)
            sums[method][4] += float((disturbance[1]+.05)**2)
            maps.append({int(identity): x[3+2*s:5+2*s] for s, identity in enumerate(a[method+'_truth_ids'][i])
                         if a[method+'_active'][i, s]})
        common = maps[0].keys() & maps[1].keys()
        map_count += len(common)
        for k, method in enumerate(('baseline', 'mhe')):
            sums[method][2] += sum(float(np.linalg.norm(maps[k][identity]-d['landmark_map'][identity])**2)
                                   for identity in common)
        assert a['mhe_corrections'][i] == np.count_nonzero(r['statuses'][-1] == UPDATED)
        assert a['mhe_births'][i] == np.count_nonzero(r['statuses'][-1] == INITIALIZED)
    for method in sums:
        independent = np.sqrt(np.asarray(sums[method])/[38, 38, map_count, 38, 38])
        m = metrics[method]
        stated = [m['position_rmse_m'], m['heading_rmse_rad'], m['matched_landmark_rmse_m'],
                  *m['current_disturbance_rmse_v_omega']]
        np.testing.assert_allclose(stated, independent, rtol=1e-12, atol=1e-14)
    return dict(passed=True, matched_landmark_time_count=map_count, terminal_only=True,
                physical_times_verified=True, independent_metric_recomputation=True,
                current_input_endpoint_verified=True, births_and_corrections_verified=True)


def make_figures(output, a, metrics, table):
    files = []
    with plt.rc_context({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 12, 'legend.fontsize': 9, 'pdf.fonttype': 42}):
        def save(fig, name):
            for ext in ('png', 'pdf'):
                path = output/(name+'.'+ext)
                fig.savefig(path, dpi=250, bbox_inches='tight', facecolor='white')
                files.append(path.name)
            plt.close(fig)

        def axis_style(ax, ylabel):
            ax.set(xlabel='Time (s)', ylabel=ylabel, xlim=(0., 8.75))
            ax.axvspan(0., 5., color='0.92', zorder=-2)
            ax.axvline(5., color='0.5', ls=':', lw=1.)
            ax.grid(alpha=.2)

        fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.0), layout='constrained')
        startup = a['scan_times'] < 5.
        for ax in axes:
            ax.plot(np.r_[0., a['scan_truth'][startup, 0]], np.r_[0., a['scan_truth'][startup, 1]],
                    color='0.5', ls=':', lw=2, label='Truth, startup (t < 5 s)')
            ax.plot(a['truth'][:, 0], a['truth'][:, 1], color=COLORS['truth'], lw=2, label='Truth, 5.0–8.7 s')
            ax.plot(a['scan_baseline_x'][startup, 0], a['scan_baseline_x'][startup, 1],
                    color=COLORS['baseline'], ls=':', lw=1.5, alpha=.7, label='EKF startup')
            ax.plot(a['baseline_x'][:, 0], a['baseline_x'][:, 1], color=COLORS['baseline'],
                    ls='--', lw=1.8, label='EKF (B)')
            ax.plot(a['mhe_x'][:, 0], a['mhe_x'][:, 1], color=COLORS['mhe'], lw=1.7, label='Causal MHE (C)')
            ax.scatter(*a['truth'][0, :2], marker='D', s=45, c='#009E73', zorder=6, label='MHE begins, t = 5 s')
            ax.set(xlabel='$p_x$ (m)', ylabel='$p_y$ (m)', aspect='equal')
            ax.grid(alpha=.2)
        axes[0].scatter(*a['landmark_truth'].T, c='black', marker='x', s=45, label='True landmarks')
        for i, point in enumerate(a['landmark_truth']):
            axes[0].annotate(str(i), point, xytext=(4, 5), textcoords='offset points', fontsize=8)
        for method, marker in (('baseline', '^'), ('mhe', 'o')):
            final = a[method+'_x'][-1, 3:].reshape(-1, 2)[a[method+'_active'][-1]]
            axes[0].scatter(*final.T, marker=marker, facecolors='none', edgecolors=COLORS[method],
                            s=65, lw=1.3, label=('EKF' if method == 'baseline' else 'MHE')+' final map, 8.7 s')
        axes[0].set_title('Static landmark map and trajectories')
        axes[0].legend(loc='upper left', fontsize=8)
        pooled = np.vstack((a['truth'][:, :2], a['baseline_x'][:, :2], a['mhe_x'][:, :2]))
        low, high = pooled.min(axis=0)-.2, pooled.max(axis=0)+.2
        axes[1].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), title='Trajectory close-up: common comparison interval')
        axes[1].legend(loc='best', fontsize=8)
        save(fig, 'trajectory_map')

        fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4), sharex=True, layout='constrained')
        full_error = a['scan_baseline_x'][:, :3]-a['scan_truth']
        for k, (field, ylabel, baseline) in enumerate((
                ('position_error', 'Position error (m)', np.linalg.norm(full_error[:, :2], axis=1)),
                ('heading_error', 'Wrapped heading error (rad)', wrap(full_error[:, 2])))):
            axes[k].plot(a['scan_times'], baseline, '--', color=COLORS['baseline'], label='EKF (B)')
            axes[k].plot(a['times'], a['mhe_'+field], color=COLORS['mhe'], marker='.', ms=4, label='Causal MHE (C)')
            metric = 'position_rmse_m' if k == 0 else 'heading_rmse_rad'
            axes[k].set_title(f'Common-interval RMSE: EKF {metrics["baseline"][metric]:.5f}; MHE {metrics["mhe"][metric]:.5f}')
            axis_style(axes[k], ylabel)
            axes[k].legend()
        fig.suptitle('Errors at matching physical scan times · shaded region: EKF-only startup')
        save(fig, 'pose_errors')

        fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.2), sharex=True, layout='constrained')
        for k, (truth, unit) in enumerate(((.15, '$w_v$ (m/s)'), (-.05, '$w_\\omega$ (rad/s)'))):
            axes[k].axhline(truth, c=COLORS['truth'], lw=1.8, label='Injected truth')
            axes[k].axhline(0., c=COLORS['baseline'], ls='--', lw=1.8, label='EKF: zero disturbance')
            axes[k].plot(a['times'], a['current_disturbance'][:, k], c=COLORS['mhe'], marker='.', ms=4,
                         label='MHE estimate at current report time')
            axis_style(axes[k], unit)
            axes[k].legend()
        fig.suptitle('Current disturbances · terminal estimates only, no retrospective substitution')
        save(fig, 'current_disturbances')

        fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4), sharex=True, layout='constrained')
        axes[0].step(a['scan_times'], a['visible_counts'], where='mid', c=COLORS['truth'], label='Distinct visible IDs')
        axes[0].axhline(3, color='0.5', ls=':', label='Required minimum')
        axes[0].set_ylim(0., max(a['visible_counts'])+1)
        axes[0].legend()
        axes[1].step(a['scan_times'], a['baseline_corrections'], where='mid', c=COLORS['baseline'],
                     ls='--', label='EKF corrections')
        axes[1].plot(a['times'], a['mhe_corrections'], 'o', ms=3.5, mfc='none', c=COLORS['mhe'],
                     label='MHE current-scan corrections')
        axes[1].bar(a['scan_times'], a['baseline_births'], width=.055, color='0.65', alpha=.65, label='EKF births')
        axes[1].plot(a['times'], a['mhe_births'], '^', ms=5, c=COLORS['mhe'], label='MHE current-scan births')
        axes[1].legend(ncol=2, fontsize=8)
        for ax, label in zip(axes, ('Visible landmarks / scan', 'Consumed observations / scan')):
            axis_style(ax, label)
            ax.yaxis.get_major_locator().set_params(integer=True)
        fig.suptitle('Visibility and actual measurement use · births are excluded from innovation cost')
        save(fig, 'visibility_corrections')

        fig, ax = plt.subplots(figsize=(11.6, 5.8), layout='constrained')
        ax.axis('off')
        artist = ax.table(cellText=table, colLabels=['Metric · common interval 5.0–8.7 s', 'EKF (B)', 'MHE (C)'],
                          colWidths=[.56, .22, .22], cellLoc='left', loc='center')
        artist.auto_set_font_size(False)
        artist.set_fontsize(10)
        artist.scale(1, 1.8)
        for (row, col), cell in artist.get_celld().items():
            cell.set_edgecolor('0.85')
            if row == 0:
                cell.set_facecolor('#E8EEF3')
                cell.set_text_props(weight='bold')
        ax.set_title('One paired seed-7 realization · constant disturbances · continuous visibility', pad=12)
        fig.text(.5, .02, 'Timing boundaries differ: EKF warm scan kernel; MHE subsequent complete window updates. See report.',
                 ha='center', fontsize=9)
        save(fig, 'metrics_table')
    return files


def report(output):
    # No optimizer or estimator is invoked by reporting.
    run = json.loads((output/'run.json').read_text())
    assert run['completed'] and run['fits'] == 38
    data, forward, arrays, metrics, fits, records = collect(output)
    audit = verify_plot_data(output, metrics)
    visible = json.loads((output/'visibility.json').read_text())
    frozen = json.loads((output/'frozen_inputs.json').read_text())
    for name, digest in frozen['hashes'].items():
        assert hashlib.sha256((output/name).read_bytes()).hexdigest() == digest
    previous = json.loads((output/'before_sha256.json').read_text()) if (output/'before_sha256.json').exists() else {}
    changed = [name for name, digest in previous.items() if not Path(name).exists() or
               hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest]
    assert not changed, changed
    tests = {}
    if (output/'pytest.xml').exists():
        root = ET.parse(output/'pytest.xml').getroot()
        tests = {k: sum(int(s.get(k, 0)) for s in root.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
        failed = [case.get('name') for case in root.iter('testcase') if case.find('failure') is not None]
        assert tests['errors'] == 0
        assert set(failed) <= {'test_recorded_visibility_precedes_noise_and_regression_is_preserved'}, failed
        if failed:
            tests['known_legacy_failure'] = failed[0]
            tests['diagnosis'] = 'legacy_regeneration_diagnostic.json'
    if (output/'focused.xml').exists():
        root = ET.parse(output/'focused.xml').getroot()
        focused = {k: sum(int(s.get(k, 0)) for s in root.iter('testsuite')) for k in ('tests', 'failures', 'errors', 'skipped')}
        assert focused['failures'] == focused['errors'] == 0
        tests['final_focused_tests'] = focused
    costs = [r['total_update_seconds'] for r in records]
    compilations = {k: sum(sum(program[k] for program in f['timing']['prepared_programs'].values()) for f in fits)
                    for k in ('trace_seconds', 'lower_seconds', 'compile_seconds')}
    finish = 5.
    lag = []
    for t, seconds in zip(arrays['times'], costs):
        finish = max(finish, t)+seconds
        lag.append(finish-t)
    runtime = dict(first_mhe_update_seconds=costs[0], subsequent_mhe_updates_seconds=timing(costs[1:]),
                   all_mhe_updates_seconds=timing(costs), explicit_program_preparation_seconds=compilations,
                   optimizer_iteration_phase_seconds=timing([f['timing']['optimization_seconds'] for f in fits]),
                   gradient_pair_seconds=timing([e['value_gradient_seconds'] for f in fits
                                                for e in f['evaluation_history'] if e['phase'] == 'optimization']),
                   scan_deadlines_met=sum(v <= .1 for v in costs),
                   maximum_serial_solver_lag_seconds=max(lag), baseline=run['forward_profile'],
                   forward_history_seconds_including_compile=run['forward_seconds_including_compilation_and_checks'])
    outcome = dict(success=sum(f['success'] for f in fits), fits=38,
                   iterations_total=sum(f['iterations'] for f in fits),
                   calls_total=sum(f['function_evaluations'] for f in fits),
                   gtol_met=sum(f['projected_gradient_inf'] <= f['options']['gtol'] for f in fits),
                   invalid_trials=sum(len(f['invalid_trials']) for f in fits),
                   clipped_starts=sum(r['clipping']['clipped_count'] > 0 for r in records),
                   termination_reasons=sorted(set(f['message'] for f in fits)))
    scan_idx = np.flatnonzero(data['scheduled'] & (data['times'] >= 5.))
    observed = int(data['mask'][scan_idx].sum())
    corrected = int(arrays['mhe_corrections'].sum())
    born = int(arrays['mhe_births'].sum())
    np.testing.assert_array_equal(arrays['mhe_corrections'], (forward['statuses'][scan_idx] == UPDATED).sum(axis=1))
    assert born+corrected == observed
    association = dict(policy='known IDs, fixed within every optimization', correctness=1.,
                       supplied=observed, corrections=corrected, births=born,
                       correction_coverage=corrected/observed, consumed_fraction=(born+corrected)/observed,
                       incorrect=0, rejected=0)
    b, c = metrics['baseline'], metrics['mhe']
    table = [[label, f'{b[key]:.5f}', f'{c[key]:.5f}'] for label, key in (
        ('Position RMSE (m)', 'position_rmse_m'), ('Wrapped heading RMSE (rad)', 'heading_rmse_rad'),
        ('Matched landmark RMSE (m)', 'matched_landmark_rmse_m'))]
    table += [[label, f'{b["current_disturbance_rmse_v_omega"][i]:.5f}', f'{c["current_disturbance_rmse_v_omega"][i]:.5f}']
              for i, label in enumerate(('Current linear disturbance RMSE (m/s)', 'Current angular disturbance RMSE (rad/s)'))]
    counts = metrics['matched_map']['count_min_max']
    table += [
        ['Matched map IDs / 14; pooled coverage', f'{counts[0]}–{counts[1]}; {100*metrics["matched_map"]["coverage"]:.1f}%',
         f'{counts[0]}–{counts[1]}; {100*metrics["matched_map"]["coverage"]:.1f}%'],
        ['Known-association correctness / consumed', '100% / 100%', '100% / 100%'],
        ['Optimizer success; projected gtol met', '—', f'{outcome["success"]}/38; {outcome["gtol_met"]}/38'],
        ['Optimizer iterations / function calls', '—', f'{outcome["iterations_total"]} / {outcome["calls_total"]}'],
        ['Steady update mean / p95 (s)',
         f'{runtime["baseline"]["reported_scan_seconds"]["mean"]:.5f} / {runtime["baseline"]["reported_scan_seconds"]["p95"]:.5f}',
         f'{np.mean(costs[1:]):.3f} / {np.percentile(costs[1:],95):.3f}'],
        ['First MHE update incl. cold preparation (s)', '—', f'{costs[0]:.3f}']]
    files = make_figures(output, arrays, metrics, table)
    summary = dict(metrics=metrics, runtime=runtime, optimizer=outcome, association=association,
                   visibility={k: v for k, v in visible.items() if k != 'scans'},
                   validation=audit, tests=tests, figures=files, protected_files_unchanged=len(previous),
                   reporting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(output/'summary.json', summary)
    write_json(output/'validation.json', audit)
    markdown_table = '\n'.join('| '+' | '.join(row)+' |' for row in table)
    lines = [
        '# Continuous-visibility EKF versus moving-window MHE', '',
        f'Seed 7; one frozen static layout; **38 full-window fits**, projected starts only. '
        f'Position RMSE is {b["position_rmse_m"]:.5f} m (EKF) and {c["position_rmse_m"]:.5f} m (MHE). '
        'All accuracy metrics use the same 38 scheduled scans from 5.0 through 8.7 s. '
        'MHE improves both current-disturbance RMSEs but worsens position, heading, and matched-landmark RMSE. '
        'This is one deterministic comparison, not Monte Carlo evidence.', '',
        '## Geometry and configuration', '',
        f'The 14 static landmarks form seven pairs at ±1.8 m from stations along the driven arc. '
        f'The layout and immutable dataset were frozen before either estimator ran. '
        f'All 87 scans have {visible["visible_count_min_max"][0]}–{visible["visible_count_min_max"][1]} visible IDs; '
        f'empty scans: {visible["empty_scans"]}. Minimum bearing span: {visible["bearing_span_deg_min_max"][0]:.2f}°; '
        f'minimum best-triple adjacent separation: {visible["best_triple_gap_deg_min"]:.2f}°. '
        f'Visible ranges: {visible["landmark_range_m_min_max"][0]:.2f}–{visible["landmark_range_m_min_max"][1]:.2f} m. '
        'The pre-fit geometry thresholds were ≥3 visible IDs, ≥60° bearing span, and ≥20° best-triple adjacent separation. '
        f'Every comparison scan has at least {visible["minimum_repeated_ids_comparison"]} previously observed IDs.', '',
        'The unchanged sensor covers 0.2–6 m and 180°, with zero extrinsics, no occlusion or probabilistic missed detections. '
        'Visibility uses simulator truth before full-slot seeded measurement noise. '
        'Commands are [1 m/s, 0.2 rad/s], and injected disturbances [+0.15 m/s, −0.05 rad/s] start at t=0. '
        'Duration 8.75 s; cubic splines, M=4, L=5 s; RK4 0.025 s; scans every 0.1 s; capacity 16. '
        'The pose prior is diag(0.05², 0.05², (2°)²); range/bearing noise is diag(0.05², (1°)²); '
        'Qc=diag(0.01, 0.0025), with no stochastic truth process-noise injection. '
        'These match the prior window-policy constant case. [Configuration](configuration.json), '
        '[frozen input hashes/revision](frozen_inputs.json), [per-scan audit](visibility.json).', '',
        '## Paired results', '',
        '| Metric · common interval 5.0–8.7 s | EKF (B) | MHE (C) |', '| --- | ---: | ---: |', markdown_table, '',
        'Landmark RMSE pools matched active ID/time pairs in the original prior-anchored frame, without fitted alignment. '
        'Map coverage divides matched pairs by 14 layout IDs × 38 scans. '
        f'Known-ID updates consume {corrected} corrections and {born} births from {observed} supplied observations '
        f'in the comparison interval; correction coverage is {100*corrected/observed:.2f}% and total consumption is 100%. '
        'IDs convey association only; truth coordinates and disturbances never enter the estimator interfaces.', '',
        'The zero-disturbance forward EKF supplies full independent arrivals, including cross-covariances. '
        'Boundary observations belong to the arrival; replay uses only strictly later rows. '
        'Birth observations are consumed once and excluded from innovation cost. '
        'Only terminal optimized states and terminal spline evaluations enter causal plots and metrics. '
        'Before 5 s only the forward EKF is reported. All numerical equations, the innovation quadratic, '
        'bounds ±0.5, optimizer DEFAULT_OPTIONS, validity checks, and arrival policy are unchanged.', '',
        '![Trajectory and landmark map](trajectory_map.png)', '',
        '**A.** True/estimated trajectories and final maps at 8.7 s; dotted startup precedes MHE. '
        'The second panel enlarges the common trajectory interval with equal spatial scaling. '
        'Landmark crosses are truth; blue triangles/orange circles are EKF/MHE estimates. No uncertainty ellipses are shown.', '',
        '![Position and heading errors](pose_errors.png)', '',
        '**B.** Position norm and signed wrapped heading error at identical physical timestamps; RMSE excludes startup.', '',
        '![Current disturbance estimates](current_disturbances.png)', '',
        '**C.** Injected truth, EKF zero-input assumption, and the current MHE estimate from each window endpoint. '
        'No retrospective interior reconstruction is substituted.', '',
        '![Visibility and corrections](visibility_corrections.png)', '',
        '**D.** Distinct visible IDs, actual current-scan corrections, and births. '
        'Orange markers start at 5 s; they count endpoint-scan observations, not all corrections replayed in each window.', '',
        '![Compact metrics](metrics_table.png)', '',
        '**E.** Compact meeting table. All five figures also have vector PDF versions with matching basenames.', '',
        '## Runtime, validation, and limits', '',
        f'The first MHE update costs {costs[0]:.3f} s including cold program preparation. '
        f'The remaining 37 updates average {np.mean(costs[1:]):.3f} s (p95 {np.percentile(costs[1:],95):.3f} s). '
        f'Explicit trace/lower/compile totals are {compilations["trace_seconds"]:.3f} / '
        f'{compilations["lower_seconds"]:.3f} / {compilations["compile_seconds"]:.3f} s, nested inside these totals. '
        f'Total MHE update computation is {sum(costs):.3f} s. '
        f'The forward history takes {run["forward_seconds_including_compilation_and_checks"]:.3f} s including compilation and validation; '
        f'the separate dynamic-scan profile explicitly compiles in {runtime["baseline"]["explicit_compile_seconds"]:.3f} s. '
        'Its warm synchronized update timing excludes data preparation and history copies; MHE update timing includes '
        'window/basis/program preparation, checks, optimization, and final replay. Dataset generation, diagnostic profiling, '
        'covariance-summary audits, checkpoint writes, and plotting are excluded from MHE update timing. '
        'The host projection/clipping operation is outside the existing engine timer. These different timing boundaries are retained.', '',
        f'Fits report SciPy success in {outcome["success"]}/38 windows; projected-gradient gtol is met in '
        f'{outcome["gtol_met"]}/38; invalid trials: {outcome["invalid_trials"]}; clipped starts: {outcome["clipped_starts"]}/38. '
        f'Termination reasons: {outcome["termination_reasons"]}. '
        'All reference-gradient and candidate-validity checks remain active. '
        f'The 0.1 s scan deadline is met in {runtime["scan_deadlines_met"]}/38 fits. '
        f'A serial solve queue accumulates up to {max(lag):.2f} s of lag, even ignoring forward-filter latency. '
        'These estimates are causal in measurement timestamps, not available online by their scan deadlines. '
        'The first window starts at zero coefficients; later starts use the preserved projection and clipping. '
        'Programs are compiled cold on the first fit and reused; shifted coefficients are a separate warm-start mechanism.', '',
        'Continuous visibility removes observation gaps but does not prove input identifiability or guarantee improved accuracy. '
        'Lower innovation cost and solver success do not prove truth accuracy, first-order stationarity, or a global optimum. '
        'Any EKF covariance is conditional on fitted coefficients and excludes their uncertainty. '
        'This single in-family constant-disturbance run has overlapping windows and no statistical confidence intervals. '
        'No additional policy, seed, zero-start comparison, tuning, or runtime refactor was performed.', '',
        f'Saved-array verification passes for terminal states, current inputs, matched metrics, masks, births, '
        f'arrivals, frozen inputs, and unchanged optimizer settings. Tests: `{tests}`. '
        f'All {len(previous)} captured prior tracked files remain unchanged. '
        'The final full suite was not rerun: this task adds layout/reporting code only, and focused plus relevant '
        'existing estimator/accounting regressions were run. See [stdout](pytest_stdout.txt), '
        '[XML](pytest.xml), [validation](validation.json), and [summary](summary.json).', '',
        'One unchanged legacy regression fails its exact equality assertion when regenerating the archived **smooth** '
        'Stage 4C dataset: truth differs by at most 1.78e-15 and measurements by 5.33e-15. Constant data reproduce '
        'bit for bit, current repeated generation is exact, and masks/maps/covariances are unchanged. '
        'The same failure occurs in isolation. Historical records use macOS 14.7.6; this run uses macOS 27.2.1. '
        'A changed math/runtime environment is plausible, but its cause has not been isolated further. '
        'The legacy assertion, tolerances, source, and archived data were not changed. '
        'The other 52 tests in the combined run passed; the final eight scenario/reporting tests also pass. '
        'See [roundoff diagnosis](legacy_regeneration_diagnostic.json), [isolated failure](legacy_isolated_stdout.txt), '
        'and [final focused output](focused_stdout.txt).', '',
        '## Reproduction', '',
        f'Starting source revision: `{frozen["source_revision"]}`. '
        'Numerical-run source hashes and environment are in [run.json](run.json); '
        'the final reporting-source hash is in [summary.json](summary.json). '
        'The sibling uniform_development spline library is unchanged. '
        'Run from the repository root with the existing built extension:', '',
        '```sh',
        'export PYTHONPATH=build/bsplines_library',
        'export MPLCONFIGDIR=/tmp/bspline_mhe_mpl',
        'python3 -B -m benchmarks.continuous_visibility --prepare-only',
        'python3 -B -m pytest -q tests/test_continuous_visibility.py tests/test_moving_horizon.py tests/test_prepared_slam.py tests/test_slam_visibility.py tests/test_window_policies.py --junitxml=artifacts/continuous_visibility/pytest.xml -o junit_family=legacy',
        'python3 -B -m benchmarks.continuous_visibility',
        'python3 -B -m benchmarks.continuous_visibility --report-only',
        '```', '',
        'The final command reads checkpoints and never reruns optimization. A completed run is reused by default; '
        'partial fits are preserved and require inspection before resumption. '
        'For a fresh reproduction, pass `--output /tmp/continuous_visibility_reproduction` to the preparation/run commands. '
        'No previous artifact directory is overwritten. Final Monte Carlo, broader scenarios, nearest-neighbor '
        'comparisons and Victoria Park remain separate validation gates.', '']
    (output/'report.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(output/'report.md'), metrics=metrics, optimizer=outcome,
                          saved_array_checks=audit, tests=tests)), flush=True)
