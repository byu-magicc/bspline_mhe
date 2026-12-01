"""Stage 1 only: original RTR reconstruction, disturbed truth and scan audits.

No coefficient optimization or estimator measurement updates are implemented.
All lengths retain the original source's undeclared native length unit.
"""

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np

from benchmarks.estimator_a import default_config, legacy_modules
from benchmarks.estimator_b import odometry_phases
from estimation.propagation import rk4_step
from simulation.continuous_unicycle import analytical_unicycle
from simulation.slam_window import visibility_geometry


STEPS = 200
DT = .1
MAX_STEP = .025
DISTURBANCE = np.array([.25, -.002])


def configuration():
    cfg = default_config(7, STEPS)
    field = legacy_modules().fieldSettings.field
    cfg.update(stage=1, units='original undeclared native length units; seconds; radians',
               total_duration_seconds=STEPS*DT, integration_step_seconds=MAX_STEP,
               measurement_interval_seconds=DT, degree=3, segments=4, window_length_seconds=5.,
               capacity=16, coefficient_bounds=[-.5, .5],
               disturbance_v_omega=DISTURBANCE.tolist(),
               disturbance_reason='0.25 native length units/s and -0.002 rad/s; -2.29 degrees accumulated in 20 s',
               phase_duration_fractions=[.25, .5, .25],
               landmark_coordinates=np.column_stack((field['markerPosX'], field['markerPosY'])).tolist(),
               sensor=dict(range_min=0., range_max=None, field_of_view_rad=float(np.pi),
                           translation_xy=[0., 0.], yaw_rad=0., max_observations=2,
                           ordering='original generator.markersInFov: absolute bearing after distance sorting',
                           occlusion=False, probabilistic_missed_detections=False),
               truth_process_noise='none; deterministic commanded inputs plus constant disturbance',
               estimator_process_noise='original independent RTR increment variances mapped to phase-specific Qc',
               measurement_noise='original beta standard deviations; seeded full-eight-slot Gaussian draws before selection',
               duration_evidence='both preserved Task 1 GIFs have 200 frames; exact PNG run length is not encoded; write-up also documents 500-step runs',
               approval='Stage 1 only; Stage 2 requires explicit user approval')
    return cfg


def original_commands(steps=STEPS):
    return legacy_modules().generator.generateMotion(np.arange(steps)*DT)


def original_reference(commands, initial=(180., 50., 0.)):
    state = np.asarray(initial, dtype=float)
    history = [state.copy()]
    for motion in commands:
        state = legacy_modules().generator.prediction(state, motion)
        history.append(state.copy())
    return np.asarray(history)


def integration_grid(commands, max_step=MAX_STEP):
    """Split each validated RTR phase, holding its input through its endpoint."""
    controls, durations, intensities = odometry_phases(commands, DT, configuration()['alphas'])
    times, values, noise, source = [0.], [], [], []
    for k in range(len(commands)):
        start = k*DT
        for phase in range(3):
            end = k*DT+sum(durations[:phase+1])
            count = int(round(durations[phase]/max_step))
            if count < 1 or not np.isclose(count*max_step, durations[phase], atol=1e-14, rtol=0):
                raise ValueError('maximum step must subdivide all RTR phases exactly')
            for edge in np.linspace(start, end, count+1)[1:]:
                times.append(float(edge))
                values.append(controls[k, phase])
                noise.append(intensities[k, phase])
                source.append((k, phase))
            start = end
        times[-1] = (k+1)*DT
    return np.asarray(times), np.asarray(values), np.asarray(noise), np.asarray(source)


def rk4_truth(initial, times, controls, disturbance):
    """Reuse the manual coupled JAX RK4, with zero covariance and spline input.

    The effective input here is simulator truth only. Future estimators receive
    controls without this constant addition. No spline is fitted or evaluated.
    """
    if not jax.config.x64_enabled:
        raise RuntimeError('Reconstruction requires JAX float64')
    initial = (jnp.asarray(initial, dtype=jnp.float64), jnp.zeros((3, 3)))
    disturbance = jnp.asarray(disturbance, dtype=jnp.float64)

    def run():
        def advance(state, row):
            t, dt, control = row
            result = rk4_step(state, t, dt, lambda stage_time: control+disturbance,
                              jnp.zeros((4, 7)), jnp.zeros(14), jnp.zeros((2, 2)))
            return result, result[0]
        _, history = jax.lax.scan(advance, initial,
                                  (jnp.asarray(times[:-1]), jnp.asarray(np.diff(times)), jnp.asarray(controls)))
        return jnp.concatenate((initial[0][None], history))
    result = jax.jit(run)()
    jax.block_until_ready(result)
    return np.asarray(result)


def analytical_truth(initial, times, controls, disturbance):
    """Independent exact constant-input flow on each held phase subdivision."""
    history = [np.asarray(initial, dtype=float)]
    for dt, control in zip(np.diff(times), controls):
        history.append(analytical_unicycle(dt, history[-1], *(control+disturbance)))
    return np.asarray(history)


def record_measurements(times, truth, cfg):
    """Original FOV, unlimited range, at most two IDs, original sorting code."""
    landmarks = np.asarray(cfg['landmark_coordinates'])
    scans = np.arange(1, cfg['steps']+1)*DT
    nodes = np.searchsorted(times, scans)
    np.testing.assert_allclose(times[nodes], scans, rtol=0, atol=1e-13)
    mask = np.zeros((len(times), 8), dtype=bool)
    measurements = np.zeros((len(times), 8, 2))
    ids = np.broadcast_to(np.arange(8, dtype=np.int64), mask.shape).copy()
    scheduled = np.zeros(len(times), dtype=bool)
    geometric = np.zeros_like(mask)
    clean_records = np.zeros_like(measurements)
    births = np.zeros_like(mask)
    corrections = np.zeros_like(mask)
    seen = set()
    rng = np.random.default_rng(cfg['seed'])
    R = np.diag(np.asarray(cfg['betas'])**2)
    selection_order = []
    for node in nodes:
        scheduled[node] = True
        clean, visible = visibility_geometry(truth[node], landmarks, cfg['sensor'])
        # This uses the actual original selection implementation and map.
        selected = legacy_modules().generator.markersInFov(truth[node], cfg['max_observations'], cfg['fov'])
        selection_order.append(selected.tolist())
        geometric[node] = visible
        assert np.all(visible[selected])
        noisy = clean+rng.multivariate_normal(np.zeros(2), R, size=8)
        noisy[:, 1] = (noisy[:, 1]+np.pi) % (2*np.pi)-np.pi
        mask[node, selected] = True
        measurements[node, selected] = noisy[selected]
        clean_records[node] = clean
        for identity in selected:
            (corrections if int(identity) in seen else births)[node, identity] = True
            seen.add(int(identity))
    # Fixed slots retain the source's ordering using a separate per-node ID row.
    # Gather observations into the first slots in that order for future replay.
    ordered_y = np.zeros_like(measurements)
    ordered_ids = np.zeros_like(ids)
    ordered_mask = np.zeros_like(mask)
    for node, selected in zip(nodes, selection_order):
        count = len(selected)
        ordered_y[node, :count] = measurements[node, selected]
        ordered_ids[node, :count] = selected
        ordered_mask[node, :count] = True
    return dict(scheduled=scheduled, scan_nodes=nodes, measurements=ordered_y,
                ids=ordered_ids, mask=ordered_mask, selected_by_id=mask,
                geometric_visible_by_id=geometric, clean_geometry=clean_records,
                birth_opportunity_by_id=births, correction_opportunity_by_id=corrections,
                measurement_covariance=R)


def scan_and_window_audit(times, records):
    """Geometry and known-ID accounting opportunities; no EKF is executed."""
    scans = records['scan_nodes']
    rows = []
    for node in scans:
        selected = np.flatnonzero(records['selected_by_id'][node])
        geometric = np.flatnonzero(records['geometric_visible_by_id'][node])
        bearings = records['clean_geometry'][node, selected, 1]
        separation = max((abs(a-b) for a, b in combinations(bearings, 2)), default=0.)
        rows.append(dict(time=float(times[node]), geometric_ids=geometric.tolist(), selected_ids=selected.tolist(),
                         recorded_order=records['ids'][node, records['mask'][node]].tolist(),
                         geometric_count=len(geometric), observed_count=len(selected),
                         births=int(records['birth_opportunity_by_id'][node].sum()),
                         corrections=int(records['correction_opportunity_by_id'][node].sum()),
                         selected_bearing_separation_deg=float(np.rad2deg(separation)),
                         selected_ranges=records['clean_geometry'][node, selected, 0].tolist(),
                         weak_geometry=bool(len(selected) < 2 or separation < np.deg2rad(10.))))
    windows = []
    for row in rows:
        if row['time'] < 5.:
            continue
        requested = [r for r in rows if r['time'] > row['time']-5.+1e-12 and r['time'] <= row['time']]
        windows.append(dict(end=row['time'], start=row['time']-5., scans=len(requested),
                            observations=sum(r['observed_count'] for r in requested),
                            corrections=sum(r['corrections'] for r in requested),
                            births=sum(r['births'] for r in requested),
                            distinct_ids=sorted({i for r in requested for i in r['selected_ids']}),
                            empty_scans=sum(r['observed_count'] == 0 for r in requested),
                            weak_scans=sum(r['weak_geometry'] for r in requested)))
    counts = [r['observed_count'] for r in rows]
    return dict(scans=rows, windows=windows, scheduled_scans=len(rows), full_window_fits=len(windows),
                observed_count_min_max=[min(counts), max(counts)],
                geometric_count_min_max=[min(r['geometric_count'] for r in rows), max(r['geometric_count'] for r in rows)],
                empty_scans=sum(c == 0 for c in counts),
                total_observations=sum(counts), births=sum(r['births'] for r in rows),
                corrections=sum(r['corrections'] for r in rows),
                weak_scans=sum(r['weak_geometry'] for r in rows),
                weak_definition='fewer than two selected landmarks, or selected bearing separation <10 degrees; diagnostic, not an observability test',
                minimum_window_distinct_ids=min(len(w['distinct_ids']) for w in windows),
                minimum_window_corrections=min(w['corrections'] for w in windows),
                maximum_window_empty_scans=max(w['empty_scans'] for w in windows))
