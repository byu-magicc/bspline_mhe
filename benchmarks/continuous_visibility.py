"""One checkpointed seed-7 B/C comparison; no estimator or solver changes."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy

from benchmarks.milestone4c import covariance_summary
from benchmarks.milestone5b import profile_forward
from benchmarks.window_policy_comparison import save_replay
from estimation.moving_horizon import ForwardArrivals, MovingHorizonSLAM, ReplayData
from estimation.slam import create_state
from simulation.continuous_visibility import arc_landmarks, generate
from simulation.moving_horizon import true_disturbance


ROOT = Path('artifacts/continuous_visibility')
SOURCE_CONFIGURATION = Path('artifacts/window_policies/constant/configuration.json')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration():
    cfg = json.loads(SOURCE_CONFIGURATION.read_text())['configuration']
    cfg.update(landmark_coordinates=arc_landmarks().tolist(),
               observation_policy='true-pose forward-sensor gating on every positive 0.1 s scan',
               optimization_observations='t-L < observation_time <= t',
               arrival_policy='independent zero-disturbance forward EKF posterior at t-L',
               optimization_schedule='every scheduled scan with a full horizon',
               initialization='first window zero; thereafter integral projection then clipping',
               association='known IDs; no landmark truth in estimation')
    return cfg


def prepare(output):
    """Freeze geometry and noisy records before constructing either estimator."""
    output.mkdir(parents=True, exist_ok=True)
    if (output/'frozen_inputs.json').exists():
        verify_inputs(output)
        return
    if not (output/'before_sha256.json').exists():
        tracked = subprocess.check_output(['git', 'ls-files', '-z'], text=True).split('\0')
        write_json(output/'before_sha256.json', {name: sha256(Path(name)) for name in tracked
                                                if name and Path(name).is_file()})
    cfg = configuration()
    # Freeze the design before generating measurement noise, let alone fitting.
    layout = dict(coordinates_m=cfg['landmark_coordinates'], station_times_seconds=np.arange(.5, 12.6, 2.).tolist(),
                  lateral_offsets_m=[1.8, -1.8], design='static paired arc stations; no estimator outcomes used',
                  design_inputs=dict(speed_m_s=1.15, turn_rate_rad_s=.15))
    write_json(output/'layout.json', layout)
    write_json(output/'configuration.json', cfg)
    data, scheduled, truth_check, audit = generate(cfg)
    ids = np.broadcast_to(np.arange(len(data.landmark_map), dtype=np.int64), data.mask.shape)
    np.savez_compressed(output/'dataset.npz', **data._asdict(), scheduled=scheduled, ids=ids,
                        disturbance_truth=true_disturbance(data.times, 'constant'))
    write_json(output/'visibility.json', audit)
    write_json(output/'truth_validation.json', truth_check)
    files = ('layout.json', 'configuration.json', 'dataset.npz', 'visibility.json', 'truth_validation.json')
    write_json(output/'frozen_inputs.json', dict(
        source_revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_configuration=str(SOURCE_CONFIGURATION), source_configuration_sha256=sha256(SOURCE_CONFIGURATION),
        frozen_before_either_estimator=True,
        hashes={name: sha256(output/name) for name in files}))
    print(json.dumps({k: audit[k] for k in ('passed', 'scheduled_scan_count', 'visible_count_min_max',
        'empty_scans', 'bearing_span_deg_min_max', 'best_triple_gap_deg_min',
        'landmark_range_m_min_max', 'minimum_repeated_ids_comparison')}), flush=True)


def verify_inputs(output):
    frozen = json.loads((output/'frozen_inputs.json').read_text())
    for name, digest in frozen['hashes'].items():
        if sha256(output/name) != digest:
            raise ValueError(f'Frozen input changed: {name}')
    if not json.loads((output/'visibility.json').read_text())['passed']:
        raise ValueError('Visibility gate has not passed')


def run(output):
    prepare(output)
    if (output/'run.json').exists():
        return  # Reporting never refits a completed scenario.
    if list(output.glob('fit_*.json')):
        raise RuntimeError('Partial fits are preserved; inspect before explicitly resuming the experiment')
    cfg = json.loads((output/'configuration.json').read_text())
    with np.load(output/'dataset.npz') as archive:
        data = {k: archive[k] for k in archive.files}
    replay = ReplayData(data['times'], data['measurements'], data['ids'],
                        data['measurement_covariance'], data['mask'], data['scheduled'])
    initial = create_state(cfg['initial_pose'], cfg['arrival_covariance'], cfg['capacity'])
    start = time.perf_counter()
    forward = ForwardArrivals(replay, initial, lambda t: jnp.asarray(cfg['command_v_omega']),
                              cfg['continuous_input_noise_spectral_density_Qc'])
    forward_seconds = time.perf_counter()-start
    np.savez_compressed(output/'forward.npz', times=data['times'],
                        **{k: np.asarray(v) for k, v in forward.result.states._asdict().items()},
                        statuses=np.asarray(forward.result.observations.status),
                        slots=np.asarray(forward.result.observations.slot))
    forward_covariance = covariance_summary(forward.result.states)
    # Existing dynamic scan profiler, with exact saved-history comparisons.
    forward_profile = profile_forward(forward, cfg['window_length_seconds'])
    engine = MovingHorizonSLAM(forward, cfg['window_length_seconds'])
    records = []
    for index, row in enumerate(engine.run(modes=('projected',))):
        entry = row['fits']['projected']
        fit, result, window = entry['optimization'], entry['replay'], row['window']
        write_json(output/f'fit_{index:03d}.json', fit)
        save_replay(output/f'replay_{index:03d}.npz', result, window, np.asarray(fit['coefficients']))
        record = dict(time=row['time'], start=window.start,
                      window_preparation_seconds=row['window_preparation_seconds'],
                      **{k: v for k, v in entry.items() if k not in ('replay', 'optimization')},
                      covariance=covariance_summary(result.states),
                      requested_count=int(result.requested_count),
                      initializations=int(result.initialization_count), corrections=int(result.correction_count))
        records.append(record)
        write_json(output/'updates.json', records)
        write_json(output/'program_cache.json', engine.program_cache.diagnostics())
        print(json.dumps(dict(window=index+1, time=row['time'], iterations=fit['iterations'],
                              success=fit['success'], objective=fit['objective_final'],
                              update_seconds=entry['total_update_seconds'])), flush=True)
    assert len(records) == 38
    verify_inputs(output)
    write_json(output/'run.json', dict(
        completed=True, fits=len(records), methods=['baseline_b', 'projected_mhe_c'],
        forward_seconds_including_compilation_and_checks=forward_seconds,
        forward_profile=forward_profile, forward_covariance=forward_covariance,
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         jax=jax.__version__, platform=platform.platform(), devices=str(jax.devices()), precision='float64'),
        source_sha256={str(p): sha256(p) for folder in ('estimation', 'models', 'splines', 'simulation', 'benchmarks')
                       for p in Path(folder).glob('*.py')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    jax.config.update('jax_enable_x64', True)
    if args.prepare_only:
        prepare(args.output)
        return
    if not args.report_only:
        run(args.output)
    from benchmarks.continuous_visibility_report import report
    report(args.output)


if __name__ == '__main__':
    main()
