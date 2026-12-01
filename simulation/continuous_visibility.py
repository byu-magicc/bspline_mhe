"""One static-map geometry, selected from truth before any estimator runs."""

from itertools import combinations

import numpy as np

from simulation.continuous_unicycle import analytical_unicycle
from simulation.moving_horizon import simulate_moving
from simulation.slam_window import visibility_geometry


MIN_VISIBLE = 3
MIN_BEARING_SPAN_DEG = 60.
MIN_TRIPLE_GAP_DEG = 20.


def arc_landmarks():
    """Seven station pairs, 1.8 m on either side of the constant-input arc.

    Stations extend beyond the end of the driven arc to retain forward views.
    Truth is used here only for experimental design, never for filtering.
    """
    stations = np.arange(.5, 12.6, 2.)
    centres = analytical_unicycle(stations, [0., 0., 0.], 1.15, .15)
    normal = np.column_stack((-np.sin(centres[:, 2]), np.cos(centres[:, 2])))
    return np.stack((centres[:, :2] + 1.8*normal,
                     centres[:, :2] - 1.8*normal), axis=1).reshape(-1, 2)


def audit_visibility(data, scheduled, sensor):
    """Audit noiseless geometry independently of recorded visibility masks.

    Useful separation is fixed a priori: span >=60 degrees, with a triple
    whose two adjacent bearing gaps are each >=20 degrees, on every scan.
    Repeated IDs are opportunities for corrections, not estimator outcomes.
    """
    indices = np.flatnonzero(scheduled)
    rows = []
    seen = set()
    for index in indices:
        clean, visible = visibility_geometry(data.truth[index], data.landmark_map, sensor)
        ids = np.flatnonzero(visible)
        bearings = np.sort(clean[visible, 1])
        gap = max((min(b-a, c-b) for a, b, c in combinations(bearings, 3)), default=0.)
        repeated = len(set(ids) & seen)
        seen.update(ids)
        rows.append(dict(time=float(data.times[index]), visible_ids=ids.tolist(),
                         visible_count=len(ids), repeated_id_count=repeated,
                         birth_opportunity_count=len(ids)-repeated,
                         bearing_span_deg=float(np.rad2deg(np.ptp(bearings))) if len(ids) else 0.,
                         best_triple_gap_deg=float(np.rad2deg(gap)),
                         bearings_deg=np.rad2deg(clean[visible, 1]).tolist(),
                         ranges_m=clean[visible, 0].tolist()))
        if not np.array_equal(data.mask[index], visible):
            raise ValueError('Recorded sensor mask differs from geometric visibility')
    if not rows:
        raise ValueError('No scheduled scans')
    if np.any(data.mask[~scheduled]) or np.any(data.measurements[~data.mask] != 0.):
        raise ValueError('Unscheduled or masked measurements must remain absent')
    counts = [r['visible_count'] for r in rows]
    spans = [r['bearing_span_deg'] for r in rows]
    gaps = [r['best_triple_gap_deg'] for r in rows]
    comparison = [r for r in rows if r['time'] >= 5.]
    all_ranges = [v for r in rows for v in r['ranges_m']]
    checks = dict(capacity=len(data.landmark_map) <= 16,
                  distinct_coordinates=len(np.unique(data.landmark_map, axis=0)) == len(data.landmark_map),
                  minimum_visibility=min(counts) >= MIN_VISIBLE,
                  bearing_span=min(spans) >= MIN_BEARING_SPAN_DEG,
                  separated_triple=min(gaps) >= MIN_TRIPLE_GAP_DEG,
                  repeated_comparison_observations=bool(comparison) and
                      min(r['repeated_id_count'] for r in comparison) >= MIN_VISIBLE,
                  static_map=bool(np.all(data.landmarks_at_times == data.landmark_map)))
    return dict(passed=all(checks.values()), checks=checks, scans=rows,
                scheduled_scan_count=len(rows), empty_scans=counts.count(0),
                visible_count_min_max=[min(counts), max(counts)],
                bearing_span_deg_min_max=[min(spans), max(spans)],
                best_triple_gap_deg_min=min(gaps),
                landmark_range_m_min_max=[min(all_ranges), max(all_ranges)] if all_ranges else None,
                minimum_repeated_ids_comparison=min((r['repeated_id_count'] for r in comparison), default=0),
                thresholds=dict(visible=MIN_VISIBLE, bearing_span_deg=MIN_BEARING_SPAN_DEG,
                                best_triple_gap_deg=MIN_TRIPLE_GAP_DEG))


def generate(cfg):
    """Reuse the validated simulator without changing sensor or noise rules."""
    data, scheduled, truth_check = simulate_moving(cfg)
    audit = audit_visibility(data, scheduled, cfg['sensor'])
    if not audit['passed']:
        raise ValueError(f'Geometry failed before estimation: {audit["checks"]}')
    return data, scheduled, truth_check, audit
