"""Approved dataset preparation checks; no estimator run or optimization."""

import hashlib
import json

import jax
import numpy as np
import pytest

from benchmarks.rectangular_alternative_a import (APPROVED_DISTURBANCE, ESTIMATOR_FIELDS,
    SOURCE, approved_configuration, archive_bytes, array_hashes, generate, load_npz,
    run, verify_frozen)


@pytest.fixture(scope='module')
def prepared():
    with jax.experimental.enable_x64():
        return generate()


def test_only_approved_parameters_and_approval_metadata_change(prepared):
    cfg = prepared[0]
    previous = json.loads((SOURCE/'configuration.json').read_text())
    expected_changes = {'disturbance_v_omega', 'disturbance_reason', 'approval',
                        'dataset_variant', 'stage2_execution_approved'}
    changed = {key for key in cfg.keys() | previous.keys() if cfg.get(key) != previous.get(key)}
    assert changed == expected_changes
    assert cfg['disturbance_v_omega'] == [.45, -.005]
    assert cfg['seed'] == 7 and cfg['total_duration_seconds'] == 20.
    assert not cfg['stage2_execution_approved']
    assert cfg == approved_configuration()


def test_reference_commands_process_noise_and_prior_are_exactly_preserved(prepared):
    cfg, a, estimator, _, _ = prepared
    parent = load_npz(SOURCE/'dataset.npz')
    for name in ('times', 'controls', 'command_stages', 'phase_source',
                 'continuous_input_noise_spectral_density', 'landmark_map', 'nominal',
                 'original_nominal', 'original_commands', 'original_scan_times', 'measurement_covariance'):
        np.testing.assert_array_equal(a[name], parent[name])
    np.testing.assert_array_equal(estimator['initial_pose'], [180., 50., 0.])
    np.testing.assert_array_equal(estimator['initial_covariance'], np.eye(3)*1e-3)
    np.testing.assert_array_equal(a['disturbance_truth'], np.broadcast_to(APPROVED_DISTURBANCE, (801, 2)))
    np.testing.assert_allclose(a['truth'][:, 2]-a['nominal'][:, 2], -.005*a['times'], rtol=0, atol=1e-11)


def test_repeat_arrays_content_hashes_and_serialized_archives_are_identical(prepared):
    with jax.experimental.enable_x64():
        other = generate()
    assert prepared[0] == other[0] and prepared[3:] == other[3:]
    for index in (1, 2):
        for name, value in prepared[index].items():
            np.testing.assert_array_equal(value, other[index][name])
        assert array_hashes(prepared[index]) == array_hashes(other[index])
        first, repeated = archive_bytes(prepared[index]), archive_bytes(other[index])
        assert first == repeated
        assert hashlib.sha256(first).hexdigest() == hashlib.sha256(repeated).hexdigest()


def test_original_sensor_geometry_selection_and_neutral_masked_slots(prepared):
    cfg, a, _, audit, _ = prepared
    assert cfg['sensor']['range_max'] is None and cfg['sensor']['field_of_view_rad'] == np.pi
    assert cfg['max_observations'] == 2
    assert not a['mask'][~a['scheduled']].any()
    assert not a['measurements'][~a['mask']].any()
    for node in a['scan_nodes']:
        delta = a['landmark_map']-a['truth'][node, :2]
        bearing = (np.arctan2(delta[:, 1], delta[:, 0])-a['truth'][node, 2]+3*np.pi) % (2*np.pi)-np.pi
        eligible = np.flatnonzero(abs(bearing) <= np.pi/2)
        by_distance = eligible[np.argsort(np.linalg.norm(delta[eligible], axis=1))]
        selected = by_distance[np.argsort(abs(bearing[by_distance]))][:2]
        np.testing.assert_array_equal(a['ids'][node, a['mask'][node]], selected)
        assert a['mask'][node].sum() <= 2
    assert audit['observed_count_min_max'] == [2, 2] and audit['empty_scans'] == 0


def test_seed7_full_eight_slot_noise_policy_is_unchanged(prepared):
    _, a, _, _, _ = prepared
    rng = np.random.default_rng(7)
    for node in a['scan_nodes']:
        noise = rng.multivariate_normal(np.zeros(2), a['measurement_covariance'], size=8)
        noisy = a['clean_geometry'][node]+noise
        noisy[:, 1] = (noisy[:, 1]+np.pi) % (2*np.pi)-np.pi
        selected = a['ids'][node, a['mask'][node]]
        np.testing.assert_array_equal(a['measurements'][node, a['mask'][node]], noisy[selected])


def test_all_151_windows_and_exactly_once_first_id_accounting(prepared):
    _, a, _, audit, _ = prepared
    assert audit['scheduled_scans'] == 200 and audit['full_window_fits'] == 151
    assert audit['total_observations'] == 400
    assert audit['distinct_observed_ids'] == list(range(8))
    assert audit['births'] == 8 and audit['corrections'] == 392
    assert audit['all_windows_have_usable_measurements']
    assert not np.any(a['birth_opportunity_by_id'] & a['correction_opportunity_by_id'])
    for w in audit['windows']:
        assert w['scans'] == 50 and w['observations'] == 100
        assert w['births']+w['corrections'] == 100
        assert w['has_usable_measurements'] and w['corrections'] > 0
        rows = [r for r in audit['scans'] if r['time'] > w['start']+1e-12 and r['time'] <= w['end']]
        assert len(rows) == 50
        assert sum(r['corrections'] for r in rows) == w['corrections']


def test_future_estimator_archive_uses_allowlist_without_truth(prepared):
    _, a, estimator, _, _ = prepared
    assert tuple(estimator) == ESTIMATOR_FIELDS
    assert not {'truth', 'landmark_map', 'disturbance_truth', 'nominal', 'clean_geometry'} & estimator.keys()
    for name, value in estimator.items():
        np.testing.assert_array_equal(value, a[name])


def test_freeze_reuses_inputs_and_detects_tampering_without_stage2(tmp_path):
    with jax.experimental.enable_x64():
        run(tmp_path)
        saved = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
        run(tmp_path)
    assert saved == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    manifest = verify_frozen(tmp_path)
    assert manifest['dataset_preparation_approved'] and not manifest['stage2_execution_approved']
    assert manifest['coefficient_optimizations_executed'] == 0
    path = tmp_path/'configuration.json'
    path.write_text(path.read_text()+' ')
    with pytest.raises(AssertionError, match='configuration.json'):
        verify_frozen(tmp_path)
