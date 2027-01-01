"""Camera transform tests, independent of the local OSC database."""
import json

import numpy as np
import pytest

from starweave import camera_color, spcc


@pytest.fixture
def sensor(monkeypatch, tmp_path):
    monkeypatch.setenv('STARWEAVE_PROFILE_DIR', str(tmp_path))
    monkeypatch.setattr(spcc, '_directories', lambda: [])
    wave = spcc._GRID[:, None]
    response = np.exp(-.5*((wave-[600., 535., 468.])/[43., 39., 34.])**2)
    for name, scale in [('a', [.63, .85, .71]), ('b', [.18, .47, .52])]:
        np.savetxt(tmp_path/f'{name}.csv', np.column_stack((wave, response*scale)),
                   delimiter=',', header='wavelength_nm,R,G,B', comments='')
    return 'csv:a'


@pytest.mark.parametrize('white', ['flat_fnu', 'solar', 'daylight'])
def test_response_matches_spcc_counts_and_neutral(sensor, white):
    info = camera_color.derive(sensor, white)
    matrix = np.array(info['matrix'])
    np.testing.assert_allclose(matrix.sum(axis=1), 1., atol=1.e-12)
    assert np.linalg.cond(matrix) < 4.
    assert info['profile_id'] == sensor and info['white_id'] == white
    assert info['output_space'] == 'linear sRGB'
    json.dumps(info, allow_nan=False)
    np.testing.assert_allclose(matrix, camera_color.derive('csv:b', white)['matrix'], atol=1.e-12)

    # Compare the actual XP calibration path to the computed weights, on
    # stellar temperatures not used to train the color matrix.
    wave = spcc._GRID
    spectra = (wave/550.)**-5 / np.expm1(1.438776877e7 / (wave * np.array(
        [2856., 4200., 5772., 6500., 9800., 13000.])[:, None]))
    if white == 'flat_fnu':
        spectra = np.vstack((spectra, (wave/550.)**-2))
    idx = np.arange(len(spectra))
    catalog = dict(wavelength=wave, flux=spectra, ra=idx, dec=idx, source_id=idx)
    _, raw, _ = spcc._synthetic(catalog, sensor, white, lambda: None)
    weights, target = camera_color._weights(spcc._response(sensor)[0], white)
    np.testing.assert_allclose(raw, spectra @ weights, rtol=1.e-12)
    rgb = camera_color.apply(raw, matrix, 1., 0.)
    expected = spectra @ target
    neutral = {'flat_fnu': -1, 'solar': 2, 'daylight': 3}[white]
    np.testing.assert_allclose(rgb[neutral], 1., atol=1.e-6)
    np.testing.assert_allclose(expected[neutral], 1., atol=1.e-6)
    errors = [(v - expected) / expected.max(axis=1, keepdims=True) for v in (raw, rgb)]
    assert np.linalg.norm(errors[1]) < .35 * np.linalg.norm(errors[0])
    assert rgb[0, 0] > rgb[0, 1] > rgb[0, 2]
    assert rgb[-2, 0] < rgb[-2, 1] < rgb[-2, 2]


def test_strength_and_pivot_keep_hdr_and_mask(sensor):
    m = np.array(camera_color.derive(sensor, 'daylight')['matrix'])
    pivot = np.array([.12, .2, .15], 'f')
    data = np.array([pivot, pivot + 2., [3.6, 3.2, 2.9], [.3, np.nan, .8],
                     [np.inf, .3, .2], [-.1, -.1, -.1]], 'f')
    before = data.copy()
    off = camera_color.apply(data, m, 0., pivot)
    assert off.dtype == np.float32 and not np.shares_memory(off, data)
    np.testing.assert_equal(off, data)
    out = camera_color.apply(data, m, .4, pivot)
    np.testing.assert_allclose(out[:3], data[:3]+.4*(data[:3]-pivot)@(m-np.eye(3)).T)
    np.testing.assert_equal(out[3:5], data[3:5])
    np.testing.assert_equal(data, before)
    grey = np.array([-.05, 0., .15, 4.], 'f')[:, None].repeat(3, axis=1)
    np.testing.assert_equal(camera_color.apply(grey, m, 1., .23), grey)


def test_soft_gamut_guard_and_strip_equivalence(sensor):
    m = camera_color.derive(sensor, 'solar')['matrix']
    image = np.random.default_rng(17).uniform(.001, 3., (264, 513, 3)).astype('f')
    image[0, 0] = [-.1, 1.5, .8]
    full = camera_color.apply(image, m, 1., 0.)
    assert np.min(full[0, 0]) >= image[0, 0, 0]
    assert np.min(full[1:]) > 0. and np.max(full) > 3.
    parts = [camera_color.apply(strip, m, 1., 0.) for strip in np.array_split(image, 5)]
    np.testing.assert_array_equal(full, np.concatenate(parts))


def test_decline_unmeasured_and_unstable_profiles(sensor, monkeypatch):
    for profile in ('generic', 'broadband', 'csv:missing'):
        with pytest.raises(ValueError):
            camera_color.derive(profile, 'solar')
    with pytest.raises(ValueError):
        camera_color.derive(sensor, 'unknown')
    nm = spcc._GRID[:, None]
    for centers, width in [([540., 540., 540.], 40.), ([453., 532., 624.], 40.),
                           ([655., 550., 462.], 3.), ([862., 579., 480.], 38.)]:
        qe = np.exp(-.5 * ((nm - centers) / width)**2)
        monkeypatch.setattr(spcc, '_response',
                            lambda profile: (qe, dict(profile=profile, approximate=False)))
        with pytest.raises(ValueError):
            camera_color.derive(sensor, 'daylight')


def test_reject_corrupt_settings():
    rgb = np.ones((2, 2, 3))
    for bad in (np.eye(2), np.eye(3)*2., np.ones((3, 3))/3., np.eye(3)*np.nan):
        with pytest.raises(ValueError):
            camera_color.apply(rgb, bad, 1., .01)
    for strength, pivot in [(-.1, .1), (1.1, .1), (np.nan, .1), (1., [.1, .1]), (1., np.nan)]:
        with pytest.raises(ValueError):
            camera_color.apply(rgb, np.eye(3), strength, pivot)
    with pytest.raises(ValueError):
        camera_color.apply(np.ones((2, 2)), np.eye(3), 1., .1)
