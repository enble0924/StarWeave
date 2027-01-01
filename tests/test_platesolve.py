"""Astrometric controls use independent pixel coordinates and tangent-plane WCS."""
import json

import numpy as np
import pytest
from astropy.wcs import Sip, WCS

from starweave.platesolve import Solution, from_wcs, refine, solve, solve_catalog


def _model(shape, center, fov, angle, reflected):
    h, w = shape
    t = np.deg2rad(angle)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    scale = np.rad2deg(np.tan(np.deg2rad(fov/2)))*2/w
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [(w+1)/2., (h+1)/2.]
    wcs.wcs.crval = center
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.cd = scale*rot @ np.diag([-1 if reflected else 1, 1])
    return wcs


def _render(shape, xy, brightness, rng):
    h, w = shape
    y, x = np.indices(shape)
    data = .03 + .006*(y/h)**2 + .002*x/w + rng.normal(0., .00055, shape)
    for (cx, cy), value in zip(xy, brightness):
        i, j = round(cx), round(cy)
        if min(i, j, w-1-i, h-1-j) < 9:
            continue
        patch = np.s_[j-8:j+9, i-8:i+9]
        r2 = (x[patch]-cx)**2 + (y[patch]-cy)**2
        data[patch] += value*np.exp(-r2/(2*1.37**2))
    return data.astype('f')


def _check_projection(result, shape, truth, rng):
    h, w = shape
    xy = rng.uniform([10., 10.], [w-10., h-10.], (180, 2))
    controls = truth.all_pix2world(xy, 0)
    predicted = result.wcs.all_world2pix(controls, 0)
    assert np.sqrt(np.mean(np.sum((xy-predicted)**2, axis=1))) < .13
    assert result.info['matches'] == len(result.stars)
    assert result.info['validation_stars'] >= 3
    assert result.info['validation_rms_px'] < .5
    assert result.stars.shape[1] == 2
    json.dumps(result.info, allow_nan=False)


@pytest.mark.parametrize('reflected', [False, True])
def test_local_blind_acquisition_without_hint(reflected):
    from starweave.platesolve import _database
    rng = np.random.default_rng(173)
    shape = h, w = 920, 1320
    truth = _model(shape, (189.6, 48.8), 22.4, 39.5, reflected)
    # Render actual sky coordinates with a different detector and orientation.
    table = _database().star_table.astype(float)
    pixels = truth.all_world2pix(np.rad2deg(table[:, :2]), 0)
    live = ((pixels >= 12) & (pixels < [w-12, h-12])).all(axis=1)
    image = _render(shape, pixels[live], 1.4*10.**(-.22*table[live, 5]), rng)
    result = solve(image)
    _check_projection(result, shape, truth, rng)
    assert abs(result.info['fov']-22.4) < .05
    verified = from_wcs(image, WCS(truth.to_header()))
    _check_projection(verified, shape, truth, rng)


@pytest.mark.parametrize('reflected,angle', [(False, 91.), (True, -134.)])
def test_supplied_catalog_narrow_field_across_ra_wrap(reflected, angle):
    rng = np.random.default_rng(711)
    shape = h, w = 660, 900
    truth = _model(shape, (359.91, 71.), 2.4, angle, reflected)
    xy = rng.uniform([-100., -130.], [w+100., h+130.], (345, 2))
    catalog = truth.all_pix2world(xy, 0)
    stars = _render(shape, xy, np.geomspace(.52, .035, len(xy)), rng)
    mask = np.indices(shape)[0] < .86*h
    original = stars.copy()
    hint = dict(ra=.12, dec=70.91, fov=2.55)
    result = solve_catalog(stars, *catalog.T, hint, mask)
    _check_projection(result, shape, truth, rng)
    assert result.info['matches'] >= 90
    assert result.stars[:, 1].max() < .86*h
    np.testing.assert_array_equal(stars, original)
    with pytest.raises(ValueError):
        solve_catalog(stars, *catalog.T, dict(ra=175., dec=-20., fov=3.), mask)


def test_refine_perturbed_seed_and_reject_unrelated_field():
    rng = np.random.default_rng(19)
    shape = h, w = 710, 920
    truth = _model(shape, (12.6, -32.), 8., 21., True)
    seed = _model(shape, (12.62, -32.01), 8.007, 21.03, True)
    xy = rng.uniform([20., 20.], [w-20., h-20.], (180, 2))
    catalog = truth.all_pix2world(xy, 0)
    image = _render(shape, xy, rng.uniform(.03, .33, len(xy)), rng)
    a = Solution(seed, {}, np.empty((0, 2)))
    result = refine(image, a, *catalog.T)
    _check_projection(result, shape, truth, rng)
    wrong = truth.all_pix2world(rng.uniform([0., 0.], [w, h], (700, 2)), 0)
    with pytest.raises(ValueError):
        refine(image, a, *wrong.T)


def test_bad_hint_blank_and_cancellation():
    flat = np.ones((230, 310), np.float32)
    with pytest.raises(ValueError):
        solve(flat, hint={'ra': 110., 'dec': 110., 'fov': 4.})
    with pytest.raises(ValueError):
        solve(flat)
    with pytest.raises(ValueError):
        solve(flat, sky=np.zeros_like(flat, bool))
    with pytest.raises(ValueError):
        from_wcs(flat, WCS(naxis=2))

    def cancel():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        solve(flat, check=cancel)


def test_small_catalog_patch_verifies_but_cannot_replace_wide_angle_solution():
    rng = np.random.default_rng(933)
    shape = h, w = 820, 1200
    truth = _model(shape, (281., -14.), 70., 14.3, False)
    xy = rng.uniform([20., 20.], [w-20., h-20.], (570, 2))
    patch = np.all(np.abs(xy - [420., 280.]) < [198., 145.], axis=1)
    image = _render(shape, xy, rng.uniform(.05, .4, len(xy)), rng)
    catalog = truth.all_pix2world(xy[patch], 0)
    a = Solution(truth, {}, np.empty((0, 2)))
    result = refine(image, a, *catalog.T)
    assert result.wcs is truth
    assert result.info['matches'] > 35
    _check_projection(result, shape, truth, rng)


def test_wide_angle_recovery_predicts_unseen_distorted_stars():
    rng = np.random.default_rng(812)
    shape = h, w = 850, 1220
    center = (245., -14.)
    model = _model(shape, center, 51.3, -39., False)
    truth = model.deepcopy()
    a, b = np.zeros((2, 4, 4))
    a[3, 0] = a[1, 2] = b[2, 1] = b[0, 3] = .007/(w/2)**2
    truth.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    truth.sip = Sip(a, b, None, None, truth.wcs.crpix)
    xy = rng.uniform([20., 20.], [w-20., h-20.], (440, 2))
    catalog = truth.all_pix2world(xy, 0)
    image = _render(shape, xy, rng.uniform(.06, .4, len(xy)), rng)
    result = refine(image, Solution(model, {}, np.empty((0, 2))), *catalog.T)
    assert result.info['sip_degree'] >= 3
    _check_projection(result, shape, truth, rng)


def test_cd_and_rotated_pc_cdelt_have_identical_geometry():
    from starweave.platesolve import _footprint, _model_ok
    shape = (640, 900)
    truth = _model(shape, (359.9, -38.), 19., 88., True)
    header = truth.to_header()
    cdelt = np.array([-.023, .023])
    for i in range(2):
        header[f'CDELT{i+1}'] = cdelt[i]
        for j in range(2):
            header[f'PC{i+1}_{j+1}'] = truth.wcs.cd[i, j]/cdelt[i]
    pc = WCS(header)
    assert not pc.wcs.has_cd() and pc.wcs.has_pc()
    assert _model_ok(truth, shape) and _model_ok(pc, shape)
    np.testing.assert_allclose(pc.pixel_scale_matrix, truth.pixel_scale_matrix, atol=1e-12)
    np.testing.assert_allclose(_footprint(pc, shape), _footprint(truth, shape), atol=1e-9)


@pytest.mark.parametrize('failure', ['zero', 'nan', 'singular', 'galactic', 'sip', 'fold', 'reference'])
def test_invalid_geometry_is_rejected_before_photometry(failure):
    from starweave.platesolve import _model_ok
    shape = h, w = 320, 480
    model = _model(shape, (143., -19.), 12., 22., False)
    if failure == 'zero':
        model.wcs.cd = np.zeros((2, 2))
    elif failure == 'nan':
        model.wcs.crval = [np.nan, -19.]
    elif failure == 'singular':
        model.wcs.cd = [[1e-2, 1e-2], [1e-2, 1e-2]]
    elif failure == 'galactic':
        model.wcs.ctype = ['GLON-TAN', 'GLAT-TAN']
    else:
        a, b = np.zeros((2, 4, 4))
        a[3, 0] = np.nan if failure == 'sip' else -.7/(w/2)**2 if failure == 'fold' else 0.
        model.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
        model.sip = Sip(a, b, None, None, model.wcs.crpix+(5 if failure == 'reference' else 0))
    assert not _model_ok(model, shape)
    image = np.zeros(shape, np.float32)
    with pytest.raises(ValueError, match='FITS'):
        from_wcs(image, model)
    seed = Solution(model, {}, np.empty((0, 2)))
    with pytest.raises(ValueError, match='FITS'):
        refine(image, seed, np.arange(40.), np.arange(40.))


def test_cube_extracts_only_celestial_axes():
    from starweave.platesolve import _celestial, _footprint
    shape = (220, 320)
    cube = WCS(naxis=3)
    cube.wcs.ctype = ['RA---TAN', 'DEC--TAN', 'FREQ']
    cube.wcs.crval = [110., 39., 1e9]
    cube.wcs.cdelt = [-.017, .017, 1e3]
    cube.wcs.crpix = [160.5, 110.5, 1.]
    extracted = _celestial(cube, shape)
    assert extracted.pixel_n_dim == 2
    np.testing.assert_allclose(_footprint(extracted, shape)[:2], [110., 39.])


def test_native_detection_after_reduced_acquisition_fails(monkeypatch):
    from starweave import platesolve as plate, registration
    rng = np.random.default_rng(58)
    shape = h, w = 950, 2080
    truth = _model(shape, (189.6, 48.8), 22.4, 39.5, False)
    table = plate._database().star_table.astype(float)
    pixels = truth.all_world2pix(np.rad2deg(table[:, :2]), 0)
    live = ((pixels >= 12) & (pixels < [w-12, h-12])).all(axis=1)
    image = _render(shape, pixels[live], 1.4*10.**(-.22*table[live, 5]), rng)
    def insufficient(*args):
        raise ValueError('downsampled detection failed')
    monkeypatch.setattr(plate,'_centroids',insufficient)
    result = solve(image)
    assert result.info['native_detection']
    _check_projection(result, shape, truth, rng)
