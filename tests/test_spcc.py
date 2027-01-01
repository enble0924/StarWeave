"""End-to-end aperture and XP regression tests using independent forward models."""
import json

import numpy as np
import pytest
from astropy.wcs import WCS

from starweave import spcc


def _field(monkeypatch, tmp_path, *, sigma=1.45, temperature=0):
    rng = np.random.default_rng(37)
    monkeypatch.setenv('STARWEAVE_PROFILE_DIR', str(tmp_path))
    wavelength = np.arange(336., 1021., 2.)
    lam = wavelength[:, None]
    qe = np.exp(-.5*((lam-[655., 552., 432.])/[29., 34., 26.])**2)*[.5, .9, .3]
    np.savetxt(tmp_path/'Test.csv', np.column_stack([lam, qe]), delimiter=',',
               header='wavelength_nm,R,G,B', comments='')
    xy = np.mgrid[38:509:60, 38:509:60].reshape(2, -1).T + rng.uniform(-.4, .4, (64, 2))
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [256., 256.]
    wcs.wcs.cdelt = [-.01, .01]
    wcs.wcs.crval = [.27, 36.]
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    ra, dec = wcs.all_pix2world(xy, 0).T
    temp = rng.uniform(3150., 14700., len(xy))
    spectrum = lam**-5/np.expm1(1.438776877e7/(lam*temp))
    spectrum *= rng.uniform(.5, 2., len(xy))*1e-15/spectrum[100]
    if temperature:
        white = lam**-5/np.expm1(1.438776877e7/(lam*temperature))
    else:
        white = lam**-2
    # Photon counts integrated independently of spcc._synthetic.
    from scipy.integrate import trapezoid
    rgb = np.stack([trapezoid(spectrum*lam*band[:, None], wavelength, axis=0)
                    / trapezoid(white*lam*band[:, None], wavelength, axis=0)
                    for band in qe.T], axis=1)
    rgb *= 100./np.median(rgb[:, 1])
    gains = np.array([1.38, 1., .76])
    image = rng.normal(0., .06, size=(531, 531, 3))
    image += np.linspace(7., 18., 531)[:, None, None] * [1.2, 1., .93]
    for (x, y), color in zip(xy, rgb):
        yy, xx = np.mgrid[int(y)-23:int(y)+24, int(x)-23:int(x)+24]
        psf = np.exp(-.5*((xx-x)**2+(yy-y)**2)/sigma**2)
        image[yy, xx] += psf[..., None]*color/gains
    catalog = dict(source_id=np.arange(len(xy), dtype=np.int64)+123456789012345678,
                   ra=ra, dec=dec, wavelength=wavelength, flux=spectrum.T)
    return image.astype('f'), wcs, catalog, xy, gains


@pytest.mark.parametrize('sigma,white,temperature', [(1.1, 'flat_fnu', 0), (2.3, 'solar', 5772.),
                                                      (3.9, 'daylight', 6500.)])
def test_aperture_recovers_known_gains(monkeypatch, tmp_path, sigma, white, temperature):
    image, wcs, catalog, xy, gains = _field(monkeypatch, tmp_path, sigma=sigma, temperature=temperature)
    # A subpixel WCS offset requires recentering at native scale.
    wcs.wcs.crpix += [1.1, -.8]
    before = image.copy()
    assert 'csv:Test' in spcc.profiles()
    fitted = spcc.fit(image, wcs, catalog, profile='csv:Test', white=white)
    np.testing.assert_allclose(fitted.gains, gains, rtol=.012)
    np.testing.assert_array_equal(image, before)
    assert fitted.info['matches'] == len(fitted.stars) >= 50
    assert fitted.info['held_out'] >= 8
    assert fitted.info['held_out_median'] < .025 < fitted.info['held_out_before']
    assert fitted.info['scatter'] < .015
    assert fitted.info['white_id'] == white and not fitted.info['approximate']
    assert np.max(np.min(np.linalg.norm(fitted.stars[:, None]-xy, axis=-1), axis=1)) < .30
    json.dumps(fitted.info, allow_nan=False)


def test_foreground_bad_pixels_clipping_outliers_and_missing_spectra(monkeypatch, tmp_path):
    image, wcs, cat, xy, gains = _field(monkeypatch, tmp_path)
    sky = np.indices(image.shape[:2])[0] < 390
    cat['flux'][0] = np.nan
    cat['flux'][1] = -cat['flux'][1]
    x, y = xy[2].astype(int)
    image[y, x, 0] = np.nan
    x, y = xy[3].astype(int)
    image[y-2:y+3, x-2:x+3, 1] = 500.
    for x, y in xy[[4, 9, 12, 19, 24]].astype(int):
        image[y-6:y+7, x-6:x+7, 0] *= 1.8
    result = spcc.fit(image, wcs, cat, sky=sky, profile='csv:Test')
    assert np.max(result.stars[:, 1]) < 390
    assert np.min(np.linalg.norm(result.stars[:, None]-xy[:4], axis=-1)) > 30
    assert result.info['rejected'] >= 3
    np.testing.assert_allclose(result.gains, gains, rtol=.012)


def test_refuse_invalid_inputs_and_scrambled_catalog(monkeypatch, tmp_path):
    image, wcs, cat, xy, _ = _field(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match='RGB'):
        spcc.fit(image[..., 0], wcs, cat)
    with pytest.raises(ValueError):
        spcc.fit(image, wcs, cat, np.zeros(image.shape[:2], bool))
    with pytest.raises(ValueError):
        spcc.fit(image, wcs, dict(cat, source_id=np.ones(len(xy))))
    with pytest.raises(ValueError, match='스펙트럼'):
        spcc.fit(image, wcs, dict(cat, wavelength=cat['wavelength']+1))
    with pytest.raises(ValueError):
        spcc.fit(image, wcs, dict(cat, flux=np.roll(cat['flux'], 13, axis=0)), profile='csv:Test')
    wcs.wcs.crpix += 13
    with pytest.raises(ValueError):
        spcc.fit(image, wcs, cat)


def test_cancellation(monkeypatch, tmp_path):
    image, wcs, cat, _, _ = _field(monkeypatch, tmp_path)
    calls = []
    def cancel():
        calls.append(1)
        if len(calls) == 4:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        spcc.fit(image, wcs, cat, check=cancel)


def test_candidate_indices_keep_original_rows_and_sample_whole_sky(monkeypatch, tmp_path):
    image, wcs, cat, xy, gains = _field(monkeypatch, tmp_path)
    cat['ra'][0] += 27.
    cat['dec'][7] += 20.
    sky = np.indices(image.shape[:2])[0] < 400
    idx = spcc.candidate_indices(image, wcs, cat['ra'], cat['dec'], sky, limit=22)
    assert len(np.unique(idx)) == 22 and 0 not in idx and 7 not in idx
    assert xy[idx, 1].max() < 400 and np.ptp(xy[idx], axis=0).min() > 240
    selection = {k: v if k == 'wavelength' else v[idx] for k, v in cat.items()}
    result = spcc.fit(image, wcs, selection, sky=sky, profile='csv:Test')
    np.testing.assert_allclose(result.gains, gains, rtol=.012)


def test_installed_profile_units_and_no_implicit_fallback(tmp_path, monkeypatch):
    samples = [3360., 4200., 5300., 6700., 10200.]
    rows = [dict(type='OSC_SENSOR', model='Test D750', channel=name,
                 wavelength=dict(value=samples, units='angstrom'),
                 values=dict(value=curve, range=100.))
            for name, curve in [('BLUE', [0, 85, 15, 0, 0]), ('RED', [0, 0, 20, 80, 0]),
                                ('GREEN', [0, 2, 90, 10, 0])]]
    (tmp_path/'Probe.json').write_text(json.dumps(rows), encoding='utf8')
    monkeypatch.setattr(spcc, '_directories', lambda: [tmp_path])
    assert spcc.suggest_profile('D750') == 'osc:Probe'
    assert spcc.suggest_profile('D75') == 'generic'
    qe, info = spcc._response('osc:Probe')
    assert not info['approximate']
    np.testing.assert_allclose(qe[(530-336)//2], [.20, .9, .15])
    with pytest.raises(ValueError):
        spcc._response('osc:Missing')
    with pytest.raises(ValueError):
        spcc._response('csv:../../outside')
