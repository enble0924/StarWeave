"""Native star profile estimation and rejection of invalid global blur models."""
import json

import numpy as np
import pytest
from scipy.spatial import cKDTree

from starweave import psf
from starweave.psf import estimate, manual


def _scene(width, beta=None, bad=False, seed=122, count=60):
    rng = np.random.default_rng(seed)
    y, x = np.indices((395, 566))
    image = .06 + .012*x/566 + .021*y/395 + rng.normal(0., .00028, x.shape)
    centers = np.mgrid[27:545:50, 27:370:51].reshape(2, -1).T[:count]
    points = centers + rng.uniform(-.5, .5, centers.shape)
    widths = np.broadcast_to(width, (len(points),))
    good = []

    def add(cx, cy, intensity, sx, sy):
        ix, iy = round(cx), round(cy)
        region = np.s_[iy-19:iy+20, ix-19:ix+20]
        r2 = ((x[region]-cx)/sx)**2 + ((y[region]-cy)/sy)**2
        if beta:
            profile = (1.+4.*r2*(2**(1./beta)-1.))**(-beta)
        else:
            profile = np.exp(-4.*np.log(2.)*r2)
        image[region] += intensity*profile

    for i, ((cx, cy), fwhm) in enumerate(zip(points, widths)):
        kind = i % 10 if bad else 0
        if kind == 1:
            image[round(cy), round(cx)] = 1.
        elif kind == 2:
            add(cx, cy, 3., fwhm, fwhm)
        elif kind == 3:
            add(cx, cy, .3, 7., 1.65)
        elif kind == 4:
            add(cx, cy, .35, fwhm, fwhm)
            add(cx+7, cy, .26, fwhm, fwhm)
        else:
            add(cx, cy, rng.uniform(.055, .28), fwhm, fwhm)
            good.append([cx, cy])
    return np.minimum(image, 1.).astype(np.float32), np.asarray(good)


def _check_kernel(model):
    k = model.kernel
    assert k.dtype == np.float32 and np.isfinite(k).all()
    assert k.ndim == 2 and k.shape[0] == k.shape[1] <= 31
    assert len(k) % 2 and k.min() >= 0.
    np.testing.assert_allclose(k.sum(), 1., atol=2e-7)
    np.testing.assert_array_equal(k, k[::-1, ::-1])
    assert k[len(k)//2, len(k)//2] == k.max()
    assert model.info['matches'] == len(model.stars)
    json.dumps(model.info, allow_nan=False)


@pytest.mark.parametrize('width,beta', [(1.65, None), (3.25, None), (6.8, None),
                                        (3.8, 2.7), (5.2, 4.), (8.6, 2.9)])
def test_center_width_and_wings_on_native_stars(width, beta):
    frame, truth = _scene(width, beta)
    original = frame.copy()
    m = estimate(frame)
    _check_kernel(m)
    assert m.fwhm == pytest.approx(width, rel=.035)
    assert len(m.stars) >= 46
    d = cKDTree(truth).query(m.stars)[0]
    assert np.percentile(d, 95) < .05
    if beta:
        assert m.info['method'] == 'Moffat'
        assert m.info['beta'] == pytest.approx(beta, rel=.15)
    else:
        assert m.info['method'] == 'Gaussian'
    np.testing.assert_array_equal(frame, original)


def test_mask_and_joint_rejection_of_hot_clipped_trailed_and_blended_stars():
    frame, good = _scene(3.4, 3.2, bad=True)
    sky = np.indices(frame.shape)[0] < 300
    frame[316:] *= 5
    frame[:4, :] = np.nan
    rgb = frame[..., None]*np.array([.8, 1., .64], np.float32)
    original = rgb.copy()
    m = estimate(rgb, sky)
    _check_kernel(m)
    assert m.fwhm == pytest.approx(3.4, abs=.09)
    assert len(m.stars) >= 20 and m.stars[:, 1].max() < 300.
    assert cKDTree(good).query(m.stars)[0].max() < .15
    np.testing.assert_array_equal(rgb, original)


def test_refuse_unreliable_or_inconsistent_stars():
    sparse, _ = _scene(3.2, count=7)
    mixed, _ = _scene(np.tile([2.5, 6.5], 30))
    for frame in (np.zeros_like(sparse), sparse, mixed):
        with pytest.raises(ValueError):
            estimate(frame)
    with pytest.raises(ValueError):
        estimate(sparse, np.ones((7, 9), bool))


def test_search_fainter_candidates_when_bright_profiles_fail(monkeypatch):
    image = np.tile(_scene(3.1)[0], (2, 2))*65535.
    fit = psf._fit
    calls = 0

    def fitted(row):
        nonlocal calls
        calls += 1
        return None if calls <= 140 else fit(row)

    monkeypatch.setattr(psf, '_fit', fitted)
    model = estimate(image)
    assert calls > 140
    assert len(model.stars) >= 20
    assert model.fwhm == pytest.approx(3.1, abs=.05)


def test_manual_and_nonfinite_controls():
    for width in (1., 2.7, 6., 12.):
        m = manual(width)
        _check_kernel(m)
        assert m.fwhm == width and not m.info['automatic']
        assert m.stars.shape == (0, 2)
    for bad in (None, 'none', -.1, .99, 13., np.nan, np.inf):
        with pytest.raises(ValueError):
            manual(bad)


def test_cancellation():
    calls = []
    def check():
        calls.append(1)
        if len(calls) >= 4:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        estimate(_scene(3.)[0], check=check)
