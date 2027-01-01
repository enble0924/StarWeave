"""Independent simulations of relative stellar calibration in linear samples."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from starweave.stellar import analyze


def _field(seed=7, artifacts=True):
    rng = np.random.default_rng(seed)
    h, w = 490, 734
    cast = np.array([1.25, 1., .72])
    ground = np.array([.035, .205, .06])
    sky = np.arange(h)[:, None] < (355+25*np.sin(np.arange(w)/83.))
    y, x = np.indices((h, w))
    image = np.broadcast_to([.059, .037, .025], (h, w, 3)).copy()
    image += (.012*x/w + .007*y/h)[..., None]
    image += (.065*np.exp(-((x-359.)/68.)**2-((y-245.)/39.)**2))[..., None]*[1., .2, .3]
    image += rng.normal(0., .0009, image.shape)
    centers = np.mgrid[24:716:35, 24:315:36].reshape(2, -1).T
    centers = centers + rng.uniform(-.48, .48, centers.shape)

    def add(point, intensity, rgb=cast, sx=1.55, sy=1.55):
        cx, cy = point
        i, j = round(cx), round(cy)
        region = np.s_[j-12:j+13, i-12:i+13]
        profile = np.exp(-.5*(((x[region]-cx)/sx)**2+((y[region]-cy)/sy)**2))
        image[region] += intensity*profile[..., None]*rgb

    removed = []
    for i, (cx, cy) in enumerate(centers):
        p = cx, cy
        kind = i % 14 if artifacts else 0
        if kind == 1:
            # One saturated channel suffices to invalidate the star.
            add(p, .72, np.array([3., .87, .92]))
        elif kind == 2:
            add(p, .25)
            add((cx+7, cy-1.), .15, np.array([.3, .5, 2.2]))
        elif kind == 3:
            add(p, .18, sx=4.5, sy=.95)
        elif kind == 4:
            image[round(cy), round(cx)] = .97
        elif kind == 5:
            add(p, .002)
        elif kind == 6:
            add(p, .26, np.array([.36, 1., 2.5]))
        else:
            add(p, rng.uniform(.046, .41), cast*np.exp(rng.normal(0., .023, 3)))
            continue
        removed.append(p)
    image[~sky] = ground
    for cx in range(25, 710, 27):
        for cy in range(415, 475, 28):
            add((cx, cy), .22, np.array([.45, 1., 1.6]))
    image[:5] = np.nan
    return np.minimum(image, 1.).astype(np.float32), sky, cast, np.array(removed)


@pytest.mark.parametrize('scale', [1., 65535., .007])
def test_recover_cast_with_gradient_nebula_ground_and_bad_sources(scale):
    image, sky, cast, remove = _field()
    image *= scale
    original = image.copy()
    result = analyze(image, sky)
    assert result.reliable and len(result.stars) > 70
    assert result.gains[1] == 1.
    np.testing.assert_allclose(result.gains, 1./cast, rtol=.02)
    assert result.scatter < .08
    assert np.all(np.isfinite(result.background))
    assert result.stars.ndim == 2 and result.stars.shape[1] == 2
    x, y = (result.stars*(np.array(image.shape[1::-1])-1)).T
    assert np.all(sky[np.rint(y).astype(int), np.rint(x).astype(int)])
    nearest = cKDTree(remove).query(np.column_stack((x, y)))[0]
    assert np.min(nearest) > 12.
    np.testing.assert_array_equal(image, original)


def test_roi_changes_background_not_stellar_ratios():
    image, sky, _, _ = _field()
    h, w = sky.shape
    patch = np.s_[:h//5, :w//4]
    target = [.17, .13, .28]
    image[patch] = target
    image[16:22, 20:34] = .9
    auto = analyze(image, sky)
    roi = analyze(image, sky, (.24, .19, .01, .02))
    np.testing.assert_allclose(roi.background, target, atol=1e-6)
    assert np.max(abs(np.array(auto.background)-target)) > .1
    np.testing.assert_array_equal(roi.stars, auto.stars)
    assert roi.gains == auto.gains


def test_fallback_for_mono_dark_empty_and_sparse_fields():
    rng = np.random.default_rng(13)
    flat = np.full((259, 332), -.014, dtype='f')
    sparse = rng.normal(.02, .0005, (259, 332, 3)).astype('f')
    y, x = np.indices(flat.shape)
    for cx, cy in [(38, 55), (111, 124), (230, 155)]:
        sparse += .3*np.exp(-((x-cx)**2+(y-cy)**2)/5.)[..., None]
    for frame in (flat, flat[..., None], np.zeros_like(sparse), sparse):
        e = analyze(frame)
        assert not e.reliable and e.reason
        assert e.gains == (1., 1., 1.)
        assert np.isfinite(e.scatter) and np.isfinite(e.background).all()
        assert e.stars.shape[1:] == (2,)
        if frame is sparse:
            assert len(e.stars) == 3
        if frame.shape[-1] != 3:
            np.testing.assert_allclose(e.background, [-.014]*3)


def test_background_roi_errors_and_cancellation():
    image, sky, _, _ = _field()
    for roi in ((0., .9, 1., 1.), (0., 0., .001, .001), (0., 0., .5, np.nan), (0., .2, 3., .7)):
        with pytest.raises(ValueError):
            analyze(image, sky, roi)
    with pytest.raises(ValueError):
        analyze(image, sky[::2])
    with pytest.raises(ValueError):
        analyze(np.full((64, 100, 3), np.nan))
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        analyze(image, sky, check=check)


def test_untrusted_color_outliers_do_not_cause_large_gain():
    image, sky, _, _ = _field(artifacts=False)
    image[..., 2] *= .08
    result = analyze(image, sky)
    assert len(result.stars) > 80
    assert not result.reliable and result.gains == (1., 1., 1.)


def _identical_stars(count, rgb):
    image = np.full((360, 450, 3), [.08, .14, .11], dtype='f')
    y, x = np.mgrid[-11:12, -11:12]
    psf = np.exp(-(x*x+y*y)/4.8)
    for i in range(count):
        cy, cx = 40 + (i//9)*40, 51 + (i%9)*40
        image[cy-11:cy+12, cx-11:cx+12] += psf[..., None]*rgb[i % len(rgb)]
    return image


def test_repeated_peaks_are_usable_if_profiles_are_unclipped():
    image = _identical_stars(45, [[.30, .2, .16]])
    estimate = analyze(image)
    assert estimate.reliable and len(estimate.stars) == 45
    np.testing.assert_allclose(estimate.gains, [2./3, 1., 1.25], atol=1e-5)
    np.testing.assert_allclose(estimate.background, [.08, .14, .11], atol=1e-6)
    image -= np.array([.08, .14, .11], np.float32)
    np.testing.assert_allclose(analyze(image).background, [0.]*3, atol=1e-6)


def test_saturation_and_inconsistent_star_populations_use_unit_gains():
    saturated = np.minimum(1., _identical_stars(45, [[2.8, .2, .16]]))
    e = analyze(saturated)
    assert len(e.stars) == 0 and not e.reliable
    conflicting = _identical_stars(54, [[.56, .2, .10], [.10, .2, .56]])
    e = analyze(conflicting)
    assert not e.reliable and e.gains == (1., 1., 1.)
    assert len(e.stars) == 54 and e.scatter > .55
