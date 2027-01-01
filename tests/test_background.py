"""Numeric regression tests for the linear extraction and the separate view."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from starweave import background as bg


def field():
    rng = np.random.default_rng(312)
    y, x = np.mgrid[:247, :369].astype('f')
    x /= 368
    y /= 246
    plane = np.stack([490+55*x+95*y, 480+70*x+75*y, 520+90*x+43*y], axis=-1)
    frame = plane+rng.normal(0, .5, plane.shape)
    frame += (63*np.exp(-((x-.42)**2+(y-.45)**2)/.004))[..., None]*[1., .41, .75]
    stars = np.zeros(x.shape, dtype='f')
    stars[rng.integers(0, 247, 320), rng.integers(0, 369, 320)] = rng.uniform(100, 600, 320)
    frame += gaussian_filter(stars, 1)[..., None]*[.56, .8, 1.1]
    return frame.astype('f'), plane


def test_gradient_preserves_stars_and_compact_nebula():
    a, plane = field()
    original = a.copy()
    s = bg.Settings(mode='sky')
    m = bg.fit(a, s)
    b = bg.render(a, m, s)
    err = b-(a-plane+m.anchor)
    assert np.percentile(abs(err), 98) < 1.5
    assert abs(np.median(err[106:116, 150:160, 0])) < 4.
    assert np.percentile(abs(np.diff(err, axis=0)), 99) < .15
    np.testing.assert_array_equal(a, original)
    np.testing.assert_array_equal(a, bg.render(a, m, replace(s, strength=0.)))
    local = bg.render(a, m, replace(s, color=0.))
    np.testing.assert_allclose(local[..., 0]-local[..., 2], a[..., 0]-a[..., 2], atol=.0001)
    half = bg.render(a, m, replace(s, strength=.5))
    np.testing.assert_allclose(half, (a+b)/2, atol=.0001)


@pytest.mark.parametrize('inverted', [True, False])
def test_ground_exact_and_display_bands_identical(inverted):
    a, _ = field()
    s = bg.Settings(mode=('inverted' if inverted else 'landscape'),
                    ridge=((0., .69), (.45, .54), (1., .72)))
    if inverted:
        s = replace(s, ridge=tuple((x, 1-y) for x,y in s.ridge))
    y = np.arange(len(a))[:, None]
    r = bg.find_boundary(a, s.mode, s.ridge)[0]
    ground = y <= r if inverted else y >= r
    a[ground] *= .3
    m = bg.fit(a, s)
    b = bg.render(a, m, s)
    np.testing.assert_array_equal(b[ground], a[ground])
    assert np.isnan(bg.render(a, m, s, kind='model')[ground]).all()
    lv = bg.levels(b, m)
    view = bg.presentation(b, m, lv, bits=16)
    baseline = bg.presentation(a, m, bg.levels(a, m), bits=16)
    np.testing.assert_array_equal(view[ground], baseline[ground])
    bands = [bg.presentation(b[i:i+37], m, lv, bits=16, top=i, shape=a.shape)
             for i in range(0, len(a), 37)]
    np.testing.assert_array_equal(np.concatenate(bands), view)


def test_nan_zero_borders_and_mono():
    a = field()[0][..., 0].copy()
    a[:5] = np.nan
    a[:, :10] = 0
    a[60, 50] = -32.
    m = bg.fit(a, bg.Settings(mode='sky'))
    b = bg.render(a, m)
    assert not np.shares_memory(a, b)
    assert b.shape == a.shape and np.all(b[:, :10] == 0)
    np.testing.assert_array_equal(np.isnan(b), np.isnan(a))
    assert b[60, 50] < 0 or np.isclose(b[60,50], a[60,50]+m.anchor-m.surface[78,44,0], atol=2)
    view = bg.presentation(b, m, bg.levels(b, m), bits=16)
    assert view.dtype == np.uint16 and view.shape == (*a.shape, 3)
    np.testing.assert_array_equal(view[..., 0], view[..., 2])
    assert view[:4, 11:].max() == 0


def test_crop_samples_and_cancellation():
    a, _ = field()
    s = bg.Settings(mode='sky', exclude=((.3,.6),), include=((.24,.6),))
    m = bg.fit(a, s)
    assert np.all(np.linalg.norm(m.samples-(.3,.6), axis=1) >= .045)
    assert m.info['user_samples'] == 1
    assert np.min(np.linalg.norm(m.samples-(.24,.6), axis=1)) < 1.e-6
    def stop():
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        bg.render(a, m, s, check=stop)
    with pytest.raises(InterruptedError):
        bg.fit(a, s, check=stop)
    with pytest.raises(ValueError):
        bg.fit(a, replace(s, strength=-1))
    with pytest.raises(ValueError):
        bg.fit(a, replace(s, include=((1.02, .1),)))


def test_diffuse_object_has_protected_plane_option():
    _, a = field()
    y, x = np.mgrid[-1:1:247j, -1:1:369j]
    nebula = 55.*np.exp(-(x*x+y*y)/.33)
    frame = (a+nebula[..., None]).astype('f')
    s = bg.Settings(mode='sky', diffuse=True)
    m = bg.fit(frame, s)
    b = bg.render(frame, m, s)
    observed = b[123,184]-np.mean(b[[0,-1],:][:,[0,-1]], axis=(0,1))
    np.testing.assert_allclose(observed, nebula[123,184]-nebula[0,0], atol=.05)
    assert m.info['algorithm'] == 'robust plane'


def test_smooth_surface_across_tile_boundaries_no_barcode():
    y, x = np.mgrid[:480, :830].astype('f')
    field = 103.+x*.17+np.exp(y/150)
    field[411:] = 52.
    s = bg.Settings(mode='landscape', ridge=((0, .857), (1., .857)))
    m = bg.fit(field, s)
    b = bg.render(field, m, s)
    high = np.diff((field-b)[10:405], 2, axis=1)
    assert np.percentile(abs(high), 99.9) < .02
    assert abs(np.diff(b, 2, axis=0)[[158,159,318,319]]).max() < .1
    assert np.std(b[10:360]) < 1.


def test_radial_opt_in_reduces_ring_and_yields_to_diffuse_mode():
    y, x = np.mgrid[:310, :500].astype('f')
    r = np.hypot(x-249.5, y-154.5)
    a = 800+x*.09+50.*np.exp(-.5*((r-92)/12)**2)
    s = bg.Settings(mode='sky')
    baseline = bg.render(a, bg.fit(a, s), s)
    radial = replace(s, radial=True)
    b = bg.render(a, bg.fit(a, radial), radial)
    assert b.std() < .35*baseline.std()
    assert not bg.fit(a, replace(radial, diffuse=True)).info['radial']


def test_shift_scale_invariance_and_sky_units():
    a, _ = field()
    s = bg.Settings(mode='sky')
    m = bg.fit(a, s)
    reduced = a/65536.
    n = bg.fit(reduced, s)
    np.testing.assert_allclose(bg.render(a, m, s), bg.render(reduced, n, s)*65536., atol=1.e-3)
