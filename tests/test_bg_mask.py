"""Sky/ground boundaries with independent synthetic terrain and sky-only controls."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from starweave.bg_mask import find_boundary, find_ridge


def _night(h=512, w=800, seed=107):
    rng = np.random.default_rng(seed)
    y, x = np.indices((h, w))
    a, b = x/w, y/h
    sky = .09 + .008*a + .06*b*b - .013*((a-.5)**2 + (b-.55)**2)
    sky += .056*np.exp(-((a-.50-.08*np.sin(8*b))/.12)**2)
    sky += rng.normal(0., .0013, sky.shape)
    stars = np.zeros_like(sky)
    stars[rng.integers(0, h, 400), rng.integers(0, w, 400)] = rng.uniform(.1, 3., 400)
    sky += ndi.gaussian_filter(stars, 1.1)
    return sky.astype(np.float32)


def _scape(h=512, w=800):
    sky = _night(h, w)
    y, x = np.indices((h, w))
    t = x[0]/w
    ridge = h*(.77 - .17*np.exp(-((t-.58)/.115)**2) - .035*np.cos(14*t) + .012*np.sin(40*t))
    # A faint distant range in front of a dark steep range, with lamps and a
    # distinct stripe of cloud just above the skyline.
    sky += .035*np.exp(-((y/h - .51 - .03*x/w)/.015)**2)
    ground = .028 + .008*x/w + .01*np.sin(8*y/h)
    ground[:, :w//3] += .062
    ground[y > ridge + h*.054] *= .4
    ground += .45*np.exp(-((x-.21*w)/(.028*w))**2-((y-.84*h)/(.016*h))**2)
    mix = np.clip(y-ridge+.5, 0., 1.)
    result = ndi.gaussian_filter(sky*(1.-mix) + ground*mix, .85)
    return result.astype(np.float32), ridge


@pytest.mark.parametrize('shape', [(512, 800), (1280, 1910), (860, 524)])
def test_auto_skips_lower_terrain_and_light_streaks(shape):
    image, truth = _scape(*shape)
    original = image.copy()
    ridge, flip = find_boundary(image)
    assert not flip and ridge.shape == (shape[1],)
    assert ridge.dtype.kind == 'f' and np.all(np.isfinite(ridge))
    assert np.median(abs(ridge-truth)) < 1.5
    assert np.percentile(abs(ridge-truth), 95) < 4.
    assert np.max(abs(np.diff(ridge, n=2))) < 1.5
    np.testing.assert_array_equal(image, original)


def test_auto_recognizes_upper_ground_in_inverted_fits():
    image, truth = _scape(544, 790)
    rgb = np.stack([image*.9, image, image*1.1], axis=-1)[::-1]
    ridge, flipped = find_boundary(rgb)
    assert flipped
    assert np.percentile(abs(ridge - (len(image)-1-truth)), 95) < 4.
    forced, inverted = find_boundary(rgb, 'inverted')
    assert inverted
    np.testing.assert_allclose(forced, ridge, atol=.05)
    assert find_ridge(rgb, 'sky') is None


@pytest.mark.parametrize('defect', ['black', 'nan', 'offset', 'vignette', 'nebula', 'dark-cloud', 'bright-cloud'])
def test_auto_rejects_sky_artifacts(defect):
    image = _night()
    h, w = image.shape
    y, x = np.indices(image.shape)
    if defect in ('black', 'nan', 'offset'):
        fill = {'black': 0., 'nan': np.nan, 'offset': 1e-6}[defect]
        image[(y < 30 + x*.06) | (y > h - 47 - x*.11)] = fill
    elif defect == 'vignette':
        image *= np.exp(-3.5*((x/w-.5)**2+(y/h-.5)**2))
    elif defect == 'nebula':
        image += .36*np.exp(-((x/w-.6)/.42)**2-((y/h-.55)/.1)**2)
    else:
        cloud = ((y/h > .42 + .04*x/w) & (y/h < .54 + .04*x/w))
        image += ndi.gaussian_filter(cloud.astype(float), .85)*(-.065 if defect == 'dark-cloud' else .19)
    assert find_boundary(image) == (None, False)


def test_manual_control_points_override_detection_and_preserve_shape():
    image = np.zeros((501, 1001))
    points = [(0.7, .7), (.6, .25), (.2, .8), (.9, .6)]
    ridge = find_ridge(image, points=points)
    assert ridge.min() >= 125. and ridge.max() <= 400.
    np.testing.assert_allclose(ridge[[0, 200, 600, 700, 900, 1000]], [400, 400, 125, 350, 300, 300])
    inverted, flip = find_boundary(image, 'inverted', points)
    assert flip
    np.testing.assert_allclose(inverted, ridge)
    straight = find_ridge(image, 'landscape', [(0., .1), (1., .8)])
    np.testing.assert_allclose(straight, np.linspace(50., 400., 1001))


def test_soft_silhouette_on_small_preview():
    y, x = np.indices((180, 320))
    ridge = 122 - 16*np.cos(x[0]/32.)
    image = np.where(y < ridge, .11 + .004*y/180, .018)
    image = ndi.gaussian_filter(image, 1.2)
    result = find_ridge(image)
    assert result is not None and np.median(abs(result-ridge)) < 1.5


def test_native_ribbon_tracks_fine_structure_without_column_jumps():
    h, w = 950, 3650
    x = np.arange(w)
    y = np.arange(h)[:, None]
    # Rounded summits with small undulations lost on a reduced preview. A
    # partial pixel gets the appropriate fraction of sky and ground light.
    truth = h*(.69-.075*np.cos(10*x/w)-.035*np.sin(28*x/w)) + 1.7*np.sin(x/5.4)
    image = .018 + .1*np.clip(truth+.5-y, 0., 1.)
    image = ndi.gaussian_filter(image, 1.25).astype(np.float32)
    image += np.random.default_rng(51).normal(0., .002, image.shape)
    result = find_ridge(image)
    assert np.median(abs(result-truth)) < .18
    assert np.percentile(abs(result-truth), 95) < .4
    assert np.max(abs(np.diff(result, n=2))) < .25
    manual = find_ridge(image, points=[(0., .7), (1., .7)])
    np.testing.assert_allclose(manual, .7*(h-1))


def test_invalid_manual_input_and_failed_forced_landscape():
    flat = np.ones((256, 320), np.float32)
    for mode in ('landscape', 'inverted', 'bad'):
        with pytest.raises(ValueError):
            find_boundary(flat, mode)
    for points in ([(.4, .5)], [(0., .45), (0., .8)], [(0., np.nan), (.9, .8)],
                   [(0., .5), (1.05, .2)], [(0., .5, .1), (1., .2, .4)]):
        with pytest.raises(ValueError):
            find_boundary(flat, points=points)
