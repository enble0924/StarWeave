"""Independent stacking mask tests with overlapping ridges and transient clouds."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from starweave import terrain


def _nightscape(h, w):
    rng = np.random.default_rng(217)
    y, x = np.indices((h, w))
    u, v = x/w, y/h
    # A bright distant range and a stronger dark edge from a nearer hill.
    skyline = .66+.055*np.cos(8*u[0])-.03*np.sin(15*u[0])+.006*np.sin(71*u[0])
    foothills = skyline+.078+.014*np.sin(11*u[0])
    sky = .35+.27*v+.14*np.sin(4*u)**2
    cloud = .59*skyline.mean()+.012*np.sin(11*u)
    sky -= .14*np.exp(-((v-cloud)/.016)**2)
    sky += .19*np.exp(-((v-skyline+.056)/.064)**2)
    sky += .45*np.exp(-((v-skyline+.037)/.013)**2-((u-.24)/.008)**2)
    stars = np.zeros_like(sky)
    stars[rng.integers(0, h, 900), rng.integers(0, w, 900)] = rng.uniform(.1, 5., 900)
    sky += ndi.gaussian_filter(stars, 1.2)
    ground = .53-.36*u+.02*np.sin(7*v)
    ground[v >= foothills] = .065
    ground += 1.35*np.exp(-((v-.83)/.017)**2-((u-.25)/.021)**2)
    image = ndi.gaussian_filter(np.where(v < skyline, sky, ground), .9)
    image += rng.normal(0., .009, (h, w))
    return image.astype(np.float32), skyline*h


@pytest.mark.parametrize('shape,color,mode', [
    ((430, 720), False, 'landscape'),
    ((860, 524), True, 'auto'),
    ((1280, 1910), False, 'auto'),
])
def test_stack_protects_distant_range_and_skips_clouds(shape, color, mode):
    image, truth = _nightscape(*shape)
    if color:
        image = image[..., None]*np.array([.9, 1., 1.1], dtype='f')
    original = image.copy()
    ridge = terrain.horizon(image, mode)
    np.testing.assert_array_equal(image, original)
    assert ridge.shape == (shape[1],)
    assert np.percentile(abs(ridge-truth), 95) < 1.5
    ground = np.arange(shape[0])[:, None] >= truth
    assert not terrain.sky_mask(shape, ridge)[ground].any()
    # Simulate a neighboring frame displaced by alignment on stars. Both
    # mountain ranges should come from the reference without moving a pixel.
    aligned = np.roll(image, (6, -9), axis=(0, 1))
    mixed = aligned.copy()
    for top in range(0, len(image), 47):
        terrain.mix_foreground(mixed[top:top+47], image, ridge, top)
    np.testing.assert_array_equal(mixed[ground], original[ground])
    np.testing.assert_array_equal(mixed[:shape[0]//2], aligned[:shape[0]//2])


@pytest.mark.parametrize('defect', ['blank', 'nonfinite', 'bright cloud', 'dark cloud', 'zero border'])
def test_stack_avoids_false_horizons(defect):
    h, w = 310, 510
    y, x = np.indices((h, w))
    image = (17+.1*np.sin(x/100)+.2*y/h).astype('f')
    if defect == 'blank':
        image.fill(0)
    elif defect == 'nonfinite':
        image.fill(np.nan)
    elif defect == 'zero border':
        image[y >= .84*h-x*.035] = 0.
    else:
        cloud = (abs(y/h-.51-.013*np.cos(15*x/w)) < .048).astype('f')
        image += (19 if defect == 'bright cloud' else -7)*ndi.gaussian_filter(cloud, .9)
    assert terrain.horizon(image) is None
