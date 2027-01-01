"""Star layer invariants on native, signed and masked astronomical data."""
import json

import cv2
import numpy as np
import pytest

from starweave import separation


def _gauss(shape, x, y, sx, sy):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.exp(-.5*(((xx-x)/sx)**2 + ((yy-y)/sy)**2)).astype('f')


def test_wide_flat_star_taper_and_texture():
    y,x=np.mgrid[:301,:401]
    sky=(.12+.00013*x-.00008*y).astype('f')
    sky+=np.random.default_rng(1234).normal(0,.001,sky.shape)
    image=np.minimum(.95,sky+2.1*_gauss(sky.shape,200,150,7.,7.))
    base=separation.split(image,halo=0.,elongation=0.)
    layers=separation.split(image,elongation=0.)
    assert layers.info['cores']['count']==1
    r=np.hypot(x-200,y-150)
    assert abs(layers.starless-sky)[r<20].mean()<.003
    assert (layers.starless-sky)[r<20].max()<.018
    wing=(r>20)&(r<28)
    assert np.std((layers.starless-.00013*x+.00008*y)[wing])>.00045
    np.testing.assert_array_equal(base.starless[r>90],layers.starless[r>90])
    np.testing.assert_allclose(layers.starless+layers.stars,image,atol=1.e-7)


@pytest.mark.parametrize('value',[np.nan,1.1,-.001,True])
def test_strength_validation(value):
    for name in ('halo','elongation'):
        with pytest.raises(ValueError):
            separation.split(np.zeros((8,8),'f'),**{name:value})


def test_colored_elongated_stars_positive_cores_and_signed_ringing():
    image = np.full((180, 230, 3), -.02, dtype='f')
    color = [.46, .31, .19]
    image += _gauss(image.shape, 55, 72, 2.6, .94)[..., None]*color
    image[74, 55, 2] = -.04
    image[92, 88, 2] = -.04
    original = image.copy()
    layers = separation.split(image)
    np.testing.assert_array_equal(image, original)
    assert layers.starless.dtype == layers.stars.dtype == np.float32
    assert layers.starless.shape == layers.stars.shape == image.shape
    np.testing.assert_allclose(layers.starless + layers.stars, image, atol=1.e-7)
    np.testing.assert_allclose(layers.stars[72, 55], color, atol=.002)
    assert -.021 < layers.stars[74, 55, 2] < -.019
    assert layers.stars[92, 88, 2] == 0.
    assert np.max(layers.starless) < -.017
    assert 0. < layers.info['fraction'] < .1
    assert layers.info['stars'] == 1
    json.dumps(layers.info, allow_nan=False)


def test_saturated_and_zero_background_mono():
    profile = _gauss((168, 160), 80, 84, 2.5, 2.5)
    image = np.minimum(profile, .2)
    layers = separation.split(image)
    assert np.max(layers.starless) < .001
    assert layers.stars[84, 80] == pytest.approx(.2, abs=1.e-4)
    np.testing.assert_allclose(layers.starless + layers.stars, image, atol=1.e-7)


def test_leave_smooth_dust_and_noise_alone():
    y, x = np.mgrid[:240, :290]
    sky = -.05 + .0003*x + .12*_gauss(x.shape, 98, 127, 22, 17)
    sky -= .02*np.exp(-((x + .4*y-248.)/8.)**2)
    layers = separation.split(sky)
    np.testing.assert_array_equal(layers.starless, sky.astype('f'))
    assert not np.any(layers.stars)
    noise = np.random.default_rng(16).normal(0., .002, sky.shape)
    assert separation.split(noise).info['fraction'] < .004


def test_dense_field_preserves_underlying_nebula_and_dust_at_two_exposures():
    rng = np.random.default_rng(3)
    y, x = np.mgrid[:430, :520].astype('f')
    sky = .08+.03*np.exp(-((x-270)**2+(y-155)**2)/3800.)-.018*np.exp(-((1.6*x-y-200)/14)**2)
    sky += rng.normal(0., .00025, x.shape)
    sources = np.zeros_like(x)
    sources[rng.integers(8, 422, 1600), rng.integers(8, 512, 1600)] = rng.uniform(.2, .9, 1600)
    stars = cv2.GaussianBlur(sources, (9, 9), 1.3)
    for gain in (1., 65535.):
        layers = separation.split((sky+stars)*gain)
        assert np.std(sky-layers.starless/gain) < .1*np.std(stars)
        assert abs(np.mean(sky-layers.starless/gain)) < .0001
        assert layers.stars.sum()/gain == pytest.approx(stars.sum(), rel=.03)


def test_halo_removal_when_multiple_rings_confirm_declining_wings():
    shape = 320, 320
    star = _gauss(shape, 155, 160, 1.7, 1.7) + .05*_gauss(shape, 155, 160, 17, 17)
    image = .1+star+np.random.default_rng(7).normal(0., .00001, shape)
    layers = separation.split(image)
    assert np.max(layers.starless) < .1002
    np.testing.assert_allclose(layers.starless + layers.stars, image, atol=2.e-7)


def test_strip_overlap_no_leak_from_protected_ground_or_bad_channels():
    rng = np.random.default_rng(43)
    shape = 720, 210
    image = rng.normal(.02, .00031, (*shape, 3)).astype('f')
    for x, y in [(40, 65), (106, 286), (70, 340), (120, 390), (92, 490), (90, 655)]:
        image += _gauss(shape, x, y, 1.5, 1.4)[..., None]*[.027, .054, .045]
    sky = np.arange(shape[0])[:, None] < 555+23*np.sin(np.arange(shape[1])/51.)
    image[84:96, 50:76, 0] = np.nan
    image[:, :7] = 0.
    image[~sky] = 800.
    whole = separation.split(image, sky)
    striped = separation.split(image, sky, rows=57)
    assert striped.info == whole.info
    assert striped.info['stars'] >= 5
    np.testing.assert_allclose(striped.stars, whole.stars, atol=1.e-7)
    np.testing.assert_array_equal(whole.starless[~sky], image[~sky])
    np.testing.assert_array_equal(whole.starless[84:96, 50:76], image[84:96, 50:76])
    assert not whole.stars[~sky].any() and not whole.stars[:, :7].any()
    assert np.isfinite(whole.stars).all()
    image[~sky] = -400.
    other = separation.split(image, sky)
    np.testing.assert_array_equal(whole.starless[sky], other.starless[sky])


def test_wide_blurred_stars_do_not_overwrite_diffuse_peak():
    shape=(704,780)
    sky=.08+.06*_gauss(shape,390,352,41,49)
    image=sky+np.random.default_rng(11).normal(0.,.002,shape)
    for x in (80,230,530,690):
        for y in (95,267,460,610):
            image+=.03*_gauss(shape,x,y,7.,5.4)
    result=separation.split(image,rows=147)
    assert result.info['broad_candidates']>=12
    assert result.stars[95,80]>.018
    assert result.stars[352,390]==0.
    np.testing.assert_allclose(result.stars+result.starless,image,atol=1e-7)


def test_progress_cancellation_and_validation():
    a = np.zeros((48, 60))
    marks = []
    def check():
        if len(marks) > 1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        separation.split(a, progress=marks.append, check=check)
    with pytest.raises(ValueError):
        separation.split(a, sky=a.T)
    with pytest.raises(ValueError):
        separation.split(a[..., None])
    with pytest.raises(ValueError):
        separation.split(a, rows=-3)
