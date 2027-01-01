"""Known-transform and failure cases for stellar registration."""
import numpy as np
import pytest

from starweave.registration import StarField, detect, register


def transform(p, matrix):
    projected = np.column_stack((p, np.ones(len(p)))) @ matrix.T
    return projected[:, :2] / projected[:, 2:]


def sky_frame(xy, flux, seed, shape=(480, 640), noise=.001, sigma=1.35):
    rng = np.random.default_rng(seed)
    h, w = shape
    y, x = np.indices(shape)
    image = .05 + .003 * x / w + .006 * (y/h)**2 + rng.normal(0, noise, shape)
    for (cx, cy), intensity in zip(xy, flux):
        ix, iy = round(cx), round(cy)
        if 8 <= ix < w-8 and 8 <= iy < h-8:
            patch = np.s_[iy-7:iy+8, ix-7:ix+8]
            image[patch] += intensity * np.exp(-((x[patch]-cx)**2 + (y[patch]-cy)**2)/(2*sigma**2))
    # Cosmic rays and hot pixels are far brighter than most of the stars.
    image[rng.integers(0, h, 30), rng.integers(0, w, 30)] = .96
    return image.astype(np.float32)


@pytest.mark.parametrize('degrees,scale', [(0., 1.), (31., .925), (-91., 1.04), (171., .98)])
def test_detect_and_register_known_transform(degrees, scale):
    rng = np.random.default_rng(88)
    ref = rng.uniform((18, 18), (620, 460), size=(210, 2))
    stars = rng.uniform(.018, .35, len(ref))
    angle = np.deg2rad(degrees)
    m = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * scale
    truth = np.eye(3)
    truth[:2, :2] = m
    truth[:2, 2] = np.array([320., 240.]) - m @ [320., 240.] + [12.43, -9.35]
    mov = transform(ref, np.linalg.inv(truth))
    moving = sky_frame(mov, stars * rng.normal(.8, .1, len(ref)), 14)
    moving[:6, :] = np.nan
    reference = sky_frame(ref, stars, 11)
    copies = moving.copy(), reference.copy()
    a = detect(reference)
    b = detect(np.repeat(moving[..., None], 3, axis=2))
    fit = register(a, b, reference.shape)
    assert fit.matches >= 90
    assert fit.rms < .12
    np.testing.assert_allclose(transform(mov, fit.matrix), ref, atol=.04)
    np.testing.assert_array_equal(moving, copies[0])
    np.testing.assert_array_equal(reference, copies[1])
    assert 2.6 < a.fwhm < 3.45
    assert np.all(np.diff(a.flux) <= 0)
    residual = fit.reference_xy - transform(fit.moving_xy, fit.matrix)
    assert len(residual) == fit.matches
    assert np.sqrt(np.mean(np.sum(residual**2, axis=1))) == pytest.approx(fit.rms)


def field(xy):
    return StarField(xy, np.ones(len(xy)), 2.)


def test_reject_unrelated_or_tightly_clustered_stars():
    rng = np.random.default_rng(37)
    for count in (6, 10, 100, 1200):
        a, b = rng.uniform((0., 0.), (1500., 1200.), (2, count, 2))
        with pytest.raises(ValueError):
            register(field(a), field(b), (1200, 1500))
    clustered = a * .075 + 360.
    with pytest.raises(ValueError):
        register(field(clustered), field(clustered + 10), (1200, 1500))


def test_bad_pixels_and_foreground_cannot_drive_registration():
    rng = np.random.default_rng(21)
    p = rng.uniform((20, 20), (1000, 710), (350, 2))
    image = sky_frame(p, rng.uniform(.06, .3, len(p)), 10, (730, 1040))
    sky = np.indices(image.shape)[0] < 455
    image[450:454, 300:335] = np.inf
    field = detect(image, sky)
    assert len(field.xy) > 130
    assert field.xy[:, 1].max() < 455
    assert np.isfinite(field.flux).all()
    with pytest.raises(ValueError):
        detect(image, np.zeros_like(sky))
    with pytest.raises(ValueError):
        detect(sky_frame([], [], 11))


def test_projective_fit_with_missing_stars_and_moving_outliers():
    rng = np.random.default_rng(88)
    truth = np.array([[1.01, -.022, 24.3], [.013, .993, -6.3], [.000009, -.000006, 1.]])
    moving = rng.uniform((10., 10.), (1790., 1190.), (550, 2))
    ref = transform(moving, truth) + rng.normal(0, .075, moving.shape)
    ref[::7] = rng.uniform((0., 0.), (1800., 1200.), ref[::7].shape)
    fit = register(field(ref), field(moving), (1200, 1800))
    assert fit.rms < .15
    assert fit.matches > 440
    np.testing.assert_allclose(transform(moving, fit.matrix), transform(moving, truth), atol=.06)


def test_residual_map_uses_inverse_direction_and_predicts_unseen_stars():
    import json
    from starweave.registration import Alignment, fit_residual
    rng = np.random.default_rng(30)
    h, w = 1100, 1500
    matrix = np.array([[1.01, -.035, 14.], [.032, 1.01, -12.], [1e-5, -2e-6, 1.]])

    def distortion(p):
        x, y = (p / [(w-1)/2, (h-1)/2] - 1).T
        return np.column_stack((1.1*x*y + .7*x**2, -.8*x*y + .3*y**2))

    # Training stars cover the upper sky. A low-order correction must decay
    # outside that observed area instead of extrapolating through the foreground.
    ref = rng.uniform([5., 5.], [w - 5., h * .65], (1200, 2))
    mov = transform(ref, np.linalg.inv(matrix)) + distortion(ref) + rng.normal(0, .04, ref.shape)
    a = Alignment(matrix, len(ref), .6, ref, mov)
    model = fit_residual(a, (h, w))
    assert model is not None
    assert model.report['validation_rms_px'] < model.report['baseline_rms_px'] * .6
    json.dumps(model.report, allow_nan=False)
    unseen = rng.uniform([100., 100.], [w - 100., h * .59], (300, 2))
    residual = distortion(unseen) - np.column_stack(model.maps(*unseen.T))
    assert np.sqrt(np.mean(residual**2)) < .02
    xs = np.arange(w, dtype=np.float32)[None, :]
    ys = np.arange(50, dtype=np.float32)[:, None]
    dx, dy = model.maps(xs, ys)
    assert dx.dtype == dy.dtype == np.float32 and dx.shape == dy.shape == (50, w)
    np.testing.assert_array_equal(dx[13:], model.maps(xs, ys[13:])[0])
    np.testing.assert_array_equal(dy[13:], model.maps(xs, ys[13:])[1])
    for offset in model.maps(xs, h - 1 - ys):
        np.testing.assert_array_equal(offset, 0.)


def test_no_local_warp_from_unstructured_centroid_noise():
    from starweave.registration import Alignment, fit_residual
    rng = np.random.default_rng(38)
    ref = rng.uniform([20., 20.], [1430., 930.], (900, 2))
    mov = ref + rng.normal(0, .4, ref.shape)
    a = Alignment(np.eye(3), len(ref), .6, ref, mov)
    assert fit_residual(a, (960, 1480)) is None
    assert fit_residual(Alignment(np.eye(3), 35, .6, ref[:35], mov[:35]), (960, 1480)) is None


def test_faint_broad_trailed_stars_match_with_native_pixel_coordinates():
    rng = np.random.default_rng(143)
    shape = (840, 1240)
    positions = rng.uniform([32., 32.], [1190., 805.], (95, 2))
    flux = rng.uniform(.035, .16, len(positions))
    offset = np.array([17.43, -10.65])

    def exposure(points):
        image = rng.normal(.09, .003, shape)
        # A softly focused source drifts along one axis during the exposure.
        # No centroid has the narrow profile of a one-pixel cosmic ray.
        y, x = np.mgrid[-22:23, -22:23]
        for (cx, cy), peak in zip(points, flux):
            ix, iy = round(cx), round(cy)
            local = np.exp(-.5 * (((y + iy - cy)/3.8)**2 + ((x + ix - cx)/6.9)**2))
            image[iy-22:iy+23, ix-22:ix+23] += peak * local
        return image.astype('float32')

    a, b = detect(exposure(positions)), detect(exposure(positions + offset))
    assert a.fwhm > 6 and b.fwhm > 6
    fit = register(a, b, shape)
    assert fit.matches >= 55 and fit.rms < .55
    np.testing.assert_allclose(transform(positions + offset, fit.matrix), positions, atol=.4)


@pytest.mark.parametrize('widths', [(1.35, 1.9), (2.55, 2.55), (6.6, 3.8)])
def test_subpixel_centroids_on_sloping_sky_with_pixel_integration(widths):
    """Compare native coordinates to the injected sky, independently of registration."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(735)
    shape = (608, 864)
    y, x = np.indices(shape)
    image = .07 + .00016*x - .00007*y + rng.normal(0., .00085, shape)
    centers = np.mgrid[50:820:65, 50:570:65].reshape(2, -1).T
    positions = centers + rng.uniform(-4.5, 4.5, centers.shape)
    # Integrate a tilted profile across each detector pixel on a 3x3 subgrid.
    # Different fractional phases exercise the binned detector as well.
    offsets = np.mgrid[-1:2, -1:2].reshape(2, -1).T / 3.
    for (cx, cy), peak in zip(positions, rng.uniform(.06, .30, len(positions))):
        ix, iy = round(cx), round(cy)
        patch = np.s_[iy-26:iy+27, ix-26:ix+27]
        for ox, oy in offsets:
            dx, dy = x[patch] - cx + ox, y[patch] - cy + oy
            u = (.96*dx - .28*dy) / widths[0]
            v = (.28*dx + .96*dy) / widths[1]
            image[patch] += peak / 9 * np.exp(-.5*(u*u + v*v))
    found = detect(image.astype(np.float32))
    d, _ = cKDTree(found.xy).query(positions)
    assert np.sqrt(np.mean(d*d)) < .026
    assert np.percentile(d, 95) < .05


@pytest.mark.parametrize('contaminated', [False, True])
def test_alignment_survives_brightness_rank_changes_and_clutter(contaminated):
    rng = np.random.default_rng(238)
    shape = (1200, 1800)
    truth = np.array([[.952, -.205, 153.1], [.205, .952, -145.3], [0., 0., 1.]])
    moving = rng.uniform([20., 20.], [1780., 1180.], (1050, 2))
    ref = transform(moving, truth)
    usable = ((ref > 10.) & (ref < [1790., 1190.])).all(axis=1)
    ref, moving = ref[usable], moving[usable]
    ref += rng.normal(0., .10, ref.shape)
    if contaminated:
        # Bright clusters of unrelated sources occupy different parts of the frame.
        ref = np.vstack([rng.uniform([150., 40.], [630., 270.], (400, 2)), ref])
        moving = np.vstack([rng.uniform([1350., 770.], [1760., 1150.], (400, 2)), moving])
    else:
        ref = ref[::-1]
    result = register(field(ref), field(moving), shape)
    assert result.matches > 870
    unseen = rng.uniform([0., 0.], [1800., 1200.], (200, 2))
    error = transform(unseen, result.matrix) - transform(unseen, truth)
    assert np.sqrt(np.mean(np.sum(error**2, axis=1))) < .02


def test_coherent_centroid_contamination_does_not_bias_unseen_stars():
    rng = np.random.default_rng(325)
    truth = np.array([[1.01, -.022, 24.3], [.013, .993, -6.3], [.000009, -.000006, 1.]])
    moving = rng.uniform([30., 30.], [1730., 1150.], (700, 2))
    ref = transform(moving, truth) + rng.normal(0., .02, moving.shape)
    # A subset of blended stars has a small systematic shift, still inside
    # the matching radius. Compare the solution to independent control points.
    ref[::7] += [.26, -.21]
    fit = register(field(ref), field(moving), (1200, 1800))
    unseen = rng.uniform([20., 20.], [1770., 1170.], (300, 2))
    errors = transform(unseen, fit.matrix) - transform(unseen, truth)
    assert np.sqrt(np.mean(np.sum(errors**2, axis=1))) < .012
