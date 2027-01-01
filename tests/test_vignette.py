import json

import numpy as np
import pytest

from starweave import vignette


def scene():
    h, w = 240, 360
    y, x = np.mgrid[:h, :w]
    x = (x+.5)/w
    y = (y+.5)/h
    radius = 2*np.hypot((x-.5)*w, (y-.5)*h)/np.hypot(w, h)
    return x, y, radius


def test_color_falloff_star_flux_and_milky_way():
    x, y, r = scene()
    band = .18*np.exp(-((x+y-1)/.06)**2)
    image = 1.+band[..., None]-r[..., None]**7*np.array([.2, .24, .34])
    image += np.random.default_rng(3).normal(0., .002, image.shape)
    image[::13, ::11] += [1., 2., 3.]
    image = image.astype('f')
    original = image.copy()
    model = json.loads(json.dumps(vignette.fit(image), allow_nan=False))
    assert model['reliable'] and not model['warning']
    assert model['after'] < .25*model['before']
    out = vignette.apply(image, model, 1.)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(out[r < .45], image[r < .45])
    clean = (r > .86) & (band < .01)
    assert np.all(np.median(abs(out[clean]-1.), axis=0)
                  < .2*np.median(abs(image[clean]-1.), axis=0))
    # Adding a point source after the measurement should preserve its flux.
    dim = image.copy()
    dim[13, 11] -= [1., 2., 3.]
    np.testing.assert_allclose(out[13, 11]-vignette.apply(dim, model, 1.)[13, 11],
                               [1., 2., 3.], atol=1.e-6)


def test_json_mono_tile_equivalence_and_blanks():
    _, _, r = scene()
    image = (-1.-.3*r**4).astype('f')
    image[:, :4] = 0.
    image[:3, :] = np.nan
    model = vignette.fit(image)
    assert model['reliable']
    full = vignette.apply(image, model, .8)
    assert full.dtype == np.float32 and np.nanmax(full) == 0.
    np.testing.assert_array_equal(image[:, :4], full[:, :4])
    np.testing.assert_array_equal(image[:3], full[:3])
    strips = [vignette.apply(image[i:i+37], model, .8, top=i, shape=image.shape)
              for i in range(0, len(image), 37)]
    np.testing.assert_array_equal(np.vstack(strips), full)
    crop = np.s_[17:121, 212:338]
    np.testing.assert_array_equal(vignette.apply(image[crop], model, .8, top=17, left=212,
                                                 shape=image.shape), full[crop])
    # The center of each 3x3 block maps to the corresponding preview center.
    preview = vignette.apply(image[1::3, 1::3], model, .8)
    np.testing.assert_array_equal(preview, full[1::3, 1::3])


def test_horizon_excludes_bright_ground_and_rejects_plane():
    x, y, r = scene()
    sky = y < .56
    data = 1.-.2*r**6
    a = vignette.fit(np.where(sky, data, 100.), sky)
    b = vignette.fit(np.where(sky, data, -100.), sky)
    assert a['reliable'] and a == b
    for tilt in (x, y):
        assert not vignette.fit(1.+tilt, sky)['reliable']


def test_rejects_sparse_coverage_gradient_and_compact_nebula():
    x, y, r = scene()
    for frame, sky in ((np.ones_like(x), None), (1.+x, None),
                       (1.+np.exp(-(r/.3)**2), None),
                       (1.+np.exp(-((x+y-1)/.13)**2), None),
                       (1.-r**4, (x < .5) & (y < .5)),
                       (1.-r**4, np.zeros_like(x, bool))):
        model = vignette.fit(frame, sky)
        assert not model['reliable'] and model['warning']
        np.testing.assert_array_equal(vignette.apply(frame, model, 1.), frame.astype('f'))


def test_invalid_inputs_and_cancellation():
    _, _, r = scene()

    def cancel():
        raise InterruptedError

    with pytest.raises(InterruptedError):
        vignette.fit(r, check=cancel)
    with pytest.raises(ValueError):
        vignette.fit(r, r[:2])
    model = vignette.fit(1.-r**4)
    assert model['reliable']
    with pytest.raises(ValueError):
        vignette.apply(r, model, -1.)
    with pytest.raises(ValueError):
        vignette.apply(r, model, 1., top=1, shape=r.shape)
    np.testing.assert_array_equal(vignette.apply(r, model, 0.), r.astype('f'))
