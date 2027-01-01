"""Native overhanging foreground is independent of the one-dimensional ridge."""
from dataclasses import replace
import json
import os

import numpy as np
import pytest
from astropy.io import fits

from starweave import background as bg, background_io as bio


def scene(rgb=True):
    y, x = np.mgrid[:241, :372]
    ridge = 180
    tree = ((x < 110) & (abs(y+x-130) < 9)) | ((x < 125) & (abs(y+.5*x-80) < 2))
    image = (95 + .14*x + .35*y).astype('f')
    image[y >= ridge] = 40
    image[tree] = 17
    image[37, 60] += 600  # star visible in a gap
    if rgb:
        image = image[..., None] * np.array([1.12, 1., .9], dtype='f')
    return image, tree, ridge


def stack(folder, variant=None):
    image, tree, ridge = scene()
    data = fits.PrimaryHDU(np.moveaxis(image, -1, 0))
    data.header.update(TERRAIN=True, CREATOR='StarWeave 0.13.0')
    line = fits.ImageHDU(np.full(image.shape[1], ridge, float), name='SKYLINE')
    line.header['SWORIGIN'] = 0
    mask = fits.ImageHDU(tree.astype(np.uint8), name='FOREGROUND')
    hdus = fits.HDUList([data, line, mask])
    if variant is not None:
        variant(hdus)
    path = folder/'stack.fits'
    hdus.writeto(path)
    return path


@pytest.mark.parametrize('rgb', [False, True])
def test_branched_mask_excludes_samples_and_preserves_native_signal(rgb):
    a, tree, ridge = scene(rgb)
    s = bg.Settings(mode='landscape', ridge=((0., .75), (1., .75)),
                    include=((60/371, 70/240),))
    m = bg.fit(a, s, foreground=tree)
    assert m.info['user_samples'] == 0
    x, y = np.rint(m.samples * [371, 240]).astype(int).T
    assert not tree[y, x].any()
    assert m.info['foreground_pixels'] == tree.sum()
    brighter = a.copy()
    brighter[tree] = 12000
    m2 = bg.fit(brighter, s, foreground=tree)
    np.testing.assert_array_equal(m2.surface, m.surface)
    np.testing.assert_array_equal(m2.dome, m.dome)
    assert np.isnan(bg.render(a, m, s, kind='model')[tree]).all()
    b = bg.render(a, m, s)
    np.testing.assert_array_equal(b[tree], a[tree])
    np.testing.assert_array_equal(b[ridge:], a[ridge:])
    assert np.mean(abs(a[:ridge][~tree[:ridge]] - b[:ridge][~tree[:ridge]])) > 5
    assert np.mean(b[37, 60] - b[37, 61]) > 595
    lv = bg.levels(b, m)
    view = bg.presentation(b, m, lv, bits=16)
    before = bg.presentation(a, m, bg.levels(a, m), bits=16)
    np.testing.assert_array_equal(view[tree], before[tree])
    for y in range(0, len(a), 29):
        band = bg.presentation(b[y:y+29], m, lv, bits=16, top=y, shape=a.shape)
        np.testing.assert_array_equal(band, view[y:y+29])


def test_preview_coverage_and_linear_response():
    mask = np.zeros((16, 24), bool)
    mask[:, 1] = True
    mask[:, 12:16] = True
    assert np.shares_memory(bg.foreground_at(mask, mask.shape, 3, 4), mask)
    coverage = bg.foreground_at(mask, (4, 6, 3))
    np.testing.assert_allclose(coverage[0], [.25, 0., 0., 1., 0., 0.], atol=.002)
    m = bg.Model(mask.shape, np.full(24, 14.), False, None, np.full((2, 2, 1), 100., 'f'),
                 80., {}, foreground=mask)
    small = np.full((4, 6), 95., 'f')
    corrected = bg.render(small, m)
    np.testing.assert_allclose(corrected[0], 95.-20.*(1.-coverage[0]), atol=.01)


def test_display_taper_is_crop_invariant_and_keeps_stars():
    a, tree, ridge = scene()
    tree[:ridge, 172:182] = True
    a[:ridge+10, 172:182] = 19.
    s = bg.Settings(mode='landscape', ridge=((0., .75), (1., .75)))
    m = bg.fit(a, s, foreground=tree)
    b = bg.render(a, m, s)
    view = bg.presentation(b, m, bg.levels(b, m))
    # A trunk spanning the horizon should not pick up a bright horizontal line.
    assert np.ptp(view[ridge-3:ridge+4, 178, 0]) <= 1
    full = bg.foreground_feather(tree, a.shape)
    gain = bg.foreground_gain(m.info, tree, a.shape)
    np.testing.assert_array_equal(gain[~tree], 1.)
    for y, x in [(5, 7), (60, 22), (100, 179), (160, 177)]:
        cropped = bg.foreground_feather(tree, a.shape, y, 28, left=x, width=34)
        cgain = bg.foreground_gain(m.info, tree, a.shape, y, 28, left=x, width=34)
        np.testing.assert_array_equal(cropped, full[y:y+28, x:x+34])
        np.testing.assert_array_equal(1. if cgain is None else cgain, gain[y:y+28, x:x+34])
    light = np.linspace(0., 1., 1025)
    alpha = bg.foreground_mix(0., 1., light, .24)
    assert np.all(np.diff(alpha) <= 0) and alpha[0] > .8 and alpha[-1] == 0.
    assert np.all(np.diff(alpha*.24+(1.-alpha)*light) >= 0.)
    np.testing.assert_array_equal(bg.foreground_mix(1., 1., light), 1.)


@pytest.mark.parametrize('variant', [
    lambda hdus: hdus[0].header.update(CREATOR='Other viewer'),
    lambda hdus: hdus[0].header.update(TERRAIN=False),
    lambda hdus: hdus[2].data.__setitem__((30, 50), 2),
    lambda hdus: hdus[2].data.fill(0),
    lambda hdus: hdus[2].data.fill(1),
    lambda hdus: setattr(hdus[2], 'data', hdus[2].data[:-1]),
    lambda hdus: setattr(hdus[2], 'data', hdus[2].data[None, :, :]),
    lambda hdus: setattr(hdus[2], 'data', hdus[2].data.astype('f')),
    lambda hdus: hdus[2].header.update(BSCALE=2),
    lambda hdus: hdus.append(hdus[2].copy()),
])
def test_ignores_untrusted_or_malformed_masks(tmp_path, variant):
    _, meta = bio.load_image(stack(tmp_path, variant))
    assert bio.load_foreground(meta) is None


def test_background_worker_and_publication_preserve_only_active_mask(tmp_path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from starweave import bg_gui
    path = stack(tmp_path)
    original = path.read_bytes()
    worker = bg_gui.Worker('load', None, None, bg.Settings(), 0, 0., path)
    worker.run()
    assert not worker.error
    a, tree, _ = scene()
    src = worker.source
    assert src.meta['foreground_hdu'] == 2
    assert 'foreground' not in src.meta
    assert len(json.dumps(src.meta)) < tree.size
    prev = worker.result
    assert prev.model.info['ridge_source'] == 'stack'
    np.testing.assert_array_equal(prev.model.foreground, tree)
    np.testing.assert_array_equal(prev.corrected[tree], a[tree])
    manual = replace(prev.settings, mode='landscape', ridge=((0., .73), (1., .75)))
    prev = bg_gui.Worker('preview', src, prev, manual, 0, 0.)._preview()
    np.testing.assert_array_equal(prev.corrected[tree], a[tree])
    assert prev.model.info['manual_ridge']
    folder = bio.save_result(tmp_path, src.image, src.meta, prev.model, manual, prev.levels)
    out, meta = bio.load_image(folder/'corrected.fits')
    np.testing.assert_array_equal(out[tree], a[tree])
    np.testing.assert_array_equal(bio.load_foreground(meta), tree)
    peer = {k: v for k, v in meta.items() if k not in ('foreground_hdu', 'shape')}
    np.testing.assert_array_equal(bio.load_foreground(dict(fits_peer=peer, shape=a.shape)), tree)
    with fits.open(folder/'corrected.fits') as hdus:
        hdus.verify('exception')
        assert hdus['FOREGROUND'].data.dtype == np.uint8
        assert hdus['FOREGROUND'].data.shape == tree.shape
    report = json.loads((folder/'report.json').read_text('utf-8'))
    assert 'FOREGROUND' in report['fits']['copied_hdus']
    assert 'FOREGROUND' not in report['fits']['skipped_hdus']
    assert report['model']['foreground_pixels'] == int(tree.sum())
    sky = bg.Settings(mode='sky')
    p = bg_gui.Worker('preview', src, prev, sky, 0, 0.)._preview()
    assert p.model.foreground is None
    np.testing.assert_array_equal(p.corrected, bg.render(a, bg.fit(a, sky), sky))
    sky_only = bio.save_result(tmp_path, src.image, src.meta, p.model, sky, p.levels)
    with fits.open(sky_only/'corrected.fits') as hdus:
        assert 'FOREGROUND' not in hdus
    assert path.read_bytes() == original
