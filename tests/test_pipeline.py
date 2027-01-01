"""Integration boundaries, conservative frame selection and display checks."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from starweave import display, pipeline, terrain
from starweave.integration import combine, largest_rectangle, _sky_difference


def lights(*records):
    return [SimpleNamespace(path=Path(f'{i}.fits'), meta=meta, record={}) for i, meta in enumerate(records)]


def test_mixed_exposure_focal_filter_and_zero_gain():
    normal = dict(exposure=5., focal_length=300., gain=0., filter='Ha')
    other = dict(normal, focal_length=140.)
    batch = lights(other, other, normal, normal, normal, dict(normal, exposure=6.),
                   dict(normal, filter='OIII'), dict(normal, gain=30))
    assert pipeline._group(batch, None) == batch[2:5]
    assert '초점거리' in batch[0].record['reason']
    assert '필터' in batch[6].record['reason']
    assert '게인' in batch[-1].record['reason']
    batch = lights(normal, normal, normal, other, other)
    assert pipeline._group(batch, batch[-1].path) == batch[-2:]


def test_reference_selection_retries_an_isolated_sharp_frame(monkeypatch):
    batch = lights(*([dict(shape=[300, 350])]*5))
    for i, light in enumerate(batch):
        light.stars = SimpleNamespace(index=i, xy=np.zeros((50, 2)), fwhm=1 if i == 2 else 3)
    def solve(a, b, shape):
        if 2 in (a.index, b.index):
            raise ValueError('unrelated')
        return object()
    monkeypatch.setattr(pipeline.registration, 'register', solve)
    ref, estimates = pipeline._alignments(batch, None, lambda *_: None)
    assert ref is not batch[2]
    assert [p for p, a in estimates.items() if isinstance(a, str)] == [batch[2].path]


def test_weighting_missing_coverage_and_joint_rgb_rejection():
    block = np.ones((5, 3, 4, 3), np.float32)
    block[:, 0, 1] = np.nan
    block[0, 1, 2] = [50, 2, 2]
    block[2, 0, 2] = [np.nan, 1, 1]
    result, n, rejected = combine(block.copy(), 'clip', np.ones(5), 1)
    np.testing.assert_equal(result[1,2], [1., 1., 1.])
    assert n[1,2] == 5 and rejected[1,2] == 1 and rejected.sum() == 1
    assert n[0,2] == 4 and n[0,1] == 0 and np.isnan(result[0,1]).all()
    block = np.array([[[1.,np.nan]], [[3.,4.]], [[5.,6.]]], np.float32)
    np.testing.assert_equal(combine(block.copy(), 'median', np.ones(3), 1)[0], [[3.,5.]])
    weight = np.array([[[255,255]], [[255,255]], [[1,255]]], np.uint8)
    value = combine(block.copy(), 'mean', np.ones(3), 1, weight)[0]
    np.testing.assert_allclose(value, [[1025/511,5.]])


def test_terrain_soft_transition_lights_and_deep_sky():
    h, w = 400, 600
    y,x = np.mgrid[:h,:w]
    line = 270 + 23*np.sin(x[0]*.023)
    scene = np.where(y < line, 1000 + y, 300).astype(np.float32)
    scene[350:365, 85:115] = 10000
    ridge = terrain.horizon(scene)
    assert np.median(abs(line-ridge)) < 2.5
    stacked = scene+125
    terrain.mix_foreground(stacked, scene, ridge, 0)
    np.testing.assert_equal(stacked[y >= line], scene[y >= line])
    np.testing.assert_equal(stacked[:210], scene[:210]+125)
    assert terrain.horizon(scene,'sky') is None
    assert terrain.horizon((100+np.sin(x*.04)+.1*y).astype(np.float32)) is None


def test_differential_sky_needs_independent_support():
    rng = np.random.default_rng(31)
    shape = (200, 300)
    noise = rng.normal(size=shape).astype('f')
    valid = np.ones(shape, bool)
    valid[-40:] = False
    assert _sky_difference(noise, valid, 0.) is None
    gradient = np.linspace(-4,4,shape[1]).astype('f')
    assert _sky_difference(noise+gradient, valid, 0.) is not None


def test_display_matches_big_endian_fits_without_clipping_dark_sky():
    a = np.linspace(50,500,320*480,dtype='f').reshape(320,480)
    a[-2:,:] = 32000
    small = display.downsample(a, size=240)
    np.testing.assert_allclose(display.downsample(a.astype('>f4'), size=240), small)
    levels = display.limits(small)
    before = a.copy()
    screen = display.full_preview(a, levels, lambda:None)
    np.testing.assert_equal(display.preview8(a, levels), screen)
    np.testing.assert_equal(a, before)
    assert np.median(screen) > 50


def test_overlap_rectangle_handles_holes_and_empty():
    valid = np.ones((11, 12),bool)
    valid[:2] = False
    valid[4, 2] = False
    valid[:, :1] = False
    assert largest_rectangle(valid) == (3,2,12,11)
    with pytest.raises(ValueError):
        largest_rectangle(~np.ones_like(valid))


def test_duplicate_roles_are_rejected(tmp_path):
    a, b = tmp_path/'a.fit', tmp_path/'b.fit'
    a.touch()
    b.touch()
    with pytest.raises(ValueError, match='중복'):
        pipeline.stack(pipeline.Options([a,b], tmp_path, darks=[a]))


def test_landscape_crop_keeps_real_foreground_despite_sky_drift(tmp_path):
    import tifffile
    from astropy.io import fits
    from scipy.ndimage import gaussian_filter
    from json import loads

    rng = np.random.default_rng(1375)
    h,w = 360,480
    sky = np.zeros((h,w),np.float32)
    sky[rng.integers(18,188,150),rng.integers(15,w-15,150)] = rng.uniform(400,2000,150)
    sky = gaussian_filter(sky, 1.35) + 120
    frames=[]
    for k, shift in enumerate((0, 8, -10)):
        image = np.roll(sky,shift,0)+rng.normal(0,.5,sky.shape).astype('f')
        image[230:]=25+k*7
        path=tmp_path/f'{k}.tif'
        tifffile.imwrite(path,image)
        frames.append(path)
    output = pipeline.stack(pipeline.Options(frames,tmp_path,reference=frames[0],crop=True))
    info = loads(Path(output['report']).read_text('utf-8'))
    assert info['landscape'] and info['used'] == 3 and info['bounds'][-1] == h
    with fits.open(output['fits']) as hdus:
        assert hdus[0].data.shape[0] > 330
        np.testing.assert_equal(hdus[0].data[-120:],25.)
        np.testing.assert_equal(hdus['COVERAGE'].data[-120:],1)
