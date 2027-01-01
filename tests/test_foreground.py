"""A sky hole and an opaque twig may occupy the very same column."""
import json
from pathlib import Path

from astropy.io import fits
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
import tifffile

from starweave import foreground, pipeline, ridge
from starweave.integration import align_to_file


def _branch(dx=0):
    a = np.zeros((360, 512), np.uint8)
    for p, q, width in [((0,230),(125,108),12), ((43,189),(160,181),7),
                        ((80,151),(55,44),6), ((70,120),(116,54),4)]:
        cv2.line(a, (p[0]+dx,p[1]), (q[0]+dx,q[1]), 1, width)
    return a.astype(bool)


def _views():
    rng = np.random.default_rng(29)
    source = np.zeros((360, 512), 'f')
    source[rng.integers(23,218,230),rng.integers(25,490,230)] = rng.uniform(900,3200,230)
    sky = 210 + gaussian_filter(source,1.1)
    for i in range(3):
        frame = np.roll(sky, (i*4,-i*3), axis=(0,1))
        frame[275:] = 31
        frame[_branch(i)] = 44
        yield frame + rng.normal(0,1,frame.shape).astype('f')


def test_holes_spikes_and_sky():
    views = list(_views())
    line = np.full(512,275.)
    stationary = foreground.Stationary()
    for v in views:
        stationary.add(v, line)
    guide = stationary.guide(views[0], line, lambda:None)
    assert guide is not None
    for i, v in enumerate(views):
        mask = foreground.detect(v, line, guide=guide)
        assert mask[_branch(i)].mean() > .95
        assert not mask[145,117] and not mask[275:].any()
        assert not mask[:,200:].any()
        assert foreground.detect(v, None) is None
    empty = np.full(v.shape, 255., 'f')
    assert foreground.detect(empty, line, guide=guide) is None
    empty[22:99,245:321] = 33
    empty[:,401:405] = np.nan
    assert foreground.detect(empty, line) is None


def test_solid_tower_and_shading():
    yy,xx = np.mgrid[:480,:640]
    frame = (1.4 - .58*((xx-320)/320)**2 - .25*((yy-200)/280)**2).astype('f')
    line = np.full(640,400.)
    frame[400:] = .08
    assert foreground.detect(frame,line) is None
    frame[105:400,303:354] = .13
    mask = foreground.detect(frame,line)
    assert mask[108:398,305:352].mean() > .98
    assert not mask[:,:278].any() and not mask[:,380:].any()


def test_registration_removes_source_contamination_not_footprint(tmp_path):
    a = np.full((193,250), 200., 'f')
    src = np.zeros_like(a, bool)
    src[55:144,67:75] = True
    moving = a.copy()
    moving[src] = 0
    dst = np.zeros_like(src)
    dst[25:55,110:140] = True
    footprint = np.zeros_like(src)
    shift = np.array([[1,0,23.3],[0,1,0],[0,0,1.]])
    path = tmp_path/'aligned.bin'
    with path.open('wb') as stream:
        offset, _ = align_to_file(moving, a, shift, None, None, None, 1., stream,
                                  None, lambda:None, footprint, src, dst)
    v = np.fromfile(path, 'f').reshape(a.shape)
    assert np.isnan(v[dst]).all() and np.isnan(v[65:126,87:101]).all()
    assert footprint[dst].all() and np.isfinite(v[80,70])
    assert abs(offset[0]) < 1.e-3
    np.testing.assert_allclose(v[np.isfinite(v)],200,atol=.001)


def test_crop_maps_and_optional_protection(tmp_path):
    files = []
    for i, frame in enumerate(_views()):
        path = tmp_path/f'light{i}.tif'
        tifffile.imwrite(path,frame)
        files.append(path)
    pts = ((0.,275/359),(1.,275/359))
    opts = pipeline.Options(files, tmp_path, reference=files[0], mode='landscape',
                            ridge_points=pts, crop=True, trails=False)
    res = pipeline.stack(opts)
    info = json.loads(Path(res['report']).read_text('utf8'))
    x,y,u,v = info['bounds']
    ref = tifffile.imread(files[0])[y:v,x:u]
    with fits.open(res['fits']) as f:
        fixed = f['FOREGROUND'].data.astype(bool)
        assert fixed.shape == ref.shape and fixed.sum() == info['foreground_pixels'] > 100
        assert np.all(f['COVERAGE'].data[fixed]==1)
        assert np.all(f['REJECTED'].data[fixed]==0)
        assert np.median(f['COVERAGE'].data[40:180,220:385]) == 3
        np.testing.assert_array_equal(f[0].data[fixed],ref[fixed])
        np.testing.assert_array_equal(f[0].data[275-y:],ref[275-y:])
    repaired = ridge.repair(res['fits'],files[0],tmp_path,points=pts)
    np.testing.assert_array_equal(fits.getdata(repaired['fits'],'FOREGROUND'),fixed)
    opts.protect_objects = False
    disabled = pipeline.stack(opts)
    with fits.open(disabled['fits']) as f:
        assert 'FOREGROUND' not in f
        assert 'SKYLINE' in f
