"""Geometry, photometry and valid-sample accounting for transient suppression."""
from pathlib import Path
import json

import cv2
import pytest
import numpy as np
import tifffile
from astropy.io import fits

from starweave import trails
from starweave.pipeline import Options, stack
from starweave.integration import integrate
from starweave.terrain import horizon


def scene(rgb=False, h=360, w=550):
    rng = np.random.default_rng(400)
    y,x = np.mgrid[:h,:w]
    stars = np.zeros((h,w),np.float32)
    stars[rng.integers(8,h-10,130),rng.integers(8,w-10,130)] = rng.uniform(500,3900,130)
    s = cv2.GaussianBlur(stars,(11,11),1.5) + 135 + 35*np.exp(-((x-w*.47)**2+(y-h*.6)**2)/1300)
    if rgb:
        s=s[...,None]*[.96,1.,.83]
    return np.array([s+rng.normal(0,2,s.shape) for _ in range(5)],np.float32)


def line(shape,p,q,amplitude=100,blink=False):
    a=np.zeros(shape,np.float32)
    cv2.line(a,p,q,float(amplitude),2)
    if blink:
        a[:,np.arange(shape[1])%14<6]=0
    return cv2.GaussianBlur(a,(5,5),.8)


def cache(tmp_path,data):
    file=tmp_path/'samples.bin'
    data[1:].tofile(file)
    return file


@pytest.mark.parametrize('angle',[0, 30, 90, 134, 172])
@pytest.mark.parametrize('blink',[False,True])
def test_temporal_line_geometry(tmp_path,angle,blink):
    a=scene()
    v=np.rint(138*np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])).astype(int)
    p,q=tuple([275,180]-v),tuple([275,180]+v)
    signal=line(a.shape[1:],p,q,blink=blink)
    a[1]+=signal
    tracks=trails.detect(cache(tmp_path,a),a[0],None,len(a),lambda _:None)
    assert [i for i,x in enumerate(tracks) if x]==[1]
    mask=trails.band(tracks,0,360,550,None,360)[1]
    assert mask[signal>6].mean()>.90
    assert mask.sum()<.035*mask.size


@pytest.mark.parametrize('method',['clip','median','mean'])
def test_reference_trail_removed_even_when_crossing_star(tmp_path, method):
    a=scene(True)
    original=a.copy()
    large=line(a.shape[1:3],(25,67),(520,254))
    a[0]+=large[...,None]*[2,.3,.1]
    file=cache(tmp_path,a)
    found=trails.detect(file,a[0],None,len(a),lambda _:None)
    nhit=np.zeros(len(a),dtype=np.int64)
    track_map=np.zeros(large.shape,np.int32)
    img,cov,rejected=integrate(file,a[0],None,np.ones(len(a)),2,method,lambda _:None,
                               tracks=found,trail_counts=nhit,trail_map=track_map)
    assert nhit[0] and not nhit[1:].any()
    assert nhit[0]==track_map.sum() and (track_map<=rejected).all() and cov.min()==5
    hit=large>15
    assert np.mean(np.abs(img[hit]-original[1:,hit].mean(0))) < 2
    assert abs(img[~(track_map>0)].mean()-original[:,~(track_map>0)].mean())<.1


def test_repeated_lines_ground_and_sparse_coverage_are_safe(tmp_path):
    a=scene()
    stationary=line(a.shape[1:],(25,55),(520,118))
    a+=stationary
    a[0]+=line(a.shape[1:],(12,300),(500,325))
    ridge=np.full(550,260)
    assert not any(trails.detect(cache(tmp_path,a),a[0],ridge,5,lambda _:None))
    assert not any(trails.detect(cache(tmp_path,a),a[0],None,2,lambda _:None))
    a[2:,:,:100]=np.nan
    file=cache(tmp_path,a)
    counts=np.zeros(len(a),np.int64)
    mask=np.zeros(a.shape[1:],np.int32)
    img,cov,rej=integrate(file,a[0],ridge,np.ones(5),2,'mean',lambda _:None,
                          tracks=[[[10,60,520,60,4]],[],[],[],[]],trail_counts=counts,trail_map=mask)
    assert cov[60,45]==2 and rej[60,45]==0 and mask[60,45]==0
    assert mask[60,255]==1
    np.testing.assert_equal(img[260:],a[0,260:])


def test_fixed_aerial_and_adjacent_moving_path():
    fixed = [130,50,300,54,4]
    moved = [131,53,310,57,5]
    continuation = [320,60,490,64,4]
    assert trails._unique([[fixed],[moved],[continuation]]) == [[],[],[continuation]]


def test_building_edge_cannot_be_used_as_track():
    a = scene()
    a[:,230:,295:]=550.
    a[2,220:,295:]=550.
    assert not trails._segments(a[2],trails._background(a),np.ones(a.shape[1:],bool))


def test_pipeline_trail_report_and_opt_out(tmp_path):
    a=scene()
    transient=line(a.shape[1:],(20,90),(530,234),amplitude=280)
    a[1]+=transient
    assert horizon(a[1]) is None
    files=[]
    for i,image in enumerate(a):
        files.append(tmp_path/f'light{i}.tif')
        tifffile.imwrite(files[-1],image)
    for enabled in [True,False]:
        out=stack(Options(files,tmp_path,method='mean',trails=enabled,reference=files[1]))
        report=json.loads(Path(out['report']).read_text('utf8'))
        assert report['used']==5 and not report['landscape']
        assert report['trail_frames']==int(enabled)
        assert (Path(out['directory'])/'trails.png').exists()==enabled
        with fits.open(out['fits']) as f:
            assert ('TRAILS' in f)==enabled
            if enabled:
                assert f['TRAILS'].data.sum()==report['trail_samples']==report['frames'][1]['trail_pixels']
                assert (f['TRAILS'].data<=f['REJECTED'].data).all()
            error=(f[0].data-a[0])[transient>90].mean()
            assert error<2 if enabled else error>25
