"""Landscape stack, original-frame recovery and downstream pixel boundaries."""
import json
from pathlib import Path

from astropy.io import fits
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
import tifffile

from starweave import pipeline, ridge, background_io, develop_io


def _scene(tmp_path):
    rng=np.random.default_rng(483)
    h,w=320,468
    sky=np.zeros((h,w),np.float32)
    sky[rng.integers(18,157,160),rng.integers(17,w-18,160)]=rng.uniform(700,2400,160)
    sky=gaussian_filter(sky,1.2)+220
    files=[]
    for i in range(3):
        a=np.roll(sky,i*3,axis=0)+rng.normal(0,1,sky.shape).astype('f')
        a[198:]=122+2*i+rng.normal(0,.4,(122,w))
        a[235:]=24+9*i+rng.normal(0,1,(85,w))
        path=tmp_path/f'사진 {i}.tif'
        tifffile.imwrite(path,a)
        files.append(path)
    return files


def test_local_points_preserve_auto_and_handle_missing_detection():
    auto=np.linspace(67,70,501)
    assert ridge.refine(auto,(90,501),()) is auto
    pts=((.6,.5),(.45,.4),(.31,.5))
    line=ridge.refine(auto,(90,501,3),pts)
    np.testing.assert_array_equal(line[:122],auto[:122])
    np.testing.assert_array_equal(line[320:],auto[320:])
    assert line[225]==pytest.approx(35.6)
    assert line[155]==line[300]==44.5
    assert ridge.refine(None,(90,501),pts)[0]==44.5
    for p in [((0.,0.),),((0.,0.),(0.,.9)),((-.2,.3),(.3,1.)),((0.,float('nan')),(.6,.9))]:
        with pytest.raises(ValueError):
            ridge.refine(auto,(90,501),p)


def test_manual_reference_recovery_and_maps(tmp_path,monkeypatch):
    from starweave.stack_maps import Maps
    files=_scene(tmp_path)
    pts=((0.,198/319),(1.,198/319))
    opts=pipeline.Options(files,tmp_path,mode='landscape',ridge_points=pts)
    with pytest.raises(ValueError,match='기준 사진'):
        pipeline.stack(opts)
    opts.reference=files[0]
    opts.crop=True
    opts.mode='sky'
    with pytest.raises(ValueError):
        pipeline.stack(opts)
    opts.mode='landscape'
    monkeypatch.setattr(pipeline,'horizon',lambda *_: None)
    stack=pipeline.stack(opts)
    info=json.loads(Path(stack['report']).read_text(encoding='utf8'))
    assert info['ridge_source']=='reference edits'
    x,y,u,v=info['bounds']
    ref=tifffile.imread(files[0])[y:v,x:u]
    with fits.open(stack['fits']) as h:
        maps=Maps.read(h)
        np.testing.assert_allclose(maps.ridge,198-y)
        assert maps.counts(20,250-y)==(1,1,0,0)
        for i in (0,1):
            assert maps.render(i).shape==ref.shape
        np.testing.assert_array_equal(h[0].data[198-y:],ref[198-y:])
        original=h[0].data.copy()
    # Simulate a stale lower boundary in the old product while preserving
    # enough real foreground to tie the file to its correct reference.
    with fits.open(stack['fits'],mode='update') as h:
        h[0].data[198-y:230-y]=178.
        h['COVERAGE'].data[198-y:230-y]=3
    old=Path(stack['fits']).read_bytes()
    dest=tmp_path/'out'
    assert ridge.reference_path(stack['fits'])==files[0]
    with pytest.raises(ValueError):
        ridge.repair(stack['fits'],files[1],dest,points=pts)
    impostor=tmp_path/'impostor'/files[0].name
    impostor.parent.mkdir()
    impostor.write_bytes(files[1].read_bytes())
    with pytest.raises(ValueError,match='지면'):
        ridge.repair(stack['fits'],impostor,dest,points=pts)
    with pytest.raises(pipeline.Cancelled):
        ridge.repair(stack['fits'],files[0],dest,points=pts,cancelled=lambda: True)
    delivered=[]
    result=ridge.repair(stack['fits'],files[0],dest,points=pts,
                        preview_sink=lambda i,frame:delivered.append((i,frame.shape)))
    assert delivered[:2]==[(1,ref.shape+(3,)),(2,ref.shape+(3,))]
    assert Path(stack['fits']).read_bytes()==old and stack['directory']!=result['directory']
    with fits.open(result['fits']) as h:
        np.testing.assert_array_equal(h[0].data[198-y:],ref[198-y:])
        np.testing.assert_array_equal(h[0].data[:180-y],original[:180-y])
        assert Maps.read(h).counts(20,210-y)==(1,1,0,0)
        h.verify('exception')
    data,meta=background_io.load_image(result['fits'])
    np.testing.assert_allclose(meta['stack_ridge'],198-y)
    doc=develop_io.load_file(result['fits'])
    np.testing.assert_allclose(doc.ridge,198-y)
    assert doc.provenance['ridge_source']=='stack'
    np.testing.assert_array_equal(data,doc.image)
    assert tifffile.imread(result['tiff']).dtype==np.uint16
    with pytest.raises(ValueError, match='처음 스태킹'):
        ridge.repair(result['fits'],files[0],dest,points=pts)


def test_repair_ignores_unrelated_metadata(tmp_path):
    stack=tmp_path/'stack.fits'
    with pytest.raises(ValueError):
        ridge.reference_path(stack)
    (tmp_path/'report.json').write_text('{}')
    with pytest.raises(ValueError):
        ridge.reference_path(stack)


def test_maps_including_trails():
    from starweave.stack_maps import Maps
    a=np.array([[0,1,3,8]],np.int32)
    r=np.array([[0,0,1,0]],np.int32)
    maps=Maps(8,a,r,r)
    assert maps.counts(2,0)==(3,2,1,1)
    assert maps.render(0)[0,0]==0 and maps.render(0)[0,3]==254
    assert maps.render(2)[0,2]>maps.render(2)[0,3]


def test_shift_warning_not_rejection():
    from types import SimpleNamespace
    frames=[SimpleNamespace(ridge=np.full(900,y),record={}) for y in (804,800,720,798,804)]
    frames[2].record['warning']='별 수 감소'
    ridge.flag_shifted(frames,1000)
    assert '구도 확인' in frames[2].record['warning'] and '별 수 감소' in frames[2].record['warning']
    assert all('reject' not in f.record for f in frames)
    assert sum(bool(f.record.get('warning')) for f in frames)==1
