"""End-to-end checks for optional display finishing and its scientific companions."""
from dataclasses import asdict,replace
import numpy as np
from astropy.io import fits
from PIL import Image
import pytest
import tifffile as tf

from starweave import develop as d,develop_io as io,finishing as f


def scene(tmp_path,mono=False,inverted=False):
    rng=np.random.default_rng(105)
    y,x=np.mgrid[:291,:384]
    a=rng.normal(4020,36,x.shape)
    for xc,yc in rng.uniform([5,5],[378,286],(80,2)):
        a+=4800*np.exp(-((x-xc)**2+(y-yc)**2)/5.)
    if not mono:
        a=a[...,None]*[1.,1.02,.97]+rng.normal(0,24,(*x.shape,3))
    path=tmp_path/'source.tif'
    tf.imwrite(path,a.astype('uint16'),photometric='minisblack' if mono else 'rgb')
    doc=io.load_file(path)
    doc.ridge=(70 if inverted else 220)+np.sin(x[0]*.07)*24
    doc.inverted=inverted
    plan=d.prepare(doc)
    s=d.automatic(plan,d.Settings(polish=f.recommended(not mono,False)))
    return doc,plan,s


@pytest.mark.parametrize('mono,inverted',[(False,False),(True,True)])
def test_full_layers_native_detail_ground_and_linear_roundtrip(tmp_path,mono,inverted):
    doc,p,s=scene(tmp_path,mono,inverted)
    a=d.calibrate(doc.image,p,s)
    v=d.preview(doc,p,s)
    out=io.save_result(tmp_path,doc,p,s)
    assert io.read_settings(out/'settings.json')==s
    final,base,stars=(tf.imread(out/(k+'_16bit.tif')) for k in ('final','starless','stars'))
    assert final.dtype==np.uint16
    with tf.TiffFile(out/'final_16bit.tif') as tif:
        assert 34675 in tif.pages[0].tags
    np.testing.assert_array_equal(base.astype('i')+stars,final)
    np.testing.assert_array_equal(v.after.astype('i'),v.starless.astype('i')+v.stars)
    np.testing.assert_array_equal(v.after,np.asarray(Image.open(out/'final.png')))
    assert np.any(stars)
    land=~d._sky(doc,p.shape,0.)
    np.testing.assert_array_equal(final[land],d.finish(a,p,s)[land])
    assert not stars[land].any()
    raw,sky,sig=(fits.getdata(out/(n+'.fits')) for n in ('calibrated','starless','stars'))
    np.testing.assert_array_equal(raw,a if mono else np.moveaxis(a,-1,0))
    np.testing.assert_allclose(sky+sig,raw,rtol=1.e-6)
    before,after,bg,res=f.detail(doc,p,s,(.5,.5),100,False,lambda:None)
    sl=np.s_[96:196,142:242]
    np.testing.assert_array_equal(after,np.rint(final[sl]/np.float32(257)).astype('uint8'))
    np.testing.assert_array_equal(bg.astype('i')+res,after)
    reopened=io.load_file(out/'calibrated.fits')
    assert d.prepare(reopened).bounds==p.bounds
    for k in ('final','starless','stars'):
        with pytest.raises(ValueError):
            io.load_file(out/(k+'_16bit.tif'))


def test_noop_cache_and_cancel(tmp_path,monkeypatch):
    from starweave import separation
    doc,p,s=scene(tmp_path)
    baseline=d.preview(doc,p,replace(s,polish=None))
    with pytest.raises(InterruptedError):
        f.prepare(doc,p,s,lambda:(_ for _ in ()).throw(InterruptedError))
    raw=replace(s,polish=f.Settings(separate=True))
    first=d.preview(doc,p,raw)
    np.testing.assert_array_equal(first.after,baseline.after)
    monkeypatch.setattr(separation,'split',lambda *_:pytest.fail('recomputed expensive star estimate'))
    second=d.preview(doc,p,replace(raw,polish=replace(raw.polish,stars=0)))
    np.testing.assert_array_equal(second.after,second.starless)
    assert np.any(second.after!=first.after)
    assert np.all(second.stars==0)


def test_separation_controls_retain_compact_and_replay_08(tmp_path,monkeypatch):
    from starweave import separation
    doc,p,s=scene(tmp_path)
    recipe=asdict(s)
    for name in ('halo','elongation'):
        recipe['polish'].pop(name)
    prior=d.settings_from_dict(recipe)
    assert prior.polish.halo==prior.polish.elongation==0
    v=f.prepare(doc,p,s)
    compact=p.polish['compact']
    saved=compact.copy()
    monkeypatch.setattr(separation,'split',lambda *a,**kw:pytest.fail('recomputed compact stars'))
    orig=f.prepare(doc,p,prior)
    np.testing.assert_array_equal(orig.starless,saved)
    for key in ('halo','elongation'):
        f.prepare(doc,p,replace(s,polish=replace(s.polish,**{key:.4})))
        with pytest.raises(ValueError):
            f.settings_from_dict(dict(asdict(s.polish),**{key:1.1}))
    np.testing.assert_array_equal(v.starless,f.prepare(doc,p,s).starless)
    np.testing.assert_array_equal(compact,saved)


def test_saturation_curve_retains_gray_and_luminance(tmp_path):
    doc,p,s=scene(tmp_path)
    doc.image[:40]=4020.
    s=replace(s,neutral=False,auto_color=False,polish=f.Settings(sat_curve=((0.,0.),(.4,.58),(1.,1.))))
    ctx=f.prepare(doc,p,s)
    after,_=f.render(doc.image,None,p,s,ctx,0,doc.image.shape,16)
    before=d._sky_tone(doc.image,p,s,0,doc.image.shape,16)
    np.testing.assert_allclose(after[:40],before[:40],atol=1.e-6)
    np.testing.assert_allclose(f.light(after),f.light(before),atol=1.e-6)
    assert np.max(abs(after-before))>.01


def test_scnr_neutral_and_chromatic():
    a=np.array([[[.2,.4,.1],[.2,.2,.2],[.9,.3,.8]]],'f')
    b=f.suppress_green(a,1.)
    np.testing.assert_allclose(f.light(a),f.light(b),atol=1.e-6)
    np.testing.assert_array_equal(b[:,1:],a[:,1:])
    assert b[0,0,1]<a[0,0,1]
    np.testing.assert_allclose(b[0,0,1],.5*(b[0,0,0]+b[0,0,2]),atol=1e-6)


def test_settings_reject_unsafe_and_accept_legacy():
    old=asdict(d.Settings())
    del old['polish']
    assert d.settings_from_dict(old)==d.Settings()
    for k,v in [('local',float('nan')),('stars',3),('green',True),('scale',0),
                ('curve',[[0,0],[.3,.4],[.8,.1],[1,1]]),('separate','false')]:
        data=dict(old,polish=dict(asdict(f.Settings()),**{k:v}))
        with pytest.raises(ValueError):
            d.settings_from_dict(data)


def test_blank_and_masked_sky_local_no_seams(tmp_path):
    doc,p,s=scene(tmp_path)
    doc.image[100:105]=np.nan
    ctx=f.prepare(doc,p,s)
    a=d.calibrate(doc.image,p,s)
    b=d.calibrate(ctx.starless,p,s)
    def render(t,n):
        return f.render(a[t:t+n],b[t:t+n],p,s,ctx,t,a.shape,16)[0]
    full=render(0,len(a))
    strips=np.concatenate([render(i,51) for i in range(0,len(a),51)])
    np.testing.assert_array_equal(d._encode(full,16),d._encode(strips,16))
    assert np.isnan(full[100:105]).all()
    assert np.isfinite(full[:100]).all()
    mask=np.ones((80,90),bool)
    flat=f._local_map(np.full(mask.shape,.25,'f'),mask,12,lambda:None)
    assert np.abs(flat).max()<1.e-5


def test_unknown_camera_does_not_fabricate_transform(tmp_path):
    doc,p,s=scene(tmp_path)
    original=d.preview(doc,p,replace(s,polish=None))
    v=d.preview(doc,p,replace(s,polish=f.Settings(camera=.75)))
    assert 'camera_warning' in v.polish_info
    np.testing.assert_array_equal(v.after,original.after)
