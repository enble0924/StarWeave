from dataclasses import asdict, replace
import json
import numpy as np
import pytest

from starweave import develop as d
from starweave.stellar import Estimate


@pytest.fixture
def doc(monkeypatch):
    a = np.random.default_rng(64).normal([.245,.26,.29],.007,(311,217,3)).astype('f')
    a[10,10] = 1.
    a[7,10] = 0.
    a[5,5] = np.nan
    est = Estimate((.24,.26,.28), (1.14,1.,.88), np.zeros((80,2)), True, '', .03)
    monkeypatch.setattr(d.stellar, 'analyze',lambda *args,**kw: est)
    return d.Document(a,{})


@pytest.mark.parametrize('mid',[.0001,.02,.32,.5,.88,.999])
def test_midtones_equation_and_inverse(mid):
    x = np.linspace(0.,1.,10001)
    out = d.mtf(x, mid)
    assert out[0]==0. and out[-1]==1. and (np.diff(out)>0).all()
    assert d.mtf(mid,mid)==pytest.approx(.5)
    expected = ((mid-1.)*x)/((2.*mid-1.)*x-mid)
    np.testing.assert_allclose(expected, out, rtol=2.e-12)
    np.testing.assert_allclose(d.mtf(out, 1.-mid), x, atol=2.e-11)


def test_affine_calibration_and_signed_values(doc):
    a = doc.image
    a[14,14] = [.24,.26,.28]
    a[15,14] = [.34,.36,.38]
    a[17,14] = [-.34,.23,.22]
    p = d.prepare(doc)
    s = d.Settings(gains=(1.,1.25,.9))
    b = d.calibrate(a,p,s)
    np.testing.assert_allclose(b[14,14],.26)
    np.testing.assert_allclose(b[15,14]-b[14,14],[.114,.125,.0792],atol=1.e-7)
    assert np.isnan(b[5,5]).all() and (b[7,10]==0).all() and b[17,14,0]<0
    identity = d.Settings(neutral=False,auto_color=False)
    np.testing.assert_array_equal(d.calibrate(a,p,identity),a)
    p.estimate = replace(p.estimate,reliable=False)
    assert d.effective_gains(p,s) == s.gains


@pytest.mark.parametrize('inverted',[False,True])
@pytest.mark.parametrize('preserve',[False,True])
def test_whole_vs_bands_and_ground(doc,inverted,preserve):
    a = doc.image
    doc.inverted = inverted
    doc.ridge = (85 if inverted else 205)+22*np.sin(np.arange(a.shape[1])*.035)
    p = d.prepare(doc)
    s = d.automatic(p,d.Settings(preserve=preserve))
    b = d.calibrate(a,p,s)
    ground = d._distance(p,a.shape,0,len(a))<=0
    np.testing.assert_array_equal(b[ground],a[ground])
    result = d.finish(b,p,s)
    np.testing.assert_array_equal(result[ground],d.finish(a,p,d.Settings())[ground])
    for i in range(0,len(a),37):
        sl = slice(i,i+37)
        band = d.calibrate(a[sl],p,s,top=i,shape=a.shape)
        np.testing.assert_array_equal(b[sl],band)
        np.testing.assert_array_equal(result[sl],d.finish(band,p,s,top=i,shape=a.shape))
    assert not np.array_equal(d.calibrate(a,p,replace(s,protect=False))[ground],b[ground],equal_nan=True)


def test_soft_toe_lifts_shadows_monotonically():
    x = np.linspace(0,1,100001)
    curve = (.15,.017,1.)
    regular = d._transform(x,curve)
    soft = d._transform(x,curve,True)
    assert (np.diff(soft)>0).all()
    assert soft[0]==0. and soft[-1]==1. and soft[14000]>0. and regular[14000]==0.
    np.testing.assert_array_equal(soft[regular>=.12],regular[regular>=.12])


def test_preview_cache_screen_and_histogram(doc):
    p = d.prepare(doc)
    s = d.Settings()
    original = doc.image.copy()
    before = d.preview(doc,p,s)
    auto = d.automatic(p,s)
    display = d.preview(doc,p,s,screen=True)
    assert not np.array_equal(display.after,before.after)
    assert np.array_equal(display.after,d.preview(doc,p,auto).after)
    assert s.curves==d.identity_curves()
    assert np.array_equal(d.preview(doc,p,s).after,before.after)
    assert np.all(display.hist_in.sum(1)==doc.image.shape[0]*doc.image.shape[1]-1)
    np.testing.assert_array_equal(display.hist_out.sum(1),display.hist_in.sum(1))
    for adj in [replace(auto,gains=(.87,.92,1.)),replace(auto,preserve=True),s]:
        actual = d.preview(doc,p,adj)
        ref = d.preview(doc,d.prepare(doc),adj)
        for k in ('after','before','hist_in','hist_out','clipped'):
            np.testing.assert_array_equal(getattr(actual,k),getattr(ref,k))
    np.testing.assert_array_equal(original,doc.image)


def test_rgb_order_clipping_and_mono(doc):
    curves = ((.05,.2,.95),(.1,.35,.8),(.12,.5,.68),(0.,.25,1.))
    s = d.Settings(curves=curves)
    rgb = doc.image
    for c in range(3):
        y = d._transform(d._transform(rgb[...,c],curves[c+1]),curves[0])
        np.testing.assert_array_equal(d._tones(rgb,s)[...,c],y)
    mono = d.Document(rgb[...,0],{})
    plan = d.prepare(mono)
    np.testing.assert_array_equal(d.calibrate(mono.image,plan,s),mono.image)
    view = d.preview(mono,plan,s)
    assert view.after.shape==rgb.shape
    np.testing.assert_array_equal(view.after[...,0],view.after[...,2])


def test_reject_invalid_settings_and_data(doc):
    data = json.loads(json.dumps(asdict(d.Settings())))
    assert d.settings_from_dict(data)==d.Settings()
    for bad in [dict(roi=[0,.4,.2,.3]),dict(neutral=1),dict(soft_shadows=2),
                dict(gains=[1.,1.,np.nan]),dict(curves=[(.1,.5,.1)]*4),
                dict(curves=[(.1,0.,.9)]*4),dict(gains=[1,8,1]),dict(path='a')]:
        with pytest.raises(ValueError):
            d.settings_from_dict({**data,**bad})
    for image in [np.zeros((10,10)),np.full((30,30),np.nan),np.full((60,60),np.inf)]:
        with pytest.raises(ValueError):
            d.prepare(d.Document(image,{}))
