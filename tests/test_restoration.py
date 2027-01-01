"""Independent numerical checks on linear signals, masks and the edit pipeline."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from starweave import develop as dev, restoration as rst


def field(seed=51):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:280,:352]
    image = rng.normal(0.,.001,(280,352,3)).astype('f') + [.15,.16,.14]
    for x,y in rng.uniform([16,16],[335,264],(60,2)):
        image += np.exp(-((xx-x)**2+(yy-y)**2)/4.4)[...,None]*[.09,.06,.08]
    return image.astype('f')


def test_faint_diffuse_signal_and_background():
    yy,xx = np.mgrid[:300,:320]
    truth = .005*np.exp(-((xx-160)**2/1100.+(yy-150)**2/2400.))
    noise = np.random.default_rng(32).normal(0,.001,truth.shape)
    image = (truth+noise-.002).astype('f')
    res = rst.apply(image,rst.Settings(strength=0.))
    y = res.image
    assert y.dtype==np.float32 and np.min(y)<0.
    assert .0009<res.info['noise']<.0011
    assert y[:40].std() < .68*image[:40].std()
    core = truth>.002
    assert abs(np.mean(y[core]-image[core])) < .01*truth[core].mean()
    assert not res.info['deconvolved']


def test_channels_independent():
    image = field()
    y,u,v = rst._split(image)
    filtered = rst.apply(image,rst.Settings(luma=0,strength=0)).image
    luma,rg,bg = rst._split(filtered)
    np.testing.assert_allclose(luma,y,atol=4e-8)
    assert np.std(rg[0]) < np.std(u[0])*.7
    assert np.std(bg[0]) < np.std(v[0])*.7
    filtered = rst.apply(image,rst.Settings(chroma=0,strength=0)).image
    np.testing.assert_allclose(rst._split(filtered)[1:],(u,v),atol=4e-8)


def test_manual_psf_star_sharpness_flux_and_ringing():
    yy,xx = np.mgrid[-64:65,-64:65]
    r2 = xx*xx+yy*yy
    star = .4*np.exp(-.5*r2/1.4**2)
    image = (.1+star+np.random.default_rng(77).normal(0,.0001,star.shape)).astype('f')
    res = rst.apply(image,rst.Settings(luma=0,chroma=0,fwhm=3.3))
    y = res.image
    assert res.info['deconvolved'] and res.info['iterations']==8
    assert res.info['fwhm']==3.3 and not res.info['psf']['automatic']
    assert y[64,64]>image[64,64]*1.08
    assert np.count_nonzero(y>.1+.5*(y.max()-.1)) < np.count_nonzero(image>.3)
    assert abs((y-image)[r2<100].sum()) < .002*star.sum()
    assert y.min()>=.0994


def test_overlap_ground_and_invalid():
    a = field()
    sky = np.arange(len(a))[:,None]<215+15*np.sin(np.arange(a.shape[1])/17)
    a[~sky] = 5.
    a[0:8] = 0.
    a[16:22,29:100,0] = np.nan
    original = a.copy()
    s = rst.Settings(fwhm=3.1)
    y = rst.apply(a,s,sky,rows=39).image
    single = rst.apply(a,s,sky,rows=len(a)).image
    np.testing.assert_allclose(y,single,rtol=0.,atol=2e-6)
    np.testing.assert_array_equal(a,original)
    np.testing.assert_array_equal(y[~sky],a[~sky])
    np.testing.assert_array_equal(y[:8],a[:8])
    np.testing.assert_array_equal(y[16:22,29:100],a[16:22,29:100])
    a[~sky] = -50.
    other = rst.apply(a,s,sky,rows=39).image
    np.testing.assert_array_equal(y[sky],other[sky])


def test_clipping_and_untrusted_model():
    a = field()
    a[::3,::3,1] = 0.
    res = rst.apply(a,rst.Settings(fwhm=3.2))
    assert not res.info['deconvolved'] and '잘린' in res.info['warning']
    np.testing.assert_array_equal(res.image[a==0],a[a==0])
    with pytest.raises(ValueError,match='잘린'):
        rst.apply(a,rst.Settings(fwhm=3.2,luma=0,chroma=0))
    blank = np.random.default_rng(1).normal(.4,.005,(128,144)).astype('f')
    res = rst.apply(blank)
    assert not res.info['deconvolved'] and res.info['warning']
    assert res.image.std()<blank.std()
    with pytest.raises(ValueError):
        rst.apply(blank,rst.Settings(luma=0))
    exact = rst.apply(blank,rst.Settings(luma=0,strength=0))
    assert not np.shares_memory(exact.image,blank)
    np.testing.assert_array_equal(exact.image,blank)


@pytest.mark.parametrize('invalid',[
    dict(strength=True),dict(strength=-.1),dict(chroma=2.),dict(luma=float('nan')),
    dict(iterations=26),dict(iterations=1.5),dict(fwhm=.3),dict(path='foo')])
def test_invalid_input(invalid):
    with pytest.raises(ValueError):
        rst.settings_from_dict({**asdict(rst.Settings()),**invalid})


def test_can_cancel_mid_iteration():
    active = False
    calls = 0

    def check():
        nonlocal calls
        if active:
            calls+=1
            if calls==7:
                raise InterruptedError

    def progress(msg):
        nonlocal active
        active |= '%' in msg

    a = field()
    with pytest.raises(InterruptedError):
        rst.apply(a,rst.Settings(fwhm=3.),check=check,progress=progress)
    np.testing.assert_array_equal(a,field())


@pytest.mark.parametrize('inverted',[False,True])
def test_native_detail_matches_export_and_restarts_from_input(inverted):
    a = field()
    ridge = 131.+17*np.sin(np.arange(a.shape[1])/25.)
    doc = dev.Document(a,{},ridge,inverted)
    plan = dev.prepare(doc)
    s = dev.automatic(plan,dev.Settings(restoration=rst.Settings(fwhm=3.1)))
    sky = dev._sky(doc,a.shape,0.)
    y = dev.restored(doc,plan,s)
    assert y is dev.restored(doc,plan,replace(s,gains=(1.,.99,1.)))
    np.testing.assert_array_equal(y[~sky],a[~sky])
    assert np.any(y[sky]!=a[sky])
    for center in ((0.,0.),(.5,.5),(1.,1.)):
        crops = dev.detail(doc,plan,s,center,96)
        for crop,data in zip(crops,(a,y)):
            expected = dev.finish(dev.calibrate(data,plan,s),plan,s,bits=8)
            x,z = [round((n-96)*k) for n,k in zip((352,280),center)]
            np.testing.assert_array_equal(crop,expected[z:z+96,x:x+96])
    both = dev.restored(doc,plan,replace(s,protect=False))
    np.testing.assert_array_equal(both,rst.apply(a,s.restoration).image)
    assert dev.restored(doc,plan,replace(s,restoration=None)) is a
    with pytest.raises(ValueError):
        dev.restored(dev.Document(a.copy(),{}),plan,s)
    with pytest.raises(ValueError,match='선형'):
        dev.restored(dev.Document(a,{'nonlinear_history':['stretch']}),plan,s)
    assert dev.settings_from_dict(asdict(s))==s
    old = asdict(s)
    del old['restoration']
    assert dev.settings_from_dict(old)==replace(s,restoration=None)
