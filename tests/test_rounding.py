"""Shape correction in native linear coordinates, including saved recipes."""
from dataclasses import asdict,replace
import json

from astropy.io import fits
import numpy as np
import pytest
import tifffile as tf

from starweave import develop as dev, develop_io as io, restoration as rst, rounding


def _field(rgb=True):
    y,x=np.mgrid[:240,:324].astype('f')
    sky=.046+.00004*x-.000018*y
    pairs=[(55.8,46.1,.22,2.5),(144.3,59.4,1.68,3.3),(252.,48.,-.88,2.1),
           (42.,144.,2.1,2.),(154.,167.,.65,2.4),(263.,143.,2.78,2.6)]
    image=sky.copy()
    for i,(cx,cy,t,q) in enumerate(pairs):
        u=(x-cx)*np.cos(t)+(y-cy)*np.sin(t)
        v=(y-cy)*np.cos(t)-(x-cx)*np.sin(t)
        image+=np.exp(-.5*((u/(1.15*q))**2+(v/1.15)**2))*(.08+i*.027)
    if rgb:
        image=sky[...,None]+(image-sky)[...,None]*np.array([.63,.92,1.],'f')
    image+=np.random.default_rng(21).normal(0,.00014,image.shape)
    return image,sky,pairs


def _moments(stamp):
    y,x=np.indices(stamp.shape,dtype='d')
    signal=np.where(stamp>.003,stamp,0.)
    cx,cy=[(signal*z).sum()/signal.sum() for z in (x,y)]
    tensor=np.cov([x.ravel(),y.ravel()],aweights=signal.ravel())
    b,a=np.linalg.eigvalsh(tensor)
    return np.sqrt(a/b),np.array([cx,cy])


@pytest.mark.parametrize('rgb',[True,False])
def test_field_centroid_color_flux_and_strength(rgb):
    a,sky,positions=_field(rgb)
    old=a.copy()
    result=rounding.restore(a)
    assert result.info['count']==len(positions)
    assert result.info['size']==[324,240]
    json.dumps(result.info,allow_nan=False)
    np.testing.assert_array_equal(a,old)
    np.testing.assert_array_equal(a,rounding.restore(a,strength=0).image)
    np.testing.assert_allclose(rounding.restore(a,strength=.45).image,
                               .55*a+.45*result.image,atol=1.e-7)
    for x,y,_,_ in positions:
        sl=np.s_[int(y)-28:int(y)+29,int(x)-28:int(x)+29]
        delta=result.image[sl].astype('d')-a[sl]
        np.testing.assert_allclose(delta.sum((0,1)),0.,atol=1.e-6)
        stamps=[(v[sl].mean(2) if rgb else v[sl])-sky[sl] for v in (a,result.image)]
        before,c0=_moments(stamps[0])
        after,c1=_moments(stamps[1])
        assert after<1.18 and after<before
        assert np.linalg.norm(c1-c0)<.1


def test_protected_ground_blank_edge_invalid_channel_and_scaled_input():
    a,_,_=_field()
    a[:12]=0.
    a[59,144,1]=np.nan
    ground=np.indices(a.shape[:2])[0]>105
    b=rounding.restore(a,~ground)
    assert b.info['count']==2
    np.testing.assert_array_equal(a[ground],b.image[ground])
    np.testing.assert_array_equal(b.image[:13],a[:13])
    np.testing.assert_array_equal(b.image[40:80,120:170],a[40:80,120:170])
    high=rounding.restore(a*35000.,~ground)
    np.testing.assert_allclose(high.image/35000.,b.image,atol=2.e-6)


@pytest.mark.parametrize('theta',[0.,.35,1.27])
def test_long_uniform_tracking_plateau_is_not_a_clipped_disk(theta):
    from scipy.special import erf
    y,x=np.mgrid[-80:81,-80:81]
    u=x*np.cos(theta)+y*np.sin(theta)
    v=x*np.sin(theta)-y*np.cos(theta)
    track=.25*(erf((u+11)/1.41)-erf((u-11)/1.41))*np.exp(-.5*v*v)
    a=(.1+track).astype('f')
    out=rounding.restore(a)
    assert out.info['count']==1
    assert _moments(out.image-.1)[0]<1.18
    assert out.image.max()<=a.max()
    assert abs(np.sum(out.image-a,dtype='d'))<1.e-5


def test_round_pairs_saturation_and_smooth_sky_preserved():
    y,x=np.mgrid[:210,:320].astype('f')
    a=.1+x*.0002
    for cx,cy,s,q,amp in [(55,41,1.55,1,.17),(140,51,1.14,1,.15),
                          (147,51,1.1,1,.18),(232,48,2.,2.1,3.)]:
        a+=amp*np.exp(-.5*(((x-cx)/(s*q))**2+((y-cy)/s)**2))
    a+=.022*np.exp(-.5*(((x-146)/48)**2+((y-140)/14)**2))
    np.minimum(a,.76,out=a)
    out=rounding.restore(a)
    assert out.info['count']==0
    np.testing.assert_array_equal(out.image,a)


def test_halo_under_core_and_no_fabricated_secondary_peak():
    y,x=np.mgrid[-80:81,-80:81].astype('f')
    base=.04+.015/(1+(x*x+y*y)/32.)
    a=base+.5*np.exp(-.5*((x/2.3)**2+(y/1.07)**2))
    out=rounding.restore(a)
    assert out.info['count']==1
    assert out.image[80,80]>.3
    assert np.min(out.image[80,75:86])>.044
    assert abs(np.sum(out.image-a,dtype='d'))<1.e-4


@pytest.mark.parametrize('value',[False,1.001,-.1,np.nan,np.inf])
def test_validation(value):
    with pytest.raises(ValueError):
        rst.settings_from_dict(dict(asdict(rst.Settings()),roundness=value))
    with pytest.raises(ValueError):
        rounding.restore(np.ones((123,123),'f'),strength=value)


def test_cancel_no_change_and_legacy():
    a,_,_=_field()
    old=a.copy()
    legacy=asdict(rst.Settings())
    del legacy['roundness']
    assert rst.settings_from_dict(legacy).roundness==0.
    def check():
        if state[0]:
            raise InterruptedError
    state=[False]
    def progress(text):
        if 'px' in text:
            state[0]=True
    with pytest.raises(InterruptedError):
        rounding.restore(a,check=check,progress=progress)
    np.testing.assert_array_equal(a,old)


def test_export_combined_and_reopen(tmp_path):
    a,_,_=_field()
    p=tmp_path/'test.tif'
    tf.imwrite(p,a,photometric='rgb')
    doc=io.load_file(p)
    plan=dev.prepare(doc)
    single=rst.Settings(luma=0.,chroma=0.,strength=0.,roundness=1.)
    cfg=dev.Settings(neutral=False,auto_color=False,restoration=single)
    expected=rounding.restore(a).image
    np.testing.assert_array_equal(dev.restored(doc,plan,cfg),expected)
    out=io.save_result(tmp_path,doc,plan,cfg)
    assert io.read_settings(out/'settings.json')==cfg
    report=json.loads((out/'report.json').read_text(encoding='utf-8'))
    assert report['plan']['restoration']['rounding']['count']==6
    np.testing.assert_array_equal(fits.getdata(out/'calibrated.fits'),np.moveaxis(expected,-1,0))
    assert tf.imread(out/'final_16bit.tif').dtype==np.uint16
    # Every edit restarts from the same unmodified linear input.
    mixed=replace(single,fwhm=2.1,luma=.25,strength=.28,iterations=2)
    base=rst.apply(a,replace(mixed,roundness=0.)).image
    v=dev.restored(doc,plan,replace(cfg,restoration=mixed))
    np.testing.assert_allclose(v,rounding.restore(base).image,atol=1.e-7)
    np.testing.assert_array_equal(dev.restored(doc,plan,cfg),expected)
