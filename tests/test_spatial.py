"""Independent checks of space-variant PSF inference and deconvolution."""
from dataclasses import asdict,replace
import json
import cv2
import numpy as np
import pytest
from astropy.io import fits
from starweave import spatial,restoration as rst,develop as dev,develop_io as io


def _stars(shape=(415,560), uniform=False):
    h,w = shape
    y,x = np.mgrid[26:h-22:38,26:w-22:38].reshape(2,-1)
    u,v = 2*x/(w-1)-1, 2*y/(h-1)-1
    angle = np.arctan2(v,u)%np.pi
    if uniform:
        a,b = np.full_like(u,3.),np.full_like(u,3.)
    else:
        a,b = 2.8+1.56*(u*u+v*v),2.8-.15*(u*u+v*v)
    return np.column_stack((x,y,a,b,angle,np.zeros(len(x)),np.full(len(x),.02),np.full(len(x),75.)))


def _test_image(uniform=False):
    shape=(415,560)
    stars=_stars(shape,uniform)
    a=np.random.default_rng(34).normal(.07,.00015,shape)
    for x,y,major,minor,t,*_ in stars:
        sl=np.s_[int(y)-14:int(y)+15,int(x)-14:int(x)+15]
        dy,dx=np.mgrid[-14:15,-14:15]
        u,v=np.cos(t)*dx+np.sin(t)*dy,-np.sin(t)*dx+np.cos(t)*dy
        a[sl]+=.17*np.exp(-4*np.log(2)*((u/major)**2+(v/minor)**2))
    return a.astype('f'),stars


def test_radial_field_and_periodic_angles():
    stars=_stars()
    model=spatial._fit(stars,(415,560))
    assert model.data['validation_after']<.35*model.data['validation_before']
    assert len(model.data['nodes'])==12 and len(model.kernels)==35
    assert model.data['grid'][0]['major']>model.data['grid'][17]['major']+1.65
    for idx,expected in [(0,45),(6,135),(28,135),(34,45)]:
        node=model.data['grid'][idx]
        assert abs(node['angle']-expected)<5.
    for k in model.kernels:
        np.testing.assert_allclose(k.sum(),1.,atol=2.e-7)
        assert np.all(k>=0.) and np.isfinite(k).all()
        np.testing.assert_array_equal(k,k[::-1,::-1])
    stars[::2,4]+=np.pi
    other=spatial._fit(stars,(415,560))
    for x,y in zip(model.kernels,other.kernels):
        np.testing.assert_allclose(x,y,atol=2.e-7)


def test_field_adjoint_partition_and_coordinates():
    f=spatial._fit(_stars((415,560)),(415,560))
    op=spatial.Operator(f,0,415)
    rng=np.random.default_rng(87)
    a,b=rng.normal(size=(2,415,560)).astype('f')
    weights=np.zeros_like(a)
    for sl,wt,k in op.parts:
        weights[sl]+=wt
    np.testing.assert_allclose(weights,1.,atol=2.e-7)
    inner1=np.sum(op.forward(a)*b,dtype=float)
    inner2=np.sum(a*op.adjoint(b),dtype=float)
    assert inner1==pytest.approx(inner2,rel=5e-6,abs=4e-5)
    assert .2 < op.sensitivity.min() and op.sensitivity.max()<=1.00001
    strip=spatial.Operator(f,50,270)
    for fn in ('forward','adjoint'):
        block=getattr(strip,fn)(a[50:320])[20:-20]
        np.testing.assert_allclose(block,getattr(op,fn)(a)[70:300],atol=1.e-6)


def test_cross_validation_and_unsupported_extrapolation():
    stars=_stars()
    for bad in [stars[:10],_stars(uniform=True)]:
        with pytest.raises(ValueError):spatial._fit(bad,(415,560))
    # Nothing measured in the lower third. The floor should not be extrapolated.
    field=spatial._fit(stars[stars[:,1]<250],(415,560))
    assert max(n['confidence'] for n in field.data['nodes'][-4:])<.05
    broken=stars.copy()
    rng=np.random.default_rng(8)
    broken[:,2:5]=broken[rng.permutation(len(stars)),2:5]
    with pytest.raises(ValueError):spatial._fit(broken,(415,560))


def test_undersampled_field_does_not_invert_pixel_phase():
    stars=_stars()
    stars[:,2:4]*=.58
    with pytest.raises(ValueError,match='2픽셀'):
        spatial._fit(stars,(415,560))


def _corner_stats(image,stars):
    ratios,core_ratios,flux=[],[],[]
    for x,y,_,_,theta,*_ in stars:
        if min(x,560-x)>120 or min(y,415-y)>95:
            continue
        a=image[int(y)-10:int(y)+11,int(x)-10:int(x)+11]-.07
        flux.append(a.sum())
        dy,dx=np.mgrid[-10:11,-10:11]
        weights=np.maximum(a-.001,0.)
        u=np.stack([dx.ravel(),dy.ravel()])
        cov=(u*weights.ravel())@u.T
        lo,hi=np.linalg.eigvalsh(cov)
        ratios.append(np.sqrt(hi/lo))
        # Measure FWHM along the known synthetic axes independently of the
        # restoration estimator, plus a second moment including the wings.
        t=theta+np.arange(4)*np.pi/2
        radii=np.arange(0.,7.,.025)[:,None]
        rays=cv2.remap(a,(10+radii*np.cos(t)).astype('f'),
                       (10+radii*np.sin(t)).astype('f'),cv2.INTER_LANCZOS4)
        widths=(rays<.5*a[10,10]).argmax(axis=0).reshape(2,2).sum(axis=0)
        core_ratios.append(widths[0]/widths[1])
    return np.median(ratios),np.median(core_ratios),np.array(flux)


def test_real_operator_rounds_corner_stars_and_protects_flux():
    a,stars=_test_image()
    s=rst.Settings(luma=0.,chroma=0.)
    r=rst.apply(a,s,rows=64)
    assert r.info['spatial'] and r.info['stars']>=65
    json.dumps(r.info,allow_nan=False)
    full=rst.apply(a,s,rows=len(a))
    np.testing.assert_allclose(full.image,r.image,rtol=1e-5,atol=2e-6)
    ratio,core,energy=_corner_stats(a,stars)
    improved,new_core,measured=_corner_stats(r.image,stars)
    assert improved<ratio
    assert new_core<core*.9
    assert np.median(np.abs(measured/energy-1))<.002
    assert r.image.min()>.068
    assert not rst.apply(a,replace(s,fwhm=3.)).info['spatial']


def test_global_fallback_and_06_settings():
    a,_=_test_image(uniform=True)
    legacy=asdict(rst.Settings())
    del legacy['spatial']
    settings=rst.settings_from_dict(legacy)
    assert not settings.spatial
    with pytest.raises(ValueError):
        rst.settings_from_dict(dict(legacy,spatial=1))
    auto=rst.apply(a)
    assert auto.info['deconvolved'] and not auto.info['spatial']
    assert '단일 PSF' in auto.info['warning']
    np.testing.assert_array_equal(auto.image,rst.apply(a,settings).image)


def test_unchanged_foreground_and_saved_psf(tmp_path):
    a,_=_test_image()
    ridge=np.full(a.shape[1],300.)
    a[300:]=.9
    a[:10]=np.nan
    src=tmp_path/'linear.fits'
    fits.writeto(src,a)
    doc=io.load_file(src)
    doc.ridge=ridge
    doc.inverted=False
    plan=dev.prepare(doc)
    s=dev.Settings(restoration=rst.Settings(iterations=3))
    preview=dev.preview(doc,plan,s)
    assert preview.restoration_before is not None
    restored=dev.restored(doc,plan,s)
    np.testing.assert_array_equal(restored[300:],a[300:])
    np.testing.assert_array_equal(restored[:10],a[:10])
    target=io.save_result(tmp_path,doc,plan,s)
    assert io.read_settings(target/'settings.json')==s
    report=json.loads((target/'report.json').read_text('utf8'))
    analysis=report['plan']['restoration']
    assert analysis['spatial'] and len(analysis['field']['grid'])==35
    assert 'Spatial PSF' in str(fits.getheader(target/'calibrated.fits')['HISTORY'])
    np.testing.assert_array_equal(fits.getdata(target/'calibrated.fits'),restored)
