"""Known-signal tests for curved structure protection, independent of detections."""
import cv2
import numpy as np
import pytest

from starweave import filaments


def _apply(image,base,active=None,gain=1.,check=lambda: None):
    if active is None:
        active=np.ones(image.shape[:2],bool)
    return filaments.refine(image,base,active,.00016,gain,check,lambda _:None)


def _field():
    y,x=np.indices((577,713),dtype='f')
    rng=np.random.default_rng(21)
    bg=.012+x*.000009+rng.normal(0.,.00045,x.shape).astype('f')
    gas=.019*np.exp(-.5*((np.hypot(x-296,y-291)-151)/2.6)**2)
    stars=.2*np.exp(-.5*(((x-447)/1.15)**2+((y-291)/1.05)**2))
    return bg,gas,stars


def test_restores_curved_gas_preserves_superposed_star():
    sky,gas,stars=_field()
    image=sky+gas+stars
    image.setflags(write=False)
    layer=sky.copy()
    result=_apply(image,layer)
    assert result['count']>=1 and result['pixels']>0
    assert np.abs(layer-(sky+gas)).sum()<.1*gas.sum()
    assert image[291,447]-layer[291,447]>=.99*stars[291,447]
    half=sky.copy()
    _apply(image,half,gain=.5)
    np.testing.assert_allclose(half, (sky+layer)*.5,atol=2.e-8)


def test_inactive_and_nan_are_never_filled():
    sky,gas,stars=_field()
    image=(sky+gas+stars)[...,None]*np.array([1.,.8,.7],'f')
    active=np.ones_like(sky,bool)
    active[:103]=False
    active[400:410,270:310]=False
    image[400:410,270:310]=np.nan
    first=image.copy()
    first[active]=np.repeat(sky[active,None],3,axis=1)
    second=first.copy()
    result=_apply(image,first,active)
    assert result['pixels']>0
    np.testing.assert_array_equal(first[~active],image[~active])
    image[~active]=100.
    _apply(image,second,active)
    np.testing.assert_array_equal(second[active],first[active])


def test_dense_stars_and_long_straight_exposure_trails_are_not_gas():
    sky,_,_=_field()
    y,x=np.indices(sky.shape,dtype='f')
    delta=np.zeros_like(sky)
    rng=np.random.default_rng(122)
    delta.ravel()[rng.choice(delta.size,1800,replace=False)]=rng.uniform(.02,.45,1800)
    points=cv2.GaussianBlur(delta,(9,9),1.4)
    trail=.071*np.exp(-.5*((.55*x+y-483.)/2.2)**2)
    crossing=.06*np.exp(-.5*((.2*x+y-228.)/2.9)**2)+.04*np.exp(-.5*((-.4*x+y-56.)/2.4)**2)
    for signal in (points,trail,crossing):
        base=sky.copy()
        _apply(sky+signal,base)
        assert abs(base-sky).sum()<.001*signal.sum()


def test_skip_and_cancel():
    sky,gas,_=_field()
    base=sky.copy()
    _apply(sky+gas,base,gain=0.)
    np.testing.assert_array_equal(base,sky)
    def cancel():
        raise InterruptedError
    with pytest.raises(InterruptedError):
        _apply(sky+gas,base,check=cancel)
    np.testing.assert_array_equal(base,sky)
