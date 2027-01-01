"""Checks for halo measurements independent of the compact detector."""
import json

import numpy as np
import pytest

from starweave import halos


def _scene(color=True):
    y,x=np.mgrid[-184:185,-184:185].astype('f')
    r=np.hypot(x,y)
    sky=.082+.00013*x-.000085*y
    wing=.008*np.exp(-.5*(r/38.)**2)
    star=.75*np.exp(-.5*(r/1.65)**2)
    if color:
        sky=sky[...,None]*np.array([.73,.86,1.],'f')
        wing=wing[...,None]*np.array([.34,.74,1.],'f')
        star=star[...,None]*np.array([.52,.82,1.],'f')
    sky+=np.random.default_rng(104).normal(0.,.000095,sky.shape)
    return sky+star+wing,sky+wing,sky,r


@pytest.mark.parametrize('color',[False,True])
def test_halo_on_sloping_background(color):
    a,b,sky,r=_scene(color)
    a.setflags(write=False)
    original=b.copy()
    info=halos.refine(a,b,r>=0,.00004,1.)
    assert info['count']==1
    assert info['example']==[184,184]
    json.dumps(info,allow_nan=False)
    inside=r<108
    assert np.abs(b-sky)[inside].mean()<np.abs(original-sky)[inside].mean()*.21
    assert np.min(b-sky)>-.00025
    np.testing.assert_array_equal(b[r>175],original[r>175])
    half=original.copy()
    halos.refine(a,half,r>=0,.00004,.5)
    np.testing.assert_allclose(half,.5*(b+original),atol=2.e-7)


def test_previously_filled_core_loses_artificial_color_gradient():
    a,b,sky,r=_scene()
    y,x=np.mgrid[-184:185,-184:185].astype('f')
    # A biased RGB gradient inside an earlier compact fill cannot be
    # corrected by radial subtraction alone.
    b[r<15]+=x[r<15,None]*np.array([.00020,0.,-.00025])
    initial=np.abs(b[r<10]-sky[r<10]).mean()
    info=halos.refine(a,b,r>=0,.00004,1.)
    assert info['count']==1
    assert np.abs(b[r<10]-sky[r<10]).mean()<.14*initial


def test_reject_unanchored_diffuse_light_and_filament():
    a,_,_,r=_scene(False)
    y,x=np.mgrid[-184:185,-184:185].astype('f')
    cloud=.014*np.exp(-.5*(r/47.)**2)
    for a in [cloud,cloud+.03*np.exp(-.5*((y+.27*x)/4.5)**2)]:
        a+=np.random.default_rng(105).normal(0.,.00005,a.shape)
        layer=a.copy()
        assert halos.refine(a,layer,r>=0,.000023,1.)['count']==0
        np.testing.assert_array_equal(layer,a)


def test_horizon_mask_and_missing_data():
    a,b,_,r=_scene()
    valid=np.ones(r.shape,bool)
    valid[:35]=False
    valid[-43:]=False
    valid[37:40,42:57]=False
    b[~valid]=np.nan
    b2=b.copy()
    a[~valid]=100.
    halos.refine(a,b,valid,.00004,1.)
    a[~valid]=np.nan
    halos.refine(a,b2,valid,.00004,1.)
    np.testing.assert_array_equal(b,b2)
    assert np.isfinite(b[valid]).all()
    assert np.isnan(b[~valid]).all()


def test_halo_control_cancel_and_scaling():
    a,b,_,r=_scene()
    original=b.copy()
    assert halos.refine(a,b,r>=0,.00004,0.)['count']==0
    np.testing.assert_array_equal(original,b)
    with pytest.raises(ValueError):
        halos.refine(a,b,r>=0,.00004,-1.)
    with pytest.raises(InterruptedError):
        halos.refine(a,b,r>=0,.00004,1.,lambda:(_ for _ in ()).throw(InterruptedError))
    halos.refine(a,b,r>=0,.00004,1.)
    scale=65535.
    original*=scale
    halos.refine(a*scale,original,r>=0,.00004*scale,1.)
    np.testing.assert_allclose(b,original/scale,atol=2.e-7)


def test_eccentric_star_without_round_core():
    _,_,sky,r=_scene(False)
    y,x=np.mgrid[-184:185,-184:185].astype('f')
    trail=.56*np.exp(-.5*((x/14.)**2+(y/1.1)**2))
    b=sky+.006*np.exp(-.5*(r/38.)**2)
    a=b+trail
    original=b.copy()
    assert halos.refine(a,b,r>=0,.00004,1.)['count']==0
    np.testing.assert_array_equal(b,original)


def test_star_on_broad_asymmetric_cloud():
    _,_,sky,r=_scene(False)
    y,x=np.mgrid[-184:185,-184:185].astype('f')
    cloud=.016*np.exp(-.5*((x/47.)**2+(y/106.)**2))
    star=.75*np.exp(-.5*(r/1.65)**2)
    b=sky+cloud
    a=b+star
    original=b.copy()
    halos.refine(a,b,r>=0,.00004,1.)
    assert (original-b).sum()<.05*cloud.sum()
