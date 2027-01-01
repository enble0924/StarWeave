"""Independent linear truth, edge stability and control tests for nightscapes."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from starweave import background as bg
from dataclasses import replace
def field():
    h,w=384,612
    y,x=np.mgrid[:h,:w].astype('f')
    y/=h-1
    x/=w-1
    points=((.0,.81),(.27,.78),(.5,.675),(.72,.76),(1.,.82))
    s=bg.Settings(mode="landscape",ridge=points)
    plane=140+60*x+74*y
    dome=330*np.exp((y-.81)*13.-((x-.84)/.205)**2)
    band=40*np.exp(-((x-.46-.08*(y-.25))/.043)**2-((y-.36)/.16)**2)
    dust=-28*np.exp(-((x-.49-.08*(y-.25))/.017)**2-((y-.35)/.115)**2)
    signal=(band+dust)[...,None]*[1.15,.95,.72]
    a=plane[...,None]+dome[...,None]*[1.25,.98,.75]+signal
    rng=np.random.default_rng(872)
    stellar=np.zeros_like(x)
    stellar[rng.integers(0,h,2200),rng.integers(0,w,2200)]=rng.uniform(200,1200,2200)
    stellar[:,280:323]*=1.65
    stellar[227,483]=70000.
    a+=gaussian_filter(stellar,1.1)[...,None]*[.78,.91,1.1]
    a+=rng.normal(0,1.2,size=a.shape)
    r=bg.find_boundary(a,s.mode,s.ridge)[0]
    d=(r-y*(h-1))/h
    a[d<=0]=50.
    return a.astype("f"),s,signal,d,x,y


def test_gradient_recovery_does_not_erase_stars_or_color_of_the_cloud():
    a,s,signal,d,x,y=field()
    m=bg.fit(a,s)
    old=bg.render(a,m,replace(s,low_glow=0.))
    b=bg.render(a,m,s)
    sky=(x>.68)&(x<.96)&(d>.08)&(d<.245)
    # Check each channel's bias against the ideal sky pedestal.
    def bias(im):
        return abs(np.median(im[sky],axis=0)-m.anchor)
    assert np.all(bias(b)<.28*bias(old))
    core=(signal.mean(2)>24)&(d>.23)
    recovered=np.median(b[core]-m.anchor,axis=0)/np.median(signal[core],axis=0)
    assert np.all(abs(recovered-1.)<.10)
    assert np.ptp(recovered)<.03
    def contrast(im):
        p=im[219:236,475:492].mean(2)
        return p[8,8]-np.median(p)
    assert abs(contrast(b)/contrast(a)-1.)<.003
    assert np.percentile(b[219:236,475:492].mean(2),5)>m.anchor-4.
    np.testing.assert_array_equal(b[d<=0],a[d<=0])
    np.testing.assert_array_equal(bg.render(a,m,replace(s,strength=0.)),a)
    half=bg.render(a,m,replace(s,low_glow=.5))
    upper=d>.14
    np.testing.assert_allclose(half[upper],.5*(b[upper]+old[upper]),atol=.0003,rtol=1e-6)
    np.testing.assert_allclose(bg.render(a,m,replace(s,strength=.5)),.5*(a+b),atol=.001)
    with pytest.raises(ValueError):
        bg.render(a,m,replace(s,low_glow=1.01))


@pytest.mark.parametrize("rgb",[True,False])
def test_shadow_knee_monotone_on_very_bright_horizon(rgb):
    # Sweep pixel intensity through the former contrast reversal while
    # holding the background estimate and altitude fixed.
    a=np.broadcast_to(np.linspace(0,1536,1537,dtype='f'),(100,1537)).copy()
    if rgb:
        a=np.repeat(a[...,None],3,axis=2)
    m=bg.Model(a.shape,np.full(1537,87.5),False,None,
               np.full((5,5,3 if rgb else 1),1024.,'f'),128.,{})
    b=bg.render(a,m)
    assert np.min(np.diff(b,axis=1))>=0.
    np.testing.assert_array_equal(b[88:],a[88:])
    np.testing.assert_array_equal(b[85,1024:],a[85,1024:]-896.)
    np.testing.assert_array_equal(b[:,0],0.)
    assert b[85,600].mean()>0.


def test_ground_and_view_are_reproducible_without_tile_edges():
    a,s,_,d,_,_=field()
    # Force a strong dome above a dark foreground and include masked edges.
    a[:4]=np.nan
    a[:,:7]=0.
    m=bg.fit(a,s)
    b=bg.render(a,m,s)
    lv=bg.levels(b,m)
    view=bg.presentation(b,m,lv,bits=16)
    before=bg.presentation(a,m,bg.levels(a,m),bits=16)
    np.testing.assert_array_equal(view[d<=0],before[d<=0])
    np.testing.assert_array_equal(view[:4],0)
    np.testing.assert_array_equal(view[:,:7],0)
    for top in (0,249,263,276,295,310,318):
        sl=slice(top,top+17)
        np.testing.assert_array_equal(bg.presentation(b[sl],m,lv,bits=16,top=top,shape=a.shape),view[sl])
    assert np.isfinite(m.surface).all() and np.isfinite(m.dome).all()


def test_sky_only_and_protected_plane_never_get_a_low_altitude_fit():
    a,s,_,_,_,_=field()
    for data,options in [(a[:210],bg.Settings(mode="sky")),(a,replace(s,diffuse=True))]:
        model=bg.fit(data,options)
        assert model.dome is None
        np.testing.assert_array_equal(bg.render(data,model,options),
                                      bg.render(data,model,replace(options,low_glow=0.)))
