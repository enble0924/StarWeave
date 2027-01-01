"""Recovery of stellar geometry using known elliptical point sources."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from starweave import elliptical as ell


def scene(major,minor,beta=None,bad=False,seed=170):
    rng = np.random.default_rng(seed)
    h,w = 405,565
    yy,xx = np.indices((h,w))
    a = .04+.025*yy/h-.006*xx/w+rng.normal(0,.00036,(h,w))
    points = np.mgrid[30:w-25:43,30:h-25:43].reshape(2,-1).T.astype(float)
    points += rng.uniform(-.5,.5,points.shape)
    truth = []

    def star(x,y,major,minor,theta,peak):
        xi,yi = round(x),round(y)
        box = np.s_[yi-16:yi+17,xi-16:xi+17]
        dx,dy = xx[box]-x,yy[box]-y
        u = dx*np.cos(theta)+dy*np.sin(theta)
        v = dy*np.cos(theta)-dx*np.sin(theta)
        z = 4.*((u/major)**2+(v/minor)**2)
        if beta is None:
            a[box] += peak*2**(-z)
        else:
            a[box] += peak*(1.+(2.**(1./beta)-1.)*z)**(-beta)

    for i,(x,y) in enumerate(points):
        t = (np.pi*i/17.)%np.pi
        kind = i%10 if bad else 0
        if kind==1:
            a[round(y),round(x)] = 1.2
        elif kind==2:
            star(x,y,major,minor,t,4.)
        elif kind==3:
            star(x,y,7.6,1.8,t,.15)
        elif kind==4:
            star(x,y,major,minor,t,.12)
            star(x+6,y,major,minor,t,.12)
        else:
            star(x,y,major,minor,t,rng.uniform(.10,.22))
            truth.append((x,y,t))
    return np.minimum(a,1.).astype('f'),np.asarray(truth)


@pytest.mark.parametrize('major,minor,beta',[(2.,1.6,None),(3.1,3.1,None),(4.,2.1,2.5),
                                           (7.,3.1,4.),(4.7,2.1,None),(2.6,2.1,3.4)])
def test_shape(major,minor,beta):
    a,truth = scene(major,minor,beta)
    rows = ell.measure(a)
    assert rows.shape[0]>.85*len(truth) and rows.shape[1]==8
    assert np.isfinite(rows).all() and rows.dtype==np.float64
    assert (rows[:,2]>=rows[:,3]).all()
    assert np.all((rows[:,4]>=0.)&(rows[:,4]<np.pi))
    d,idx = cKDTree(truth[:,:2]).query(rows[:,:2])
    assert np.percentile(d,95)<.04
    for i,true in enumerate((major,minor),2):
        assert np.percentile(abs(rows[:,i]/true-1.),95)<.03
    if major!=minor:
        assert np.percentile(abs(np.sin(rows[:,4]-truth[idx,2])),95)<.045
    assert np.median(rows[:,5])==pytest.approx(1./beta if beta else 0.,abs=.02)


def test_rejection_and_protection():
    a,truth = scene(4.2,2.6,beta=3.,bad=True)
    sky = np.indices(a.shape)[0] < 310
    a[~sky] *= 6.
    a[20:36,20:110] = np.nan
    rgb = a[...,None]*np.array([.6,1.,.7],np.float32)
    before=rgb.copy()
    rows = ell.measure(rgb,sky)
    assert len(rows)>29
    assert np.max(rows[:,1])<310
    assert np.max(cKDTree(truth[:,:2]).query(rows[:,:2])[0])<.07
    np.testing.assert_array_equal(rgb,before)


def test_empty_invalid_and_cancel():
    a,_ = scene(3.5,2.7)
    for image,mask in ((a[...,:28],None),(np.zeros_like(a),None),(a,np.ones((123,234),bool)),
                       (a,np.zeros_like(a,bool))):
        with pytest.raises(ValueError):
            ell.measure(image,mask)

    calls=0
    def cancel():
        nonlocal calls
        calls+=1
        if calls>7:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        ell.measure(a,check=cancel)


def test_jacobian_for_rotation_and_nearly_gaussian_wings():
    params = np.array([[.25,-.12,1.9,4.3,.32,.21,1.1,.01],
                       [-.13,.28,2.1,2.05,-.042,.0001,.9,.02]])
    data = np.zeros((2,len(ell._X)))
    _,jac = ell._residual(params,data,True)
    for j,delta in enumerate(np.eye(8)*1.e-6):
        diff = ell._residual(params+delta,data)-ell._residual(params-delta,data)
        np.testing.assert_allclose(diff/2.e-6,jac[:,j],atol=1.e-8,rtol=1.e-6)


def test_dense_center_cannot_displace_corner_stars():
    # Tile native stars and vary SNR, with the brightest stars in the middle.
    a,_ = scene(3.,2.1)
    frame = np.tile(a,(3,3))
    h,w = a.shape
    frame[h:2*h,w:2*w] *= 2.
    frame += np.random.default_rng(48).normal(0.,.001,frame.shape)
    rows = ell.measure(frame)
    assert len(rows)==512
    x,y = rows[:,:2].T
    for i in (x<w*.6,x>w*2.4):
        for j in (y<h*.6,y>h*2.4):
            assert np.count_nonzero(i&j)>=6
