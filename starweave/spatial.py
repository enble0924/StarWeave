"""Empirical, space-variant stellar PSFs in original pixel coordinates.

Fit widths in a log tensor: scalar size and two components of anisotropy.
An angle and the same angle plus pi are identical in this representation.
A robust quadratic trend and local residuals describe smooth optical errors.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from . import elliptical, psf


@dataclass(frozen=True)
class Field:
    shape: tuple
    fwhm: float
    stars: np.ndarray
    info: dict
    data: dict
    kernels: tuple
    max_width: float


def _encode(stars):
    a,b,t = stars[:,2:5].T
    e = .5*np.log(a/b)
    return np.column_stack((.5*np.log(a*b), e*np.cos(2*t), e*np.sin(2*t)))


def _design(xy):
    x,y = 2*xy.T-1
    return np.column_stack((np.ones(len(x)),x,y,x*x,x*y,y*y))


def _predict(xy, z, weight, points):
    """IRLS trend + robust locally averaged residual. Avoid extrapolating off sky."""
    x = _design(xy)
    mid = np.median(z,axis=0)
    robust = weight
    ridge = np.diag([.001,.09,.09,.25,.25,.25])
    for _ in range(5):
        wt = x.T*robust
        coeff = np.linalg.solve(wt@x+ridge,wt@(z-mid))
        residual = z-mid-x@coeff
        error = np.linalg.norm(residual,axis=1)
        scale = max(.035,np.median(error))
        robust = weight / (1.+(error/(2.*scale))**3)
    dist = cdist(points,xy,'sqeuclidean')
    radius = np.clip(2.3/np.sqrt(len(xy)),.092,.21)
    near = np.exp(-.5*dist/radius**2)*robust
    mass = near.sum(axis=1)
    # Use both the number of usable neighbours and their actual distance.
    support = np.clip(mass/4.,0.,1.)*np.exp(-np.maximum(0.,dist.min(axis=1)-.004)/.028)
    local = (near@residual)/(mass[:,None]+1.1)
    prediction = mid+support[:,None]*(_design(points)@coeff+local)
    return prediction,support,near


def _shape_at(stars,xy,z,weight,points):
    pred,support,near = _predict(xy,z,weight,points)
    avg = np.median(z[:,0])
    size = np.clip(pred[:,0],max(np.log(1.4),avg-.52),min(np.log(8.2),avg+.52))
    a,b = pred[:,1:].T
    anisotropy = np.minimum(np.hypot(a,b),.5*np.log(2.18))
    major = np.minimum(10.,np.exp(size+anisotropy))
    minor = np.maximum(1.25,np.exp(size-anisotropy))
    theta = .5*np.arctan2(b,a)%np.pi
    # Heavy wings are the least identifiable part of a noisy profile.
    # Shrink their local estimate toward the common median.
    tail = stars[:,5]
    common = np.median(tail)
    wing = common+support*(near@np.clip(tail-common,-.18,.18))/(near.sum(axis=1)+6.)
    return np.column_stack((major,minor,theta,np.clip(wing,0.,.40),support))


def _target(major,minor):
    # Keep most of the minor axis on elongated stars. This favours rounding
    # the long axis instead of making a narrow core narrower in both axes.
    return .74+.20*np.clip((major/minor-1.12)/.50,0.,1.)


def _kernel(major,minor,angle,tail):
    """Remove less blur along the short axis to retain a round resolution floor."""
    # Solve toward a finite circular target. Quadrature subtraction is exact
    # for Gaussians and serves as a width regularizer for winged profiles.
    target = _target(major,minor)*minor
    major = np.sqrt(major**2-target**2)
    minor = np.sqrt(minor**2-target**2)
    tail = tail if tail>.055 else 0.
    radius = min(15,max(3,int(np.ceil(major*(2.65 if tail else 1.6)))))
    y,x = np.mgrid[-radius:radius+1,-radius:radius+1]
    c,s = np.cos(angle),np.sin(angle)
    rr = ((c*x+s*y)/major)**2+((c*y-s*x)/minor)**2
    arr = psf._profile(rr,1.,tail)
    return (arr/arr.sum()).astype('f')


def _fit(stars,shape,check=lambda:None):
    h,w = shape
    xy = stars[:,:2]/[w-1,h-1]
    if (len(stars)<32 or min(np.ptp(xy,axis=0))<.32 or
            len(np.unique((xy*4).astype(int),axis=0))<5):
        raise ValueError('사진 여러 구역에 신뢰할 만한 별이 부족합니다.')
    z = _encode(stars)
    weight = np.clip(stars[:,7]/30.,.55,1.)/(1.+(stars[:,6]/.085)**2)
    # Compare held-out stars to a single *elliptical* predictor so the
    # spatial fit must earn its extra degrees of freedom, even on trails.
    folds = np.random.default_rng(707).permutation(len(xy))%4
    base = np.empty_like(z)
    local = np.empty_like(z)
    for i in range(4):
        check()
        train, test = folds!=i,folds==i
        base[test] = np.median(z[train],axis=0)
        local[test] = _predict(xy[train],z[train],weight[train],xy[test])[0]
    err = np.linalg.norm(local-z,axis=1)
    before = float(np.median(np.linalg.norm(base-z,axis=1)))
    after = float(np.median(err))
    if after>.20 or after>before*.965 or before-after<.004:
        raise ValueError('검증용 별에서 위치별 예측의 개선이 충분하지 않습니다.')
    good = err<max(.12,2.9*after)
    xy,z,weight,stars = xy[good],z[good],weight[good],stars[good]
    if len(stars)<24:
        raise ValueError('모양이 일관된 별의 수가 부족합니다.')
    width = float(np.exp(np.median(z[:,0])))
    # Below two samples across the typical half-maximum, centroid phase
    # can dominate the inferred orientation. Do not invert that direction.
    if width<2.:
        raise ValueError('대표 별 폭이 2픽셀 미만이라 위치별 방향 측정을 보류했습니다.')
    if width>9.:
        raise ValueError('대표 별 폭이 자동 측정 범위를 벗어납니다.')
    gx,gy = np.meshgrid(np.linspace(.05,.95,7),np.linspace(.05,.95,5))
    points = np.column_stack((gx.ravel(),gy.ravel()))
    values = _shape_at(stars,xy,z,weight,points)
    grid = []
    kernels = []
    for (x,y),(a,b,t,wing,c) in zip(points,values):
        kernels.append(_kernel(a,b,t,wing))
        grid.append(dict(x=float(x),y=float(y),major=float(a),minor=float(b),
                         target_fwhm=float(_target(a,b)*b),
                         angle=float(np.degrees(t)),tail=float(wing),confidence=float(c)))
    data = dict(rows=3,cols=4,nodes=[grid[7*y+x] for y in (0,2,4) for x in (0,2,4,6)],
                grid_rows=5,grid_cols=7,grid=grid,validation_before=before,validation_after=after,
                validation_stars=len(err),validation_folds=4,validation_metric='median log-tensor distance',
                validation_reference='single elliptical PSF')
    info = dict(method='Spatial elliptical',automatic=True,matches=len(stars),fwhm=width,
                coverage=np.ptp(xy,axis=0).tolist(),profile_rms=float(np.median(stars[:,6])))
    return Field(shape,width,stars[:,:2].copy(),info,data,tuple(kernels),float(values[:,0].max()))


def estimate(image,sky=None,check=lambda:None):
    stars = elliptical.measure(image,sky,check)
    return _fit(stars,image.shape[:2],check)


def _weights(length,count,lo,hi):
    # Center the outermost knots just inside the frame. Hold their shape
    # constant for the last 5%, where fewer untruncated stars are measurable.
    pos = (np.arange(lo,hi,dtype=float)/(length-1)-.05)*((count-1)/.9)
    pos = np.clip(pos,0.,count-1.)
    return [np.maximum(0.,1.-abs(pos-i)).astype('f') for i in range(count)]


class Operator:
    """H(x) = sum K_i * (w_i x). Its transpose reverses the order.

    Bilinear weights at each source pixel sum to one. Each symmetric kernel
    is normalized. Convolve only the support rectangle plus kernel halo.
    Absolute frame coordinates make the same model valid in every strip.
    """

    def __init__(self,field,top,rows):
        h,w = field.shape
        self.parts = []
        self.elongation = np.zeros((rows,w),'f')
        xs = _weights(w,7,0,w)
        ys = _weights(h,5,top,top+rows)
        for i,k in enumerate(field.kernels):
            wx,wy = xs[i%7],ys[i//7]
            x,y = np.flatnonzero(wx),np.flatnonzero(wy)
            if not len(x) or not len(y):
                continue
            r = len(k)//2
            ix = slice(max(0,x[0]-r),min(w,x[-1]+r+1))
            iy = slice(max(0,y[0]-r),min(rows,y[-1]+r+1))
            weight = wy[iy,None]*wx[None,ix]
            self.parts.append(((iy,ix),weight,k))
            node = field.data['grid'][i]
            elongation = np.clip((node['major']/node['minor']-1.08)/.52,0.,1.)
            self.elongation[iy,ix] += weight*float(elongation*node['confidence'])
        # H^T 1 accounts for support truncated at real image edges.
        self.sensitivity = np.maximum(self.adjoint(np.ones((rows,w),'f')),.05)

    def forward(self,a):
        result = np.zeros_like(a)
        for sl,weight,k in self.parts:
            result[sl] += cv2.filter2D(a[sl]*weight,-1,k,borderType=cv2.BORDER_CONSTANT)
        return result

    def adjoint(self,b):
        result = np.zeros_like(b)
        for sl,weight,k in self.parts:
            result[sl] += weight*cv2.filter2D(b[sl],-1,k,borderType=cv2.BORDER_CONSTANT)
        return result
