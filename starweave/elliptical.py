"""Fit native stellar profiles without an angle singularity for round stars."""
from __future__ import annotations

import numpy as np

from . import psf

# A rotated profile is a circular one evaluated in sheared coordinates.
# Using a triangular factor keeps the precision matrix positive definite and
# well conditioned even if the major and minor widths are equal.
_LO = [-2., -2., .85, .85, -1.35, .0001, .65, -.17]
_HI = [ 2.,  2., 12., 12.,  1.35, .66,   2.,  .17]
_X, _Y = psf._POS.T


def _residual(p, data, jacobian=False):
    x, y, sx, sy, tilt, tail, peak, base = p.T[:, :, None]
    dy = _Y-y
    dx = _X-x+tilt*dy
    ex = 4.*(dx/sx)**2
    ey = 4.*(dy/sy)**2
    radius = ex+ey
    slope = np.expm1(psf._LOG2*tail)
    z = slope*radius
    log = np.log1p(z)
    profile = np.exp(-log/tail)
    residual = base+peak*profile-data
    if not jacobian:
        return residual
    common = peak*profile/(tail*(1.+z))
    scale = slope*common
    gx = 8.*scale*dx/sx**2
    gy = 8.*scale*dy/sy**2+gx*tilt
    wing = common*((1.+z)*log/tail-radius*(1.+slope)*psf._LOG2)
    j = np.stack((gx, gy, 2.*scale*ex/sx, 2.*scale*ey/sy, -gx*dy,
                  wing, profile, np.ones_like(profile)), axis=1)
    return residual, j


def _fit(patches, check):
    """Batched damped least squares with a per-star pseudo-Huber loss."""
    px, py, dx, dy, widths, snr = patches[:, :6].T
    data = patches[:, 6:]
    n = len(patches)
    p = np.ones((n,8))
    p[:,0], p[:,1] = dx,dy
    p[:,2:4] = np.clip(widths[:,None]*.9,1.3,9.)
    p[:,4], p[:,5], p[:,7] = 0.,.2,0.
    eps = np.maximum(.018,1./snr[:,None])**2
    damping = np.full(n, .025)
    done = np.zeros(n,bool)
    diag = np.arange(8)
    for _ in range(22):
        check()
        idx, = np.nonzero(~done)
        if not len(idx):
            break
        v = p[idx]
        residual, j = _residual(v,data[idx],True)
        loss = np.sqrt(eps[idx]+residual**2)
        weighted = j/loss[:,None]
        normal = weighted @ j.transpose(0,2,1)
        rhs = weighted @ residual[...,None]
        normal[:,diag,diag] *= 1.+damping[idx,None]
        normal[:,diag,diag] += 1.e-9
        candidate = np.clip(v-np.linalg.solve(normal,rhs)[...,0],_LO,_HI)
        trial = _residual(candidate,data[idx])
        improvement = np.sum(loss-np.sqrt(eps[idx]+trial**2),axis=1)
        accepted = idx[improvement>=0]
        p[accepted] = candidate[improvement>=0]
        damping[idx] *= np.where(improvement>=0,.35,6.)
        done[idx] = ((improvement>=0)&(improvement<1.e-7)) | (damping[idx]>1.e5)

    x, y, sx, sy, tilt, tail, peak, base = p.T
    matrix = np.zeros((n,2,2))
    matrix[:,0,0] = 1./sx**2
    matrix[:,0,1] = matrix[:,1,0] = tilt/sx**2
    matrix[:,1,1] = 1./sy**2+tilt**2/sx**2
    # The longest axis corresponds to the smallest eigenvalue of precision.
    values, axes = np.linalg.eigh(matrix)
    major, minor = 1./np.sqrt(values.T)
    angle = np.arctan2(axes[:,1,0], axes[:,0,0]) % np.pi
    # Evaluate unweighted residuals as well. A robust fit can otherwise hide
    # clipped cores, nearby companions or asymmetric trails in the wings.
    r2 = (_X-x[:,None])**2+(_Y-y[:,None])**2
    core = r2 <= np.maximum(6.25,major*minor)[:,None]
    error = _residual(p,data)/peak[:,None]
    rms = np.sqrt(np.sum(core*error**2,axis=1)/core.sum(axis=1))
    valid = ((minor>1.12)&(major<10.5)&(major/minor<2.4)
             &(abs(base)<.14)&(rms<.095)&(np.max(abs(error),axis=1)<.30)
             &(np.hypot(x,y)<1.85))
    return np.column_stack((px+x,py+y,major,minor,angle,tail,rms,snr))[valid]


def _sample(patches,shape,check):
    h,w = shape
    cell = (patches[:,0]*12/w).astype(int)+12*(patches[:,1]*10/h).astype(int)
    ranks = np.empty(len(cell),int)
    for c in np.unique(cell):
        idx, = np.nonzero(cell==c)
        ranks[idx[np.argsort(-patches[idx,5])]] = np.arange(len(idx))
    # Round-robin across the field so a rich central cluster cannot displace
    # faint but informative stars in the corners.
    order = np.lexsort((-patches[:,5],ranks))[:1200]
    groups = []
    for i in range(0,len(order),96):
        check()
        groups.append(_fit(patches[order[i:i+96]],check))
        if sum(map(len,groups))>=512:
            break
    if not groups or not any(map(len,groups)):
        raise ValueError(psf._FAIL)
    check()
    return np.vstack(groups)[:512]


def measure(image,sky=None,check=lambda:None):
    """Return rows of x,y,major,minor,angle,1/beta,RMS,SNR in original pixels.

    The angle of the major axis increases clockwise from the horizontal in
    image coordinates. It is in radians modulo pi. Ignore it on round stars.
    """
    check()
    a = np.asarray(image)
    if a.ndim==2:
        a = a[...,None]
    if a.ndim!=3 or a.shape[2] not in (1,3) or min(a.shape[:2])<32:
        raise ValueError('별 폭 측정에는 32픽셀 이상의 흑백 또는 RGB 영상이 필요합니다.')
    h,w = a.shape[:2]
    if sky is not None:
        sky = np.asarray(sky,bool)
        if sky.shape!=(h,w):
            raise ValueError('하늘 마스크와 사진의 크기가 다릅니다.')
    peaks = psf._candidates(np.broadcast_to(a,(h,w,3)),sky,check)
    if not len(peaks):
        raise ValueError(psf._FAIL)
    patches = psf._patches(a,sky,peaks,check,max_variance_ratio=6.7)
    return _sample(patches,(h,w),check)
