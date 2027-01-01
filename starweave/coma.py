"""Residual coma in linear data. Angular moments detect lopsided or triangular
wings even when the core is already round. Redistribute only measured light
in the star aperture. The radial profile, centroid and colors are local.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .rounding import Result, _grid, _moments, _peaks, _plane, _ramp
from .separation import _active, _light, _noise


def _odd(z, x, y, sigma, *, wide=False):
    """Dipole and trefoil of the wings, relative to the stellar head.

    Symmetric astigmatism, defocus and tracking errors have no odd modes.
    Include an uncertainty term for the energy of independent noise in the
    same aperture. A fixed lower bound covers pixel sampling of a small PSF.
    """
    d2 = x*x+y*y
    d = np.sqrt(d2)
    wt = (_ramp((d-4.3)/2.2)*_ramp((10.5-d)/2.5) if wide else
          _ramp((d-1.3)/1.6)*_ramp((9.-d)/3.5))
    z = np.maximum(z, 0.)*wt
    weight = np.maximum(z.sum(axis=1), 1.e-24)
    x = x/np.maximum(d, .5)
    y = y/np.maximum(d, .5)
    def modulus(c, s):
        return np.hypot((c*z).sum(1),(s*z).sum(1))/weight
    one = modulus(x,y)
    three = modulus(x*(x*x-3*y*y),y*(3*x*x-y*y))
    err = sigma[:,0]*np.sqrt((wt**2).sum(1))/weight
    return np.hypot(one, 1.4*three), err


def _candidates(lum, soft, pts, noise):
    iy,ix,x,y,outer = _grid(11)
    pos = (pts[:,0,None]+iy,pts[:,1,None]+ix)
    samples = lum[pos]
    plane = _plane(samples,x,y,outer)
    residual = samples-plane
    sig = np.maximum(1.48*np.median(abs(residual[:,outer]),axis=1,keepdims=True), noise*1.35)
    core = soft[pos]-plane
    peak = core[:,len(x)//2,None]
    # Estimate the head independently of the tail. A distant second
    # maximum or an extended filament must not determine this centroid.
    z = np.maximum(core-.27*peak,0.)
    z[:,x*x+y*y>5.6**2] = 0.
    cx,cy,a,b,_,_ = _moments(z,x,y)
    snr = peak/sig
    score,error = _odd(core,x-cx,y-cy,sig)
    # A bright, round core may hide an asymmetric flare in the outer wings.
    # Penalize the wider annulus more aggressively for extra sky noise.
    tail,terr = _odd(core,x-cx,y-cy,sig,wide=True)
    wide = (tail-4.*terr > score-2.7*error) & (snr[:,0]>35)
    use = ((snr > 11.) & (a > .65) & (a < 3.1) & (b > .53)
           & (a < 2.7*b) & (np.hypot(cx,cy) < 1.35))[:,0]
    use &= (score > .073+2.5*error) | (wide & (tail>.075+3.*terr))
    return pts[use], np.column_stack((cx,cy,peak/noise,wide,np.where(wide,tail,score)))[use]


def _profile(z, d, r):
    """Annular flux density sampled on the actual pixel grid, including
    fractional pixel areas. A monotone radial law cannot introduce a ring.
    """
    index = d/.75
    i = index.astype(int)
    f = index-i
    bins = max(int(i.max())+2, 3)
    def bin_sums(values):
        return (np.bincount(i, (1.-f)*values, minlength=bins)
                + np.bincount(i+1, f*values, minlength=bins))
    density = bin_sums(z)/np.maximum(bin_sums(1.),1.e-10)
    if density[0] <= 0:
        density[0] = density[1]
    density = np.maximum(np.minimum.accumulate(density),0.)
    return (density[i]*(1.-f)+density[i+1]*f)*_ramp((r-d)/1.65)


def _transfer(a,soft,y0,x0,metrics,r,noise):
    iy,ix,x,y,outer = _grid(r)
    cx,cy = metrics[:2]
    pos = y0+iy,x0+ix
    samples = a[pos]
    if a.ndim==2:
        samples = samples[:,None]
    planes = np.stack([_plane(p[None],x,y,outer)[0] for p in samples.T],axis=1)
    raw = samples-planes
    rgb = np.array([.25,.5,.25],'f') if a.ndim==3 else np.array([1.],'f')
    signal = raw@rgb
    sub = soft[pos]-planes@rgb
    peak = float(sub[len(x)//2])
    d = np.hypot(x-cx,y-cy)
    # For chromatic aberrations and censored stars, do not invent missing
    # light. A plateau, a resolved companion or a flat source is left alone.
    central = (d < 5.)
    high = np.max(samples[central],axis=0)
    if np.any(np.sum(samples[central]>=high-.023*np.max(raw[central],axis=0),axis=0)>=6):
        return None
    side = 2*r+1
    maxima = cv2.dilate(sub.reshape(side,side),np.ones((3,3),'u1')).ravel()
    sig = max(1.35*noise,1.48*float(np.median(abs(signal[outer]))))
    bright = ((maxima==sub)&(d>2.6)&(d<r*.88)&(sub>max(3.7*sig,.009*peak)))
    if bright.any():
        k = ((iy[bright]//2+r)*side+ix[bright]//2+r)
        if np.any(sub[k]<.85*sub[bright]):
            return None
    # The broad detector can merge unequal binary stars. Look for a saddle
    # again in the nearly native PSF before redistributing any wing light.
    sharp = cv2.GaussianBlur(signal.reshape(side,side),(3,3),.4)
    secondary = (sharp==cv2.dilate(sharp,np.ones((3,3),'u1'))).ravel()
    secondary &= (d>2.6)&(d<7.5)&(sharp.ravel()>max(6.*sig,.22*peak))
    if secondary.any():
        k = (iy[secondary]//2+r)*side+ix[secondary]//2+r
        if np.any(sharp.ravel()[k]<.8*sharp.ravel()[secondary]):
            return None
    # A faint companion need not be resolved as a separate maximum. An
    # outer wing cannot get much brighter as it moves away from the core.
    # Check only significant excursions, not noise or the halo pedestal.
    far = (d>4.5)&(d<.8*r)&(sub>max(.08*peak,7.*sig))
    if far.any():
        k = (iy[far]//2+r)*side+ix[far]//2+r
        if np.any(sub[k]<.49*sub[far]):
            return None
    # Preserve background texture. Avoid selecting individual positive noise
    # values in dark wings, which would produce black crescents.
    smooth = cv2.GaussianBlur(samples.reshape(side,side,-1),(5,5),.8).reshape(samples.shape)
    fine = samples-smooth
    scatter = np.maximum(1.48*np.median(abs(fine[outer]),axis=0),noise)
    texture = fine*np.minimum(1.,scatter/np.maximum(abs(fine),1.e-24))
    footprint = _ramp((.94*r-d)/(.28*r))
    aperture = footprint*np.maximum(_ramp((sub/sig-.55)/2.),_ramp((4.-d)/2.))
    star = (raw-texture)*aperture[:,None]
    energy = star.sum(0,dtype='d')
    if energy.min() <= 0:
        return None
    z = star@rgb
    total = float(energy@rgb)
    u,v = np.sum(z*x)/total, np.sum(z*y)/total
    if np.hypot(u-cx,v-cy)>1.5 or np.hypot(u,v)>2.:
        return None
    dist = np.hypot(x-u,y-v)
    psf = _profile(z,dist,r)
    norm = psf.sum()
    if not norm > 1.e-20:
        return None
    psf /= norm
    delta = psf[:,None]*energy-star
    if np.any(np.max(samples+delta,0)>high+np.max(raw,axis=0)*.08):
        return None
    return delta


def restore(image,sky=None,strength=1.,check=lambda:None,progress=lambda s:None):
    """Flux-conserving aperture correction for asymmetric isolated stars."""
    if (isinstance(strength,bool) or not isinstance(strength,(float,int,np.floating))
            or not 0.<=strength<=1.):
        raise ValueError('코마 보정 강도는 0~100% 사이로 설정하세요.')
    check()
    a = np.asarray(image,dtype='f')
    active = _active(a,sky)
    h,w = active.shape
    out = a.copy(order='C')
    info = dict(count=0, size=[w,h],noise=0.,before=None,after=None,warning='',
                strength=float(strength),method='odd PSF harmonics and measured radial energy transfer')
    if not strength or not active.any():
        return Result(out,info)
    progress('별 중심과 꼬리의 비대칭을 측정하는 중…')
    noise = float(_noise(a,active,check))
    lum = _light(a)
    candidates,soft = _peaks(lum,active,noise,check)
    distance = cv2.distanceTransform(active.astype('u1'),cv2.DIST_C,3)
    margin = distance[tuple(candidates.T)]
    margin = np.minimum(margin,np.min(np.minimum(candidates+1,np.array([h,w])-candidates),axis=1))
    del distance
    pts = candidates[margin>11]
    bounds = {tuple(p):int(m-1) for p,m in zip(candidates,margin)}
    nearest = cKDTree(candidates)
    info.update(noise=noise,candidates=len(pts))
    occupied = np.zeros((h,w),'u1')
    best = 0.
    before,after = [],[]
    for start in range(0,len(pts),256):
        check()
        progress(f'코마 보정  ·  {start*100//len(pts)}%')
        stars,params = _candidates(lum,soft,pts[start:start+256],noise)
        gaps = nearest.query(stars,k=2)[0][:,1]
        for i,((cy,cx),metrics,gap) in enumerate(zip(stars,params,gaps)):
            if i%32==0:
                check()
            if occupied[cy,cx]:
                continue
            radius = min(25,int(10.+np.sqrt(metrics[2]*.085)),bounds[cy,cx])
            r = min(radius,max(8,round(.56*min(gap,52))))
            if gap < 10. or (metrics[-2] and r < 9):
                continue
            sl = np.s_[cy-r:cy+r+1,cx-r:cx+r+1]
            diff = _transfer(a,soft,cy,cx,metrics,r,noise)
            if diff is None:
                continue
            tile = out[sl]
            delta = diff.reshape((*tile.shape[:2],-1)).astype('f')
            delta = delta[...,0] if a.ndim==2 else delta
            ok = np.abs(delta).max(2)>0 if a.ndim==3 else np.abs(delta)>0
            if np.any(occupied[sl][ok]):
                continue
            amt = np.float32(strength)
            changed = tile + amt*delta
            light = _light(changed)
            if not np.isfinite(changed).all():
                continue
            iy,ix,x,y,outer = _grid(r)
            smooth = cv2.GaussianBlur(light,(7,7),.85).ravel()[None]
            residual = smooth-_plane(light.ravel()[None],x,y,outer)
            head = np.maximum(residual-.27*residual.max(),0.)
            head[:,x*x+y*y>5.6**2] = 0.
            u,v = _moments(head,x,y)[:2]
            error = _odd(residual,x-u,y-v,np.array([[noise]]),wide=metrics[-2])[0][0]
            if not np.isfinite(error) or error >= metrics[-1]:
                continue
            tile[:] = changed
            occupied[sl][np.hypot(x,y).reshape(ok.shape)<r*.65] = 1
            before.append(metrics[-1])
            after.append(error)
            rank = metrics[2]**.5*metrics[-1]
            if rank>best:
                best = rank
                info['example'] = [int(cx),int(cy)]
    check()
    if before:
        info.update(count=len(before),before=float(np.median(before)),after=float(np.median(after)))
    else:
        info['warning']='코마 꼬리가 뚜렷한 고립 별을 찾지 못해 코마 보정을 건너뛰었습니다.'
    return Result(out,info)
