"""Native linear stellar layers with optional full-frame optical refinements.

This is a local sky estimate underneath detected peaks. It cannot distinguish
every compact nebular knot from a star or recover occulted detail. Keeping
the signed residual makes the original available by unit-weight addition.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Layers:
    starless: np.ndarray
    stars: np.ndarray
    info: dict
    compact: np.ndarray | None = None


def _light(a):
    if a.ndim == 2:
        return np.ascontiguousarray(a)
    return cv2.transform(a, np.array([[.25, .5, .25]], 'f'))


def _band(lum):
    core = cv2.GaussianBlur(lum, (5, 5), .8)
    return core, core - cv2.GaussianBlur(core, (13, 13), 2.1)


def _noise(a, active, check):
    """Robust dispersion measured *in the detection band* on native pixels."""
    height, width = active.shape
    size = min(96, height, width)
    scales, floor = [], 1.e-19
    for y in np.linspace(0, height-size, min(10, height//size), dtype=int):
        check()
        for x in np.linspace(0, width-size, min(12, width//size), dtype=int):
            box = np.s_[y:y+size, x:x+size]
            valid = active[box]
            if valid.mean() < .5:
                continue
            lum = _light(a[box])
            floor = max(floor, float(np.median(np.abs(lum[valid]))) * 2.e-6)
            _, band = _band(np.where(valid, lum, 0.))
            inside = cv2.erode(valid.view('u1'), np.ones((17, 17), 'u1'))
            data = band[inside != 0]
            if data.size:
                scales.append(float(np.median(abs(data - np.median(data)))) * 1.4826)
    return max(floor, float(np.median(scales)) if scales else 0.)


def _ring(a, y, x, r):
    angle = np.arange(16) * (np.pi/8.)
    j = np.clip(y[:, None] + np.rint(r*np.sin(angle)).astype('i'), 0, a.shape[0]-1)
    i = np.clip(x[:, None] + np.rint(r*np.cos(angle)).astype('i'), 0, a.shape[1]-1)
    return a[j, i]


def _halos(core, active, y, x, snr, width, noise):
    """Grow only on empirical evidence of extended, declining wings."""
    radius = 2. + .48*np.log2(snr) + 1.55*width + .14*np.sqrt(snr)
    bright = snr > 120.
    if not bright.any():
        return radius
    i, j = y[bright], x[bright]
    r = radius[bright]
    sigma = noise[bright]
    profiles = [_ring(core, i, j, rad) for rad in (8, 16, 28, 44, 68)]
    rings = [np.partition(v, 4, axis=1)[:, 4] for v in profiles]
    # A noiseless, isolated point can have huge numerical significance.
    # Without measured wings, limit the radius to its optical core.
    r = np.minimum(r, np.where(rings[0]-rings[1] < .45*sigma, 8.+3.*width[bright], 32.))
    good = np.all(_ring(active, i, j, 68), axis=1)
    # A star above a nebular gradient has a declining low percentile too.
    # Require the halo to be visible over most of the circumference.
    good &= np.sum(profiles[0] > profiles[2] + 6.*sigma[:, None], axis=1) >= 12
    good &= np.sum(profiles[1] > profiles[3] + 3.*sigma[:, None], axis=1) >= 11
    good &= (rings[0] > rings[1]) & (rings[1] > rings[2]) & (rings[2] > rings[3])
    r[good & (rings[2]-rings[4] > 3.*sigma)] = 46.
    r[good & (rings[3]-rings[4] > 2.*sigma)] = 66.
    radius[bright] = r
    return radius


def _apertures(lum, active, sigma, inner):
    """Select compact, locally significant maxima with a falling radial profile."""
    core, band = _band(lum)
    # Winsorize the scale estimate so a bright star cannot hide fainter ones.
    local = cv2.blur(np.minimum(abs(band), 2.5*sigma), (41, 41))
    local = np.maximum(.45*sigma, 1.25*local)
    # A crowded star field inflates the local noise estimate. Relax the
    # threshold only where many high-significance pixels corroborate it.
    density = cv2.blur((band > 8.*local).astype('f'), (51, 51))
    threshold = np.clip(4.25-83.*density, 2.65, 4.25)
    valid = cv2.erode(active.view('u1'), np.ones((17, 17), 'u1'))
    smooth = core-band
    broad = smooth >= cv2.dilate(smooth, None)
    flat = (core == cv2.erode(core, None)) & broad
    peaks = (core >= cv2.dilate(core, None)) & (valid != 0)
    peaks &= (band > threshold*local) | (flat & (band > .03*local))
    # A gradient reflected at the very edge looks like a compact maximum.
    peaks[0] = peaks[-1] = False
    peaks[:, 0] = peaks[:, -1] = False
    y, x = np.nonzero(peaks)
    if not y.size:
        return None, 0
    # Two rings distinguish point-like radial curvature from a filament,
    # an extended object, or a small ripple on a steep brightness gradient.
    # Permit four high sectors for asymmetric optics and neighboring stars.
    peak = core[y, x]
    height = band[y, x]
    near = peak[:, None] - _ring(core, y, x, 4)
    contrast = peak - np.median(_ring(core, y, x, 8), axis=1)
    accepted = ((np.sum(near > .27*height[:, None], axis=1) >= 12)
                & (contrast > .52*height) & (height > .205*contrast))
    # On a clipped core the narrow band flattens. Verify a centrally
    # concentrated plateau against a wider annulus, using its blurred peak.
    plateau = ~accepted & (contrast > 20.*local[y, x]) & broad[y, x]
    if plateau.any():
        i, j = y[plateau], x[plateau]
        center = peak[plateau]
        near2 = center - np.median(_ring(core, i, j, 2), axis=1)
        drop = center - np.median(_ring(core, i, j, 16), axis=1)
        accepted[plateau] = (near2 < .055*contrast[plateau]) & (contrast[plateau] > .45*drop)
    y, x = y[accepted], x[accepted]
    if not y.size:
        return None, 0
    snr = np.minimum(np.maximum(height[accepted], .18*contrast[accepted]) / local[y, x], 2.e4)
    width = np.clip(contrast[accepted] / height[accepted] - 1.35, 0., 2.5)
    radius = _halos(core, active, y, x, snr, width, local[y, x])
    radius = np.minimum(radius, min(lum.shape)//4)
    aperture = np.zeros(lum.shape, 'u1')
    # Build large round masks with a distance transform instead of per-star
    # Python loops or the quadratic cost of large morphology kernels.
    previous = 0
    for r in (3, 4, 5, 7, 10, 15, 22, 32, 46, 66):
        selected = (radius > previous+.5) & (radius <= r+.5)
        previous = r
        if not selected.any():
            continue
        seed = np.zeros_like(aperture)
        seed[y[selected], x[selected]] = 1
        if r <= 7:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
            aperture |= cv2.dilate(seed, kernel)
        else:
            aperture[cv2.distanceTransform(1-seed, cv2.DIST_L2, 5) <= r] = 1
    n = int(np.count_nonzero((y >= inner.start) & (y < inner.stop)))
    return aperture, n


def _smooth(a, w, k):
    return cv2.blur(cv2.blur(a, (w, w)), (k, k))


def _fill(plane, support, near, mid, far):
    """Predict broad sky first, then fill in progressively smaller detail.

    The local terms estimate residuals from the preceding level. This
    avoids rings around large cores as their near support goes to zero.
    """
    base = _smooth(np.where(support, plane, 0.), 165, 31)/far
    base += _smooth(np.where(support, plane-base, 0.), 43, 17)/mid
    base += _smooth(np.where(support, plane-base, 0.), 13, 9)/near
    return base


def _wide_peaks(image,active,check):
    """Look for a population of broadened PSFs in sparsely detected fields.

    Area integration suppresses high-frequency pattern noise. Require strong
    curvature on both sides, across many angles and on two different rings.
    A lone compact object is insufficient evidence for this second scale.
    """
    h,w=active.shape
    size=(round(w/4),round(h/4))
    lum=cv2.resize(np.where(active,_light(image),0.),size,interpolation=cv2.INTER_AREA)
    mask=cv2.resize(active.astype('f'),size,interpolation=cv2.INTER_AREA)>.999
    lum=np.where(mask,lum,0.)
    core,band=_band(lum)
    check()
    mask=cv2.erode(mask.view('u1'),np.ones((19,19),'u1'))!=0
    sample=band[mask]
    if sample.size<2000:
        return None
    sigma=max(1.e-19,1.4826*np.median(abs(sample-np.median(sample))))
    peaks=mask & (core>=cv2.dilate(core,np.ones((5,5),'u1'))) & (band>5.5*sigma)
    peaks[:9]=peaks[-9:]=False
    peaks[:,:9]=peaks[:,-9:]=False
    y,x=np.nonzero(peaks)
    if len(y)<8:
        return None
    height=band[y,x]
    center=core[y,x]
    near=center[:,None]-_ring(core,y,x,3)
    far=center[:,None]-_ring(core,y,x,8)
    contrast=np.median(far,axis=1)
    edge=_ring(core,y,x,16)
    outer=center-np.median(edge,axis=1)
    ok=((near>.30*height[:,None]).sum(1)>=12) & ((far>.55*height[:,None]).sum(1)>=13)
    ok &= (height>.245*contrast) & (height<1.18*contrast) & (contrast>8.*sigma)
    ok &= (contrast>.78*outer) & (outer>.7*contrast)
    # High plateaus underneath compact knots can belong to an emission core.
    # Demand a return to the surrounding sky in the adjacent annulus.
    annulus=_ring(core,y,x,6)
    ok &= (np.median(annulus,axis=1)-np.median(edge,axis=1) < np.maximum(.18*contrast,4.*sigma))
    y,x=y[ok],x[ok]
    if len(y)<8 or len(y)>mask.sum()*.006:
        return None
    width=contrast[ok]/height[ok]
    radius=np.clip(8.+4.*width+np.log2(height[ok]/sigma),12.,29.).astype('i')
    return (np.rint((y+.5)*h/size[1]-.5).astype('i'),
            np.rint((x+.5)*w/size[0]-.5).astype('i'),radius)


def _separate(a, active, sigma, inner, out, check, wide=None):
    lum = _light(a)
    if not active.all():
        lum = np.where(active, lum, 0.)
    aperture, count = _apertures(lum, active, sigma, inner)
    wide_only=None
    if wide is not None:
        if aperture is None:
            aperture=np.zeros(lum.shape,'u1')
        compact=aperture.copy()
        for y,x,r in zip(*wide):
            if 0<=y<len(a):
                if inner.start<=y<inner.stop and not aperture[y,x]:
                    count+=1
                cv2.circle(aperture,(int(x),int(y)),int(r),1,-1)
        # Do not carve the sensor noise out of the entire circular aperture.
        # Fade into the wings where the broad PSF is barely above the local sky.
        wide_only=(aperture!=0) & (compact==0)
        soft=cv2.GaussianBlur(lum,(0,0),1.7)
        significance=(soft-cv2.blur(soft,(49,49)))/(.7*sigma)
        weight=np.clip((significance-1.)/4.,0.,1.)
        weight=cv2.GaussianBlur(weight,(0,0),1.4)
    if aperture is None:
        return 0
    # PSF ringing and channel offsets can put individual RGB samples below
    # the surrounding sky. A signed residual is permitted locally, bounded
    # by the intensity of a nearby confirmed positive stellar core.
    high = lum - cv2.GaussianBlur(lum, (13, 13), 2.1)
    high[(aperture == 0) | (cv2.erode(active.view('u1'), np.ones((13, 13), 'u1')) == 0)] = 0.
    bound = np.maximum(0., cv2.dilate(high, np.ones((5, 5), 'u1')) - 8.*sigma)*.28
    del lum, high
    check()
    support = active & (aperture == 0)
    mask = support.astype('f')
    near = _smooth(mask, 13, 9) + .06
    mid = _smooth(mask, 43, 17) + .05
    far = _smooth(mask, 165, 31)
    alpha = cv2.GaussianBlur(aperture.astype('f'), (7, 7), 1.)
    alpha = np.clip((alpha-.04)/.87, 0., 1.)
    if wide_only is not None:
        expanded=cv2.dilate(wide_only.view('u1'),np.ones((7,7),'u1'))!=0
        np.multiply(alpha,weight,out=alpha,where=expanded & (compact==0))
    # Neither extrapolate from too few pixels nor bleed across terrain.
    alpha *= np.clip(far/.03, 0., 1.)
    alpha[~active] = 0.
    np.maximum(far, 1.e-6, out=far)
    for c in range(1 if a.ndim == 2 else 3):
        check()
        channel = a if a.ndim == 2 else a[..., c]
        target = out if out.ndim == 2 else out[..., c]
        base = _fill(channel, support, near, mid, far)
        if wide_only is not None:
            # Extract smooth broadband light, leaving pixel-scale texture in
            # the underlying sky even in very noisy undersampled exposures.
            signal = np.where(active,channel-base,0.)
            low = cv2.GaussianBlur(signal,(0,0),1.3)
            residual = np.where(expanded[inner] & (compact[inner]==0),low[inner],signal[inner])
        else:
            residual = np.where(active[inner], channel[inner] - base[inner], 0.)
        target[:] = np.maximum(residual, -bound[inner]) * alpha[inner]
    return count


def _active(a,sky):
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[2] != 3) or min(a.shape[:2]) < 24:
        raise ValueError('별 분리에는 24픽셀 이상 흑백 또는 RGB 영상이 필요합니다.')
    h, w = a.shape[:2]
    active = np.isfinite(a if a.ndim == 2 else a[..., 0])
    if a.ndim == 3:
        active &= np.isfinite(a[..., 1]) & np.isfinite(a[..., 2])
    if sky is not None:
        if np.shape(sky) != (h, w):
            raise ValueError('하늘 마스크와 사진 크기가 다릅니다.')
        active &= np.asarray(sky, dtype=bool)
    # Ignore blank registration borders when the sky has a real pedestal.
    # A zero-background synthetic or already dark-subtracted frame is valid.
    zero = a == 0. if a.ndim == 2 else (a[..., 0] == 0.) & (a[..., 1] == 0.) & (a[..., 2] == 0.)
    if zero.any() and np.count_nonzero(zero & active) < .5*np.count_nonzero(active):
        active &= cv2.morphologyEx(zero.view('u1'), cv2.MORPH_OPEN, np.ones((3, 3), 'u1')) == 0
    return active


def _strengths(halo,elongation):
    for strength in (halo,elongation):
        if (isinstance(strength,bool) or not isinstance(strength,(int,float,np.floating))
                or not 0.<=strength<=1.):
            raise ValueError('후광 및 늘어진 별 분리 강도는 0~100% 사이로 설정하세요.')


def refine(image,compact,info,sky=None,check=lambda:None,progress=lambda s:None,*,
           halo=1.,elongation=1.,_mask=None,_stars=None,retain_compact=True):
    """Always start from the unrefined sky, including when sliders are revisited."""
    check()
    _strengths(halo,elongation)
    a=np.asarray(image,dtype='f')
    active=_active(a,sky) if _mask is None else _mask
    if a.shape!=compact.shape:
        raise ValueError('별 분리 기준 영상의 크기를 확인하세요.')
    native=compact if retain_compact else None
    base=compact.copy() if retain_compact and (halo or elongation) else compact
    sigma=info['noise']
    diag={k:v for k,v in info.items() if k in ('stars','noise','broad_candidates','fraction')}
    diag['method']='compact radial peaks + multiscale masked interpolation'
    update=(a,base,active,sigma)
    if halo:
        from . import bright_cores
        diag['cores']=bright_cores.refine(*update,halo,check,progress)
    if elongation:
        from . import elongated
        diag['elongated']=elongated.refine(*update,elongation,check,progress)
    if halo:
        from . import halos
        diag['halos']=halos.refine(*update,halo,check,progress)
    if halo or elongation:
        from . import filaments
        diag['filaments']=filaments.refine(*update,max(halo,elongation),check,progress)
    diag.update(halo_strength=float(halo),elongation_strength=float(elongation))
    if halo or elongation:
        diag['method']='native compact stars with saturated core, morphology and radial profile refinement'
    stars=np.empty_like(base) if _stars is None else _stars
    changed=0
    for y in range(0,len(a),128):
        check()
        sl=slice(y,y+128)
        mask=active[sl]
        if not mask.all():
            if halo or elongation:
                base[sl][~mask]=a[sl][~mask]
            stars[sl].fill(0.)
            np.subtract(a[sl],base[sl],out=stars[sl],where=mask if a.ndim==2 else mask[...,None])
        else:
            np.subtract(a[sl],base[sl],out=stars[sl])
        if not np.isfinite(stars[sl]).all():
            raise ValueError('별 분리 수치 범위를 초과했습니다. 입력의 선형 범위를 확인하세요.')
        changed+=np.count_nonzero(stars[sl] if a.ndim==2 else np.any(stars[sl],axis=2))
    diag['fraction']=float(changed/max(1,np.count_nonzero(active)))
    check()
    return Layers(base,stars,diag,native)


def split(image, sky=None, check=lambda:None, progress=lambda s:None, *, rows=None,
          halo=1.,elongation=1.,retain_compact=False):
    """Return linear sky and a signed stellar residual, without a display stretch."""
    check()
    _strengths(halo,elongation)
    a=np.asarray(image,dtype='f')
    active=_active(a,sky)
    h,w=active.shape
    rows = int(rows if rows is not None else max(128, min(900, 3000000//w)))
    if rows < 1:
        raise ValueError('한 번에 처리할 행 수를 확인하세요.')
    progress('별 검출을 위한 하늘 노이즈 측정 중…')
    sigma = _noise(a, active, check)
    stars = np.zeros(a.shape, 'f')
    starless = np.empty(a.shape, 'f')
    count = changed = 0
    # Include the outer measured wing (70 px), largest aperture (66 px)
    # and all support levels of the residual interpolation (136 px).
    pad = 276
    wide=None
    for stage in range(2):
        if stage:
            if min(h,w)<384 or count>=60.*np.count_nonzero(active)/1.e6:
                break
            wide=_wide_peaks(a,active,check)
            if wide is None:
                break
            count=changed=0
        for top in range(0,h,rows):
            check()
            label='퍼진 별 추가 검사' if stage else '별과 배경 분리 중'
            progress(f'{label}  ·  {top*100//h}%')
            stop = min(h, top+rows)
            start, end = max(0, top-pad), min(h, stop+pad)
            block = slice(top, stop)
            out = stars[block]
            if active[block].any():
                local=None if wide is None else (wide[0]-start,wide[1],wide[2])
                count += _separate(a[start:end], active[start:end], sigma,
                                   slice(top-start, stop-start), out, check, local)
                changed += np.count_nonzero(out if a.ndim == 2 else np.any(out, axis=2))
            np.subtract(a[block], out, out=starless[block])
    check()
    info=dict(
        method='compact radial peaks + multiscale masked interpolation',
        broad_candidates=0 if wide is None else len(wide[0]),
        stars=int(count), fraction=float(changed/max(1, np.count_nonzero(active))),
        noise=float(sigma))
    if not halo and not elongation:
        return Layers(starless,stars,info,starless if retain_compact else None)
    return refine(a,starless,info,sky,check,progress,halo=halo,elongation=elongation,
                  _mask=active,_stars=stars,retain_compact=retain_compact)
