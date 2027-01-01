"""Linear multiscale noise reduction and damped stellar PSF inversion.

Spatial operators never use display pixels. Signed linear samples, rejected
pixels and a user-defined horizon are preserved outside the active region.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np

from . import psf, spatial


@dataclass(frozen=True)
class Settings:
    luma: float = .55
    chroma: float = .70
    strength: float = .45
    iterations: int = 8
    fwhm: float = 0.
    spatial: bool = True
    roundness: float = 0.
    coma: float = 0.


@dataclass(frozen=True)
class Result:
    image: np.ndarray
    info: dict


def settings_from_dict(values):
    try:
        if not isinstance(values,dict):
            raise ValueError
        values = {'spatial':False, 'roundness':0., 'coma':0., **values}
        if set(values) != set(Settings.__dataclass_fields__) or type(values['spatial']) is not bool:
            raise ValueError
        if any(type(v) not in (int,float) or not math.isfinite(v) for k,v in values.items() if k!='spatial'):
            raise ValueError
        s = Settings(**values)
        if (any(not 0. <= a <= 1. for a in (s.luma,s.chroma,s.strength,s.roundness,s.coma))
                or not (s.fwhm == 0. or 1. <= s.fwhm <= 12.)
                or type(s.iterations) is not int or not 1 <= s.iterations <= 25):
            raise ValueError
        return s
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('복원 강도, 별 폭과 반복 횟수를 확인하세요.') from exc


def _ramp(x):
    y = np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def _b3(x, level):
    spacing = 1 << level
    k = np.zeros(4*spacing+1, 'f')
    k[::spacing] = [.0625,.25,.375,.25,.0625]
    return cv2.sepFilter2D(x,-1,k,k)


def _split(x):
    if x.ndim==2:
        return (x,)
    r,g,b = cv2.split(x)
    return (r*.25+g*.5+b*.25,r-g,b-g)


def _sigmas(image, active, check):
    """Measure actual band dispersion on unresampled patches (including correlated noise)."""
    h,w = active.shape
    side = min(80,h,w)
    scales = []
    for y in np.linspace(0,h-side,min(12, max(1,h//side)),dtype=int):
        check()
        for x in np.linspace(0,w-side,min(15,max(1,w//side)),dtype=int):
            sl = np.s_[y:y+side, x:x+side]
            mask = active[sl]
            if np.count_nonzero(mask) < side*side//2:
                continue
            valid = cv2.erode(mask.view('u1'),np.ones((9,9),'u1')).astype(bool)
            if valid.sum() < side*side//4:
                continue
            patch = image[sl].copy()
            patch[~mask] = np.median(patch[mask],axis=0)
            rows = []
            for a in _split(patch):
                band = []
                for level in range(3):
                    smooth = _b3(a,level)
                    detail = (a-smooth)[valid]
                    band.append(1.4826022*np.median(abs(detail-np.median(detail))))
                    a = smooth
                rows.append(band)
            scales.append(rows)
    if not scales:
        raise ValueError('노이즈를 측정할 연속적인 하늘이 부족합니다. 경계와 유효 영역을 확인하세요.')
    # Reject patches crowded by stellar cores without choosing only the darkest corners.
    return np.percentile(np.asarray(scales),40.,axis=0).astype('f')


def _shrink(x, bands, strength, protection):
    """Three undecimated B3 wavelet bands. Smooth, joint local energy protection."""
    if strength == 0:
        return x
    base = x
    delta = np.zeros_like(x)
    for level, weight in enumerate((1.,.76,.35)):
        noise = bands[level]
        smooth = _b3(base,level)
        if noise>0:
            detail = base-smooth
            power = cv2.blur(np.minimum(np.abs(detail)/noise,8.)**2,[(5,5),(7,7),(13,13)][level])
            evidence = np.maximum(0.,power-1.1)
            keep = 1./(1.+.70*evidence**2)
            # Also preserve isolated large coefficients, even in otherwise flat patches.
            keep *= 1.-_ramp((abs(detail)/noise-2.2)*.45)
            delta += (strength*weight)*keep*detail
        base = smooth
    return x-delta*(1.-protection)


def _convolver(model):
    kernel = model.kernel
    if model.info['method']=='Gaussian':
        k = kernel.sum(axis=0)
        k /= k.sum()
        return lambda x:cv2.sepFilter2D(x,-1,k,k)
    return lambda x:cv2.filter2D(x,-1,kernel)


def _rl(y, floor, sigma, model, settings, check, top=0):
    """Richardson-Lucy on a nonnegative signal layer, with a fixed noise pedestal.

    The residual is damped where it is consistent with measured noise. The
    baseline (which may be negative) is never divided or clipped. A varying
    blur has a distinct transpose even for individually symmetric kernels.
    """
    if isinstance(model,spatial.Field):
        op = spatial.Operator(model,top,len(y))
        blur = op.forward
        back = lambda x: op.adjoint(x)/op.sensitivity
    else:
        back = blur = _convolver(model)
    observed = np.maximum(y-floor,0.)
    estimate = observed.copy()
    pedestal = 2.5*sigma
    for _ in range(settings.iterations):
        check()
        projection = np.maximum(blur(estimate),0.)
        error = observed-projection
        taper = np.minimum(np.abs(error)/(2.*sigma),1.)
        update = error*taper/(projection+pedestal)
        correction = back(update)
        estimate *= 1.+np.clip(correction,-.85,1.25)
    # Blend only where a structure is independently supported, never lower
    # the sky to compensate for an excess at a star's peak.
    peak = cv2.dilate(observed,np.ones((5,5),'u1'))
    confidence = _ramp((peak/sigma-3.5)/6.)
    delta = np.clip(estimate-observed,-.72*observed,1.55*observed)
    strength = settings.strength
    if isinstance(model,spatial.Field):
        # Give a preferential correction to well-supported long axes, with
        # the same zero and full-scale endpoints as the global strength.
        strength = strength*(1.+.85*(1.-strength)*op.elongation)
    delta *= strength*confidence
    # Local flux budget: each negative pixel can contribute only the
    # mass needed by nearby positive corrections. With symmetric weights,
    # sum(P * blur(q)) = sum(q * blur(P)) away from the image boundary.
    positive = np.maximum(delta,0.)
    negative = np.maximum(-delta,0.)
    radius = min(15,max(3,round(1.85*model.fwhm)))
    k = cv2.getGaussianKernel(2*radius+1,.68*model.fwhm,cv2.CV_32F)
    def spread(z):
        return cv2.sepFilter2D(z,-1,k,k,borderType=cv2.BORDER_CONSTANT)
    demand = spread(positive)
    fraction = negative/np.maximum(demand+sigma*.005,negative)
    return positive, fraction, demand, spread


def _block(block, active, sigmas, sigma, model, settings, check, clipped=False, top=0):
    """Process one native-resolution, overlapping strip without resizing."""
    a = block
    if not active.all():
        a = block.copy()
        # Normalized local extension keeps bright foreground and NaN samples
        # out of the filters. The extended values are never written back.
        a[~active] = 0.
        weight = cv2.blur(active.astype('f'),(33,33))
        edge = (~active)&(weight>0.)
        smoothed = cv2.blur(a,(33,33))
        mass = weight[edge]
        a[edge] = smoothed[edge] / (mass if a.ndim==2 else mass[:,None])
        del smoothed,weight
    planes = _split(a)
    y = planes[0]
    filtered = _b3(y,0)
    compact = (filtered-_b3(_b3(filtered,1),2))/sigma
    protection = _ramp((abs(compact)-.85)/2.4)
    protection = cv2.GaussianBlur(cv2.dilate(protection,np.ones((3,3),'u1')),(5,5),.85)
    if clipped:
        # Smoothing a censored background moves its median. Leave both the
        # stellar aperture and its photometric annulus unchanged in such data.
        bright = cv2.dilate(compact,np.ones((33,33),'u1'))
        protection = np.maximum(protection,_ramp((bright-2.2)/1.5))
    base = _shrink(y,sigmas[0],settings.luma,protection)
    check()
    if model is not None:
        # Isolate stars and small-scale nebular features; broad sky gradients
        # and the signed pedestal stay in the original domain.
        width = float(np.clip(1.85*model.fwhm,3.,16.))
        background = cv2.GaussianBlur(base,(0,0),width)
        p,q,demand,spread = _rl(base,background,sigma,model,settings,check,top)
        correction = p*spread(q)-q*demand
    if a.ndim==2:
        out = base if model is None else base+correction
    else:
        u,v = (_shrink(planes[i],sigmas[i],settings.chroma,protection) for i in (1,2))
        check()
        if model is not None:
            # Use the local stellar excess for hue. Common luminosity correction
            # avoids three independent inversions and colored diffraction rings.
            norm = np.maximum(base-background,0.)+3.*sigma
            for c in (u,v):
                excess = c-cv2.GaussianBlur(c,(0,0),width)
                fraction = q*np.clip(excess/norm,-1.35,1.35)
                c += p*spread(fraction)-fraction*demand
            base = base+correction
        green = base-.25*(u+v)
        out = cv2.merge([green+u,green,green+v])
    if not active.all():
        # A smooth Euclidean transition avoids column-wise steps on ridges.
        guard = max(7.,model.fwhm*2.5 if model is not None else 7.)
        distance = cv2.distanceTransform(active.view('u1'),cv2.DIST_L2,5)
        alpha = _ramp((distance-guard)/max(8.,guard))
        if out.ndim==3:
            alpha = alpha[...,None]
        out = a+(out-a)*alpha
        np.copyto(out,block,where=alpha==0)
    if clipped:
        frozen = block==0.
        np.copyto(out,block,where=frozen)
    return out


def apply(image, settings=Settings(), sky=None, check=lambda:None, progress=lambda s:None, *, rows=None):
    """Produce a fresh float32 linear image, keeping the caller's data intact."""
    check()
    s = settings_from_dict(asdict(settings))
    a = np.asarray(image,dtype='f')
    if a.ndim not in (2,3) or (a.ndim==3 and a.shape[-1]!=3) or min(a.shape[:2])<24:
        raise ValueError('선형 복원에는 24픽셀 이상 흑백 또는 RGB 영상이 필요합니다.')
    h,w = a.shape[:2]
    active = np.isfinite(a if a.ndim==2 else a[...,0])
    if a.ndim==3:
        active &= np.isfinite(a[...,1]) & np.isfinite(a[...,2])
    if sky is not None:
        if sky.shape!=(h,w):
            raise ValueError('하늘 마스크와 사진 크기가 다릅니다.')
        active &= sky
    # For the standalone pass, let the shape detector distinguish a true
    # zero pedestal from a partial blank stacking border.
    shapes = s.roundness or s.coma
    if shapes and not (s.luma or (a.ndim==3 and s.chroma) or s.strength):
        if not active.any():
            raise ValueError('복원할 하늘 영역이 없습니다.')
        info = dict(noise=0.,bands=[],spatial=False,field=None,fwhm=None,stars=0,
                    psf=None,deconvolved=False,iterations=0,method='',warning='')
        return _round(a,active,s,info,check,progress)
    # Protect blank stacking borders. Isolated true zero samples remain usable.
    zero = a==0. if a.ndim==2 else (a[...,0]==0)&(a[...,1]==0)&(a[...,2]==0)
    filled = cv2.morphologyEx(zero.view('u1'),cv2.MORPH_OPEN,np.ones((3,3),'u1'))
    active &= filled==0
    if not active.any():
        raise ValueError('복원할 하늘 영역이 없습니다.')
    progress('하늘의 휘도와 색 노이즈를 측정하는 중…')
    sigmas = _sigmas(a, active, check)
    # Use one numerical noise floor across all overlapping strips.
    sample = a[::5,::5][active[::5,::5]]
    clipped = bool(sample.size and np.min(sample)>=0. and np.mean(sample==0.)>.02)
    sigma = max(float(sigmas[0,0]/.890796),float(sigmas[0,1])*.9,
                float(np.median(abs(sample)))*1.e-7 if sample.size else 0.,1.e-19)
    del sample
    check()
    model = None
    warning = ''
    if clipped:
        warning = '암부에 0으로 잘린 값이 많습니다. 디컨볼루션을 보류하고 밝은 별 주변을 보호합니다.'
        if not shapes and not s.luma and not (a.ndim==3 and s.chroma):
            raise ValueError(warning)
    elif s.strength:
        progress('고립된 별의 밝기 분포와 PSF를 분석하는 중…')
        if s.fwhm:
            model = psf.manual(s.fwhm)
        else:
            try:
                if s.spatial:
                    progress('중앙과 모서리의 별 폭과 방향을 교차 검증하는 중…')
                    try:
                        model = spatial.estimate(a,active,check)
                    except ValueError as reason:
                        warning = '단일 PSF 사용 · '+str(reason)
                if model is None:
                    model = psf.estimate(a,active,check)
            except ValueError as exc:
                if not shapes and not s.luma and not (a.ndim==3 and s.chroma):
                    raise
                warning = '디컨볼루션 보류 · '+str(exc)
    varying = isinstance(model,spatial.Field)
    info = dict(noise=float(sigmas[0,0]/.890796),bands=sigmas.tolist(),
                spatial=varying,field=model.data if varying else None,
                fwhm=model.fwhm if model else None, stars=len(model.stars) if model else 0,
                psf=model.info if model else None, deconvolved=model is not None,warning=warning,
                method='undecimated B3 spline shrinkage + damped luminance Richardson-Lucy',
                iterations=s.iterations if model else 0)
    if not s.luma and not (a.ndim==3 and s.chroma) and model is None:
        if not shapes:
            return Result(a.copy(),info)
        return _round(a,active,s,info,check,progress)
    check()
    output = np.empty_like(a,order='C')
    rows = int(rows or max(128,min(800,2150000//w)))
    if rows<1:
        raise ValueError('한 번에 처리할 행 수를 확인하세요.')
    pad = 40 if model is None else max(64,int(math.ceil(10*model.fwhm+30)))
    if varying:
        pad = max(pad,int(10*model.max_width+32))
    for top in range(0,h,rows):
        check()
        stop = min(top+rows,h)
        progress(f'선형 복원 중  ·  {top*100//h}%')
        start,end = max(0,top-pad), min(h,stop+pad)
        if not active[top:stop].any():
            output[top:stop] = a[top:stop]
            continue
        processed = _block(a[start:end],active[start:end],sigmas,sigma,model,s,check,clipped,start)
        out = output[top:stop]
        out[:] = processed[top-start:stop-start]
        del processed
        if not np.isfinite(out[active[top:stop]]).all():
            raise ValueError('복원값이 표현 범위를 벗어났습니다. 선형 원본의 값 범위를 확인하세요.')
    check()
    return _round(output,active,s,info,check,progress)


def _round(output,active,s,info,check,progress):
    if not (s.roundness or s.coma):
        return Result(output,info)
    # Measure residual distortion after regularized deconvolution so that
    # the original anisotropy is never applied twice.
    from . import rounding, coma
    for op,amount,key,method in (
            (rounding.restore,s.roundness,'rounding','stellar shape correction'),
            (coma.restore,s.coma,'coma','asymmetric PSF correction')):
        if not amount:
            continue
        check()
        result = op(output,sky=active,strength=amount,check=check,progress=progress)
        output = result.image
        if not info['method']:
            info['noise'] = result.info['noise']
        info[key] = result.info
        info['method'] = ' + '.join(filter(None,[info['method'],method]))
        info['warning'] = ' · '.join(filter(None,[info['warning'],result.info['warning']]))
    return Result(output,info)
