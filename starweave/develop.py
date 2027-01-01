"""Non-destructive linear color correction and normalized histogram transforms."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any
import weakref
import cv2
import numpy as np
from . import stellar, restoration as rst, finishing as fin

from .display import downsample
from .background import (_ridge_at, _smoothstep, stretch, _horizon_view, _edge_rolloff,
                         _foreground_reference, foreground_at, foreground_alpha,
                         foreground_feather, foreground_gain, foreground_mix)

HIST_BINS = 1 << 16


@dataclass
class Document:
    image: np.ndarray
    meta: dict
    ridge: np.ndarray | None = None
    inverted: bool = False
    provenance: dict = field(default_factory=dict)
    foreground: np.ndarray | None = field(default=None, repr=False)


def identity_curves():
    return ((0., .5, 1.),)*4


@dataclass(frozen=True)
class Settings:
    neutral: bool = True
    auto_color: bool = True
    gains: tuple = (1., 1., 1.)
    protect: bool = True
    curves: tuple = field(default_factory=identity_curves)
    preserve: bool = False
    roi: tuple | None = None
    soft_shadows: bool = True
    use_spcc: bool = False
    spcc_profile: str = ''
    spcc_white: str = ''
    restoration: rst.Settings | None = None
    polish: fin.Settings | None = None


@dataclass
class Plan:
    estimate: Any
    info: dict
    sample: np.ndarray
    region: np.ndarray
    shape: tuple
    ridge: np.ndarray | None
    inverted: bool
    bounds: tuple
    ground: tuple
    stats: np.ndarray
    neutral_target: float
    cache: dict = field(default_factory=dict, repr=False)
    solution: Any = None
    spcc: Any = None
    source: Any = field(default=None, repr=False)
    restore: dict = field(default_factory=dict, repr=False)
    polish: dict = field(default_factory=dict, repr=False)
    edge: np.ndarray | None = field(default=None, repr=False)
    foreground: np.ndarray | None = field(default=None, repr=False)
    crop_origin: tuple[int,int] | None = None


@dataclass
class Preview:
    before: np.ndarray
    after: np.ndarray
    hist_in: np.ndarray
    hist_out: np.ndarray
    clipped: tuple
    restoration_before: np.ndarray | None = None
    unfinished: np.ndarray | None = None
    starless: np.ndarray | None = None
    stars: np.ndarray | None = None
    polish_info: dict = field(default_factory=dict)


def settings_from_dict(data):
    """Load numeric parameters only. Never execute or open paths from a recipe."""
    try:
        if isinstance(data,dict):
            f = data.get('polish')
            data = dict(data,polish=fin.settings_from_dict(f) if f is not None else None)
            opt = data.get('restoration')
            data = dict(data,restoration=rst.settings_from_dict(opt) if opt is not None else None)
        if isinstance(data, dict) and 'soft_shadows' not in data:
            data = dict(data, soft_shadows=False)
        if isinstance(data,dict) and not {'use_spcc','spcc_profile','spcc_white'}.intersection(data):
            data = dict(data,use_spcc=False,spcc_profile='',spcc_white='')
        if not isinstance(data, dict) or set(data) != set(Settings.__dataclass_fields__):
            raise ValueError
        if any(not isinstance(data[key], bool) for key in ('neutral','auto_color','protect','preserve','soft_shadows','use_spcc')):
            raise ValueError
        for key in ('spcc_profile','spcc_white'):
            if not isinstance(data[key],str) or len(data[key])>180 or (data['use_spcc'] and not data[key]):
                raise ValueError
        def numbers(seq, n):
            if not isinstance(seq, (tuple, list)) or len(seq) != n:
                raise ValueError
            if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not np.isfinite(x) for x in seq):
                raise ValueError
            return tuple(map(float, seq))
        gains = numbers(data['gains'], 3)
        if min(gains) < .25 or max(gains) > 4:
            raise ValueError
        if len(data['curves']) != 4:
            raise ValueError
        curves = tuple(numbers(c, 3) for c in data['curves'])
        if any(not (0 <= l < h <= 1 and 0 < m < 1) for l, m, h in curves):
            raise ValueError
        roi = data['roi']
        if roi is not None:
            roi = numbers(roi, 4)
            if not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
                raise ValueError
        return Settings(**{**data, 'gains':gains, 'curves':curves, 'roi':roi})
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError('색 보정 및 히스토그램 설정 형식과 수치 범위를 확인하세요.') from exc


def _sky(doc, shape, margin, *, ridge_only=False):
    h, w = shape[:2]
    if doc.ridge is None:
        return None
    y = np.arange(h, dtype='f')[:, None]
    r = _ridge_at(doc.ridge, shape, doc.image.shape)
    sky = y > r+h*margin if doc.inverted else y < r-h*margin
    if doc.foreground is not None and not ridge_only:
        sky &= foreground_at(doc.foreground, shape) == 0
    return sky


def _range(doc, check):
    """Use one common scale, including finite negative FITS values."""
    low, high = np.inf, -np.inf
    for y in range(0, len(doc.image), 192):
        check()
        a = doc.image[y:y+192]
        if np.isinf(a).any():
            raise ValueError('무한대가 포함된 영상입니다. 선형 원본을 확인하세요.')
        if np.isfinite(a).any():
            low, high = min(low, float(np.nanmin(a))), max(high, float(np.nanmax(a)))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError('밝기 차이가 있는 유효한 사진을 선택하세요.')
    if doc.meta.get('dtype') == 'uint16' and 'fits_peer' not in doc.meta and not doc.provenance.get('restored_scale'):
        high = max(65535., high)
    return min(0., low), max(0., high)


def prepare(doc, roi=None, check=lambda: None, *, previous=None):
    """Analyze full-resolution stars once. Subsequent previews reuse this plan."""
    check()
    shape = doc.image.shape
    if doc.ridge is not None:
        if np.shape(doc.ridge) != (shape[1],) or not np.isfinite(doc.ridge).all():
            raise ValueError('사진과 능선 정보의 크기가 다릅니다.')
        if doc.foreground is not None and (
                doc.foreground.shape != shape[:2] or doc.foreground.dtype != bool):
            raise ValueError('전경 보호 마스크와 사진의 크기 또는 형식이 맞지 않습니다.')
    bounds = _range(doc, check)
    if doc.provenance.get('display_bounds'):
        bounds = tuple(doc.provenance['display_bounds'])
    sky = _sky(doc, shape, .012)
    estimate = stellar.analyze(doc.image, sky=sky, roi=roi, check=check)
    check()
    sample = downsample(doc.image, 1280)
    valid = np.isfinite(sample) if sample.ndim == 2 else np.isfinite(sample).all(axis=-1)
    nonzero = (sample != 0) if sample.ndim == 2 else (sample != 0).any(axis=2)
    if (valid & nonzero).sum() > 64:
        valid &= nonzero
    region = _sky(doc, sample.shape, .065)
    if region is None:
        region = valid
    else:
        region &= valid
    if region.sum() < 25:
        raise ValueError('밝기를 측정할 하늘이 부족합니다. 능선 위치와 무효 영역을 확인하세요.')
    # Estimate the stretch from original samples, not the lower-noise thumbnail.
    stride = max(1, int(np.sqrt(shape[0]*shape[1]/160000)))
    stats = doc.image[::stride,::stride]
    if sky is not None:
        stats = stats[sky[::stride,::stride]]
    stats = stats.reshape(-1, 1 if sample.ndim == 2 else 3)
    stats = stats[np.isfinite(stats).all(1) & (stats != 0).any(1)]
    if len(stats) < 16:
        stats = sample[region].reshape(-1, 1 if sample.ndim == 2 else 3)
    target = float(np.mean(estimate.background))
    ground = bounds
    if doc.ridge is not None:
        # Use the same land reference regardless of overhanging branches.
        land = sample[~_sky(doc, sample.shape, 0, ridge_only=True) & valid]
        if land.size:
            d, m = np.percentile(land, [1, 50])
            lo = min(0., float(d)*.85)
            high = max((bounds[1]-bounds[0])*1.e-6, float(m-lo)*13., (target-lo)*9.6)
            ground = (lo, lo+high)
        provided = doc.provenance.get('ground_levels')
        if isinstance(provided, (list,tuple)) and len(provided)==2 and np.isfinite(provided).all() and provided[0]<provided[1]:
            ground = tuple(map(float, provided))
    check()
    info = dict(bounds=list(bounds), ground_levels=list(ground), background=list(estimate.background),
                target=target, stellar_gains=list(estimate.gains), accepted_stars=len(estimate.stars),
                reliable=bool(estimate.reliable), diagnostic=estimate.reason, scatter=float(estimate.scatter),
                method='relative ensemble of locally background-subtracted stars; no catalog',
                operation='linear background neutralization and gains, individual channel MTF then RGB/K MTF',
                landscape=doc.ridge is not None, inverted=bool(doc.inverted), roi=roi)
    plan = Plan(estimate, info, sample, region, shape, doc.ridge, doc.inverted,
                bounds, ground, stats, target)
    plan.source = weakref.ref(doc.image)
    if doc.ridge is not None:
        plan.edge = _foreground_reference(doc.image,doc.ridge,doc.inverted)
        plan.foreground = doc.foreground
        if doc.foreground is not None:
            info['foreground_pixels'] = int(np.count_nonzero(doc.foreground))
            if 'foreground_gain' in doc.provenance:
                info['foreground_gain'] = doc.provenance['foreground_gain']
    if (previous is not None and previous.shape == shape and previous.ridge is doc.ridge
            and previous.foreground is plan.foreground
            and previous.source is not None and previous.source() is doc.image
            and previous.inverted == doc.inverted):
        plan.solution,plan.spcc = previous.solution,previous.spcc
        plan.restore = previous.restore.copy()
        plan.polish = previous.polish.copy()
        info.update({k:v for k,v in previous.info.items() if k.startswith(('spcc','wcs','solution'))})
    return plan


def spcc_compatible(plan,settings):
    return not settings.use_spcc or (
        plan is not None and plan.spcc is not None and plan.solution is not None
        and plan.info.get('spcc_profile') == settings.spcc_profile
        and plan.info.get('spcc_white') == settings.spcc_white)


def effective_gains(plan, settings):
    if not spcc_compatible(plan, settings):
        raise ValueError('이 사진에서 같은 센서 응답과 백색 기준으로 SPCC를 먼저 실행하세요.')
    if len(plan.shape) == 2:
        return (1.,)*3
    auto = plan.estimate.gains if settings.auto_color and plan.estimate.reliable else (1.,)*3
    if settings.use_spcc:
        auto = plan.spcc.gains
    return tuple(float(x*y) for x,y in zip(auto, settings.gains, strict=True))


def _coefficients(plan, settings):
    gains = np.asarray(effective_gains(plan, settings), dtype='f')
    bg = np.asarray(plan.estimate.background, dtype='f')
    # Gain around the original sky level, so star contrast is independent
    # of background bias. Neutralization is additive, never a black clip.
    base = np.float32(plan.neutral_target) if settings.neutral else bg
    return gains, base-bg*gains


def _distance(plan, shape, top, n):
    r = _ridge_at(plan.ridge, shape, plan.shape)
    return (r-np.arange(top,top+n,dtype='f')[:,None]) * (-1 if plan.inverted else 1)


def _foreground(plan, shape, top, n, *, display=False):
    """Native strips are views. Cache reduced coverage during slider edits."""
    mask = plan.foreground
    if mask is None:
        return None
    if plan.crop_origin is not None:
        x,y = plan.crop_origin
        return mask[top+y:top+y+n, x:x+shape[1]]
    if mask.shape != shape[:2]:
        reduced = plan.cache.get('foreground')
        if reduced is None or reduced[0].shape != shape[:2]:
            coverage = foreground_at(mask, shape)
            reduced = coverage, foreground_alpha(coverage, shape)
            plan.cache['foreground'] = reduced
        mask = reduced[1] if display else reduced[0]
    return mask[top:top+n]


def _tree_view(plan, shape, top, n):
    """Use the complete silhouette outside a 1:1 crop. Reuse just one strip."""
    if plan.foreground is None:
        return None, None
    key = shape[:2], top, n
    previous = plan.cache.get('tree_view')
    if previous is not None and previous[0] == key:
        return previous[1]
    x,y = plan.crop_origin or (0,0)
    # Reuse the same area-weighted coverage for all three display fields.
    mask = plan.foreground if plan.crop_origin is not None else _foreground(plan,shape,0,shape[0])
    feather = foreground_feather(mask,mask.shape,top+y,n,left=x,width=shape[1])
    gain = foreground_gain(plan.info,mask,mask.shape,top+y,n,left=x,width=shape[1])
    if feather.size <= 2_000_000:
        plan.cache['tree_view'] = key, (feather, gain)
    return feather, gain


def _tree_display(mask, feather, sky, base=None):
    # Keep the ground tone on branches and recover bright stars in sky gaps.
    light = sky.mean(axis=2) if sky.ndim == 3 else sky
    if base is None:
        return foreground_mix(mask, feather, light)
    return foreground_mix(mask, feather, light, base.mean(axis=2) if base.ndim == 3 else base)


def _keep_foreground(out, original, mask):
    if out.ndim == 3:
        mask = mask[..., None]
    if mask.dtype == bool:
        np.copyto(out, original, where=mask)
    else:
        out += mask*(original-out)
        np.copyto(out, original, where=mask>=1.)


def calibrate(image, plan, settings, check=lambda: None, *, top=0, shape=None):
    """Linear, signed calibrated samples. The foreground remains bit-identical."""
    check()
    whole = image.shape if shape is None else shape
    if image.ndim != len(plan.shape):
        raise ValueError('색 보정 설정과 채널 수가 일치하지 않습니다.')
    out = np.empty_like(image, dtype='f')
    gains, bias = _coefficients(plan, settings)
    if image.ndim == 2 or ((gains == 1.).all() and (bias == 0.).all()):
        np.copyto(out, image, casting='unsafe')
        return out
    for y in range(0,len(image),128):
        check()
        a = image[y:y+128]
        b = out[y:y+128]
        for c in range(3):
            np.multiply(a[...,c], gains[c], out=b[...,c])
            b[...,c] += bias[c]
        if settings.protect and plan.ridge is not None:
            d = _distance(plan, whole, top+y, len(a))
            width = max(1.,whole[0]*.009)
            transition = (d>0) & (d<width)
            if transition.any():
                alpha = _smoothstep(d[transition]/width)
                base = a[transition]
                b[transition] = base + alpha[:,None]*(b[transition]-base)
            if d.min() <= 0:
                np.copyto(b, a, where=(d<=0)[...,None])
            trees = _foreground(plan, whole, top+y, len(a))
            if trees is not None:
                _keep_foreground(b, a, trees)
        b[(a[...,0]==0) & (a[...,1]==0) & (a[...,2]==0)] = 0
    check()
    return out


def mtf(x, mid):
    """Fractional-linear midtones transfer: m maps to 0.5, endpoints fixed."""
    if not 0 < mid < 1:
        raise ValueError('중간톤은 0보다 크고 1보다 작아야 합니다.')
    x = np.asarray(x)
    if mid == .5:
        return x.copy()
    numerator = x*(1.-mid)
    return numerator / (numerator + (1.-x)*mid)


def automatic(plan, settings):
    """Compute linked STF settings from a median and robust absolute deviation."""
    pixels = plan.stats
    if pixels.shape[1] == 3:
        gain, offset = _coefficients(plan, settings)
        pixels = pixels*gain+offset
    lo, hi = plan.bounds
    lum = (pixels.mean(axis=-1).astype(float)-lo)/(hi-lo)
    center = float(np.median(lum))
    sigma = float(1.4826*np.median(abs(lum-center)))
    # Saturated and nearly constant frames should remain inspectable.
    if not 0. < center < 1.:
        return replace(settings, curves=identity_curves())
    black = max(0., center-max(2.8*sigma, .00001))
    target = .25
    u = (center-black)/(1.-black)
    mid = (1.-target)*u/(target+(1.-2.*target)*u)
    curve = (float(black), float(np.clip(mid, .00001, .99999)), 1.)
    return replace(settings, curves=(curve,)+identity_curves()[1:])


def _transform(x, curve, soft=False):
    low, mid, high = curve
    if not (0. <= low < high <= 1.):
        raise ValueError('흑점은 백점보다 낮아야 합니다.')
    t = (x-low)/(high-low)
    np.clip(t,0.,1.,out=t)
    y = mtf(t,mid)
    if soft and low>0. and mid<.5:
        # Keep a smooth, monotonic toe between sensor black and the lower
        # midtones. Match both the value and derivative at the join.
        value = .12
        z = value*mid / (1.-mid+(2.*mid-1.)*value)
        join = low+(high-low)*z
        inside = x<join
        if inside.any():
            slope = mid*(1.-mid)/((high-low)*(mid+(1.-2.*mid)*z)**2)
            u = np.maximum(x[inside],0.)/join
            floor = .04
            r = (join*slope-floor)/(value-floor)
            if r>1.:
                y[inside] = u*(floor+(value-floor)/(u+r*(1.-u)))
    return y


def _tones(x, settings, soft=False):
    """Apply individual channels before the composite curve, with one quantization."""
    curves = settings.curves
    if x.ndim == 2:
        return _transform(x, curves[0], soft)
    y = x.copy() if curves[1:] != identity_curves()[1:] else x
    for c, curve in enumerate(curves[1:]):
        if curve != (0., .5, 1.):
            y[...,c] = _transform(y[...,c], curve)
    if not settings.preserve:
        return _transform(y, curves[0], soft)
    # Apply the composite curve only to luminance. Reduce chroma at the
    # gamut boundary rather than clipping single channels and changing hue.
    black, _, _ = curves[0]
    lum = .2126*y[...,0]+.7152*y[...,1]+.0722*y[...,2]
    tone = _transform(lum, curves[0], soft)
    chroma = y-lum[...,None]
    gain = tone/np.maximum(lum-black,1.e-15)
    if soft and black>0.:
        gain = np.minimum(gain, tone/np.maximum(lum*.02,1.e-15))
    r, g, b = (chroma[...,i] for i in range(3))
    gain = np.minimum(gain, (1.-tone)/np.maximum(np.maximum(r, g),np.maximum(b, 1.e-15)))
    gain = np.minimum(gain, tone/np.maximum(np.maximum(-r,-g),np.maximum(-b, 1.e-15)))
    return np.clip(tone[...,None]+chroma*gain[...,None],0.,1.)


def _normalized(image, plan):
    low, high = plan.bounds
    return (image.astype('f', copy=False)-low)/(high-low)


def _sky_tone(image, plan, settings, top, shape, bits):
    """Soften very steep sky stretches near terrain without altering linear data."""
    x = _normalized(image, plan)
    if not settings.protect or plan.ridge is None:
        return _tones(x, settings)
    d = _distance(plan, shape, top,len(image))
    trees, gain = _tree_view(plan, shape, top, len(image))
    if d.min() >= .175*shape[0] and (trees is None or not trees.any()):
        return _tones(x, settings, settings.soft_shadows)
    low, mid, high = settings.curves[0]
    width = max(1.e-7,(high-low)*mid)
    pivot = low+(high-low)*mid/(3.-2.*mid)
    need = float(_smoothstep((pivot/width-1.5)/7.))
    if need > 0.:
        band = np.flatnonzero((d.min(axis=1)<.175*shape[0]) & (d.max(axis=1)>0))
        rows = slice(band[0],band[-1]+1) if band.size else slice(0,0)
        if band.size:
            x[rows] = _horizon_view(x[rows],d[rows],shape[0],pivot,width*3.,need)
    sky = _tones(x,settings,settings.soft_shadows)
    feather = max(.75,shape[0]*.0006)
    selected = d.min(axis=1)<max(1.15,shape[0]*.004)
    if trees is not None:
        selected |= trees.any(axis=1)
    band = np.flatnonzero(selected)
    if not band.size:
        return sky
    rows = slice(band[0],band[-1]+1)
    land = image[rows]
    if gain is not None:
        land = land * (gain[rows] if image.ndim == 2 else gain[rows,...,None])
    base = stretch(land,plan.ground,bits=bits).astype('f')/((1<<bits)-1)
    if image.ndim == 2:
        base = base[...,0]
    dist = d[rows]
    foreground = dist <= 0
    np.copyto(sky[rows],base,where=foreground if image.ndim==2 else foreground[...,None])
    transition = (dist>0) & (dist<feather)
    if transition.any():
        alpha = _smoothstep(dist[transition]/feather)
        if image.ndim == 3:
            alpha = alpha[:,None]
        src = base[transition]
        sky[rows][transition] = src+alpha*(sky[rows][transition]-src)
    if trees is not None and trees.any():
        mask = _foreground(plan, shape, top, len(image), display=True)
        _keep_foreground(sky[rows], base, _tree_display(mask[rows],trees[rows],sky[rows],base))
    sky[rows] = _edge_rolloff(sky[rows],dist,shape[0],plan.edge,plan.ground,
                              tree_feather=trees[rows] if trees is not None else None)
    return sky


def _encode(values, bits):
    if bits not in (8,16):
        raise ValueError('8비트 또는 16비트 출력을 선택하세요.')
    if not np.isfinite(values).all():
        values = np.nan_to_num(values, nan=0., posinf=1., neginf=0.)
    result = np.rint(np.clip(values,0.,1.)*((1<<bits)-1)).astype(np.uint16 if bits==16 else np.uint8)
    if values.ndim == 2:
        result = np.repeat(result[...,None],3,axis=2)
    return np.ascontiguousarray(result)


def finish(linear, plan, settings, *, top=0, shape=None, bits=16):
    """Final RGB pixels from already calibrated input. No display-only STF."""
    size = linear.shape if shape is None else shape
    return _encode(_sky_tone(linear, plan, settings, top, size, bits), bits)


def _hist(image, mask):
    def counts(a, c=0):
        return cv2.calcHist([a],[c],mask,[HIST_BINS],[0.,float(HIST_BINS)]).ravel().astype(np.int64)
    scaled = np.ascontiguousarray(np.rint(np.clip(image,0.,1.)*(HIST_BINS-1)), dtype='f')
    if scaled.ndim == 2:
        return np.repeat(counts(scaled)[None,:],4,axis=0)
    lum = (image[...,0]+image[...,1]+image[...,2])/3.
    return np.stack([counts(np.rint(np.clip(lum,0.,1.)*(HIST_BINS-1))), *(counts(scaled,c) for c in range(3))])


def restored(doc,plan,settings,check=lambda:None,progress=lambda s:None):
    """Cache one full native-scale edit. Never feed edited stars to SPCC or a new pass."""
    check()
    if settings.restoration is None:
        return doc.image
    if doc.meta.get('nonlinear_history'):
        raise ValueError('밝기 변환 이력이 있습니다. 선형 복원에는 변환 전의 원본이 필요합니다.')
    if plan.source is None or plan.source() is not doc.image:
        raise ValueError('다른 사진에서 계산한 복원 설정입니다. 다시 분석하세요.')
    key = (settings.restoration,settings.protect)
    if plan.restore.get('key') != key:
        sky = _sky(doc, doc.image.shape, 0.) if settings.protect else None
        result = rst.apply(doc.image,settings.restoration,sky=sky,check=check,progress=progress)
        check()
        sample = downsample(result.image,1280)
        check()
        plan.restore = dict(key=key,result=result,sample=sample)
    return plan.restore['result'].image


def _crop_plan(plan,left,size):
    # Keep the full height so absolute row coordinates and feather widths
    # are identical for 1:1 inspection and banded export.
    col = slice(left,left+size)
    h,w = plan.shape[:2]
    x,y = plan.crop_origin or (0,0)
    return replace(plan,shape=(h,min(size,w),*plan.shape[2:]),crop_origin=(x+left,y),cache={},
                   edge=plan.edge[col] if plan.edge is not None else None,
                   ridge=plan.ridge[col] if plan.ridge is not None else None)


def detail(doc,plan,settings,center=(.5,.5),size=512,screen=False,check=lambda:None):
    """Return native pre/post crops with the same gains, curves and absolute horizon."""
    applied = automatic(plan,settings) if screen else settings
    image = restored(doc,plan,settings,check)
    h,w = doc.image.shape[:2]
    left,top = (max(0,min(n-size,round(float(pos)*n-size/2))) for pos,n in zip(center,(w,h)))
    sl = np.s_[top:top+size,left:left+size]
    local = _crop_plan(plan,left,size)
    def render(a):
        check()
        b=calibrate(a[sl],local,applied,check,top=top,shape=local.shape)
        return finish(b,local,applied,top=top,shape=local.shape,bits=8)
    before=render(doc.image)
    return before, render(image) if image is not doc.image else before


def preview(doc, plan, settings, check=lambda:None, screen=False, progress=lambda s:None):
    """The screen transfer function never changes a persistent recipe."""
    check()
    applied = automatic(plan, settings) if screen else settings
    restored(doc,plan,settings,check,progress)
    a = plan.sample
    processed = a if settings.restoration is None else plan.restore['sample']
    # Only the last edit is retained. Key the input histogram by color
    # controls and the reference view by the stretch so either can be reused.
    cache = plan.cache
    ckey = (effective_gains(plan, applied),applied.neutral,applied.protect,applied.restoration)
    tkey = (applied.curves,applied.preserve,applied.soft_shadows,applied.protect)
    color = cache.get('color')
    if color is not None and color[0] == ckey:
        _,b,valid,hist_in = color
    else:
        b = calibrate(processed, plan, applied, check)
        valid = np.isfinite(b[...,0] if b.ndim==3 else b)
        if b.ndim == 3:
            valid &= np.isfinite(b[...,1]) & np.isfinite(b[...,2])
        if settings.protect and plan.ridge is not None:
            valid &= _distance(plan, a.shape, 0, len(a))>0
            if plan.foreground is not None:
                valid &= _foreground(plan, a.shape, 0, len(a)) == 0
        hist_in = _hist(_normalized(b,plan),valid.view(np.uint8))
        cache['color'] = ckey,b,valid,hist_in
    check()
    ref = cache.get('reference')
    if ref is not None and ref[0] == tkey:
        before = ref[1]
    else:
        before = finish(a, plan, applied,bits=8)
        cache['reference'] = tkey,before
    check()
    out = _sky_tone(b, plan, applied, 0, a.shape, 8)
    prior = base = stars = None
    info = {}
    if applied.polish is not None:
        prior = _encode(out,8)
        ctx = fin.prepare(doc,plan,applied,check,progress)
        info = ctx.info
        out,base = fin.render(b,ctx.sample,plan,applied,ctx,0,b.shape,8)
    else:
        plan.polish = {}
    after = _encode(out,8)
    if base is not None:
        base = _encode(base,8)
        stars = after-base
    check()
    mask = valid.view(np.uint8)
    hist_out = _hist(out,mask)
    channels = [out] if out.ndim == 2 else [out[...,i] for i in range(3)]
    count = max(1,np.count_nonzero(valid)*len(channels))
    clipped = tuple(100.*sum(np.count_nonzero(valid & op(c,bound)) for c in channels)/count
                    for op,bound in ((np.less_equal,0.),(np.greater_equal,1.)))
    check()
    comparison = None
    if settings.restoration is not None:
        comparison = finish(calibrate(a,plan,applied,check),plan,applied,bits=8)
    return Preview(before,after,hist_in,hist_out,clipped,comparison,prior,base,stars,info)
