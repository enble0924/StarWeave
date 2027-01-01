"""Additive background extraction in scene-linear units.

The model lives on the image plane, never in per-column horizon coordinates.
Only the final selection depends on distance from the foreground.  The
nonlinear display mapping is kept separate from the linear result.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d

from .bg_mask import find_boundary
from .display import downsample


@dataclass(frozen=True)
class Settings:
    mode: str = 'auto'
    strength: float = 1.
    color: float = 1.
    include: tuple = ()
    exclude: tuple = ()
    ridge: tuple = ()
    diffuse: bool = False
    radial: bool = False
    low_glow: float = 1.
    # None runs automatic selection. A tuple freezes visible sample centers
    # for point edits, without boosting weights like hand-picked samples.
    auto_samples: tuple | None = None
    removed: tuple = ()


@dataclass
class Model:
    shape: tuple
    ridge: np.ndarray | None
    inverted: bool
    samples: np.ndarray
    surface: np.ndarray
    anchor: float
    info: dict
    dome: np.ndarray | None = None
    edge: np.ndarray | None = None
    foreground: np.ndarray | None = None


def _validate(s):
    if not (0 <= s.strength <= 1 and 0 <= s.color <= 1 and 0 <= s.low_glow <= 1):
        raise ValueError('보정 강도와 색 보정량은 0~100% 사이로 설정하세요.')
    for points in (s.include, s.exclude, s.ridge, s.removed, s.auto_samples):
        if points is None:
            continue
        a = np.asarray(points, dtype=float)
        if a.ndim == 0 or (len(a) and (a.ndim != 2 or a.shape[1] != 2 or not np.all((a >= 0) & (a <= 1)))):
            raise ValueError('사진 안에 샘플과 능선 위치를 지정하세요.')


def _ridge_at(ridge, shape, original):
    h, w = shape[:2]
    oh, ow = original[:2]
    x = (np.arange(w)+.5)*ow/w-.5
    return ((np.interp(x, np.arange(ow), ridge)+.5)*h/oh-.5).astype('f')


def _distance(ridge, inverted, shape, original):
    r = _ridge_at(ridge, shape, original)
    return (r[None, :] - np.arange(shape[0], dtype='f')[:, None]) * (-1 if inverted else 1)


def _smoothstep(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def foreground_at(foreground, shape, top=0, n=None):
    """Exact native mask or fractional coverage on the preview pixel grid."""
    if foreground is None:
        return None
    h, w = shape[:2]
    rows = slice(top, None if n is None else top+n)
    if foreground.shape == (h, w):
        return foreground[rows]
    # INTER_AREA matches downsample(). Keep the native temporary at one byte
    # per pixel and reserve eight bits of coverage for subpixel branches.
    small = cv2.resize(foreground.view(np.uint8)*255, (w, h), interpolation=cv2.INTER_AREA)
    return small[rows].astype('f') / 255.


def foreground_alpha(foreground, shape, top=0, n=None):
    """Blend mixed preview pixels toward the fixed foreground tone."""
    coverage = foreground_at(foreground, shape, top, n)
    if coverage is None or coverage.dtype == bool:
        return coverage
    # A sky stretch can drive a pixel with only a small dark twig to black.
    return _smoothstep(coverage/.20)


def foreground_mix(mask, feather, light, base_light=.24):
    """Keep faint stars in real sky openings without crushing mixed edges."""
    # Use a fixed fraction below the local ground tone. Varying the blend
    # there can make a slightly brighter patch look darker than its neighbor.
    bright = .15+.85*_smoothstep((light-base_light)/.21)
    return np.maximum(mask, feather*(1.-bright))


def foreground_feather(foreground, shape, top=0, n=None, *, left=0, width=None):
    """Display-only roll-off around branches. Never used on linear samples.

    A small sky gap can be dimmer than the black point of the sky stretch.
    Open up shadow latitude near the silhouette and taper toward open sky.
    The extra rows keep the distance transform independent of TIFF strips.
    """
    if foreground is None:
        return None
    h, w = shape[:2]
    stop = h if n is None else min(h, top+n)
    right = w if width is None else min(w, left+width)
    radius = max(2., .018*min(h, w))
    pad = int(np.ceil(radius))+2
    start, end = max(0, top-pad), min(h, stop+pad)
    x0, x1 = max(0, left-pad), min(w, right+pad)
    cover = foreground_at(foreground, shape, start, end-start)[:, x0:x1]
    if not cover.any():
        return np.zeros((stop-top, right-left), 'f')
    distance = cv2.distanceTransform((cover == 0).astype('uint8'), cv2.DIST_L2, 5)
    return _smoothstep(1.-distance[top-start:stop-start, left-x0:right-x0]/radius)


def foreground_gain(info, foreground, shape, top=0, n=None, *, left=0, width=None):
    """Map a raw silhouette to the adjacent sky pedestal, for display only.

    A fixed ground curve alone produces a visible step at dim, vignetted
    corners. Estimate one gain for all colors from the broad background fit.
    Mixed preview pixels already contain part of the corrected sky, so
    interpolate the *illumination* before dividing, not the gain.
    """
    if foreground is None or 'foreground_gain' not in info:
        return None
    cols = slice(left, None if width is None else left+width)
    cover = foreground_at(foreground, shape, top, n)[:, cols]
    if not cover.any():
        return None
    h, w = shape[:2]
    field = np.asarray(info['foreground_gain'], 'f')
    x = np.linspace(0., field.shape[1]-1, w, dtype='f')[cols]
    y = np.linspace(0., field.shape[0]-1, h, dtype='f')[top:top+len(cover)]
    xi, yi = x.astype(int), y.astype(int)
    xf, yf = x-xi.astype('f'), (y-yi.astype('f'))[:, None]
    tab = field[:, xi]*(1.-xf)+field[:, np.minimum(xi+1, field.shape[1]-1)]*xf
    gain = tab[yi]*(1.-yf)+tab[np.minimum(yi+1, field.shape[0]-1)]*yf
    return (1./(1.+(1./gain-1.)*cover)).astype('f')


def _point_key(point):
    # Tolerate JSON roundoff without treating nearby samples as one location.
    return tuple(round(float(t), 10) for t in point)


def freeze_samples(model, settings):
    """Snapshot normalized automatic centers for repeatable point edits.

    Use the settings that produced the model. Keep this tuple in auto_samples
    and edit removed/include to remove automatic points or add manual points.
    """
    if settings.auto_samples is not None:
        return tuple(tuple(p) for p in settings.auto_samples)
    manual = {_point_key(p) for p in settings.include}
    return tuple((float(x), float(y)) for x, y in model.samples
                 if not manual or _point_key((x, y)) not in manual)


def _filter_samples(grid, settings):
    """A point edit suppresses only its center. Regions remain a separate tool."""
    if settings.removed or settings.include:
        omit = {_point_key(p) for p in (*settings.removed, *settings.include)}
        grid = grid[np.fromiter((_point_key(p) not in omit for p in grid), bool, len(grid))]
    for p in settings.exclude:
        grid = grid[np.sum((grid-p)**2, axis=1) > .045**2]
    return grid


def _patches(a, valid, settings, check):
    """Sample robust local sky colors. Never select RGB minima independently."""
    h, w, c = a.shape
    step = max(4., max(w, h)/44)
    nx = max(6, min(w//3, round(w/step)))
    ny = max(6, min(h//3, round(h/step*1.24)))
    rx = max(1, min(15, round(.39*w/nx)))
    ry = max(1, min(15, round(.39*h/ny)))
    # Keep the same robust fitter (including its low-confidence supporting
    # patches) before and after an edit. Rebuilding from only the displayed
    # points can change the whole model on removal of a single dot.
    x, y = np.meshgrid((np.arange(nx)+.5)/nx, (np.arange(ny)+.5)/ny)
    grid = np.column_stack((x.ravel(), y.ravel()))
    grid = _filter_samples(grid, settings)
    auto = len(grid)
    if len(settings.include):
        grid = np.vstack((grid, settings.include))
    intensity = a.mean(axis=2)
    local = cv2.GaussianBlur(np.where(valid, intensity, 0.), (0, 0), 1.35)
    high = intensity-local
    patches = []
    for i, (u, v) in enumerate(grid):
        if i % 180 == 0:
            check()
        x, y = int(round(u*(w-1))), int(round(v*(h-1)))
        manual = i >= auto
        if not valid[y, x]:
            continue
        region = np.s_[max(0, y-ry):y+ry+1, max(0, x-rx):x+rx+1]
        mask = valid[region]
        if mask.mean() < (.5 if manual else .90):
            continue
        values = intensity[region][mask]
        med = np.median(values)
        mad = np.median(abs(values-med))
        highpass = high[region][mask]
        noise = np.median(abs(highpass-np.median(highpass)))
        stars = np.mean(highpass > 5*noise)
        # Clip stars by intensity, keeping all three colors from each pixel.
        keep = (values >= med-3.5*mad) & (values <= med+2.5*mad)
        if keep.sum() < 3:
            continue
        color = np.median(a[region][mask][keep], axis=0)
        patches.append((u, v, manual, noise, stars, mad, *color))
    if len(patches) < (12 if settings.auto_samples is None else 10):
        raise ValueError('하늘 배경을 측정할 수 있는 곳이 부족합니다. 능선과 제외 영역을 확인하세요.')
    rows = np.asarray(patches, dtype=float)
    locations, chosen = rows[:, :2], rows[:, 2] > 0
    # Stellar density and local scatter provide evidence for diffuse targets
    # even where the Galactic plane has the same color as a light dome.
    weight = np.ones(len(rows))
    for k, low, rate in ((3, 1.5, 1.1), (4, 1.6, 2.8), (5, 2., .7)):
        signal = rows[:, k]
        floor = .006 if k == 4 else 1.e-32
        scale = max(floor, np.median(signal), .2*np.percentile(signal, 80))
        excess = np.maximum(0, signal/scale-low)
        weight /= 1+rate*excess**2
    weight = np.maximum(.015, weight)
    weight[chosen] = 12.
    return locations, rows[:, 6:], weight, chosen


def _basis(x, n):
    knots = np.r_[np.zeros(3), np.linspace(0, 1, n-2), np.ones(3)]
    return BSpline(knots, np.eye(n), 3)(x)


def _surface(pos, colors, confidence, manual, land, check):
    """IRLS with a common rejection weight and a smooth tensor spline.

    Second differences evaluated at uniformly spaced positions allow an
    exact affine sky. Penalizing control points directly would bend the ends
    because cubic end knots are repeated. The mixed penalty limits extrapolation
    in large gaps (masked nebulae and mountain peaks).
    """
    nx, ny = (10, 11) if land else (8, 8)
    x, y = pos.T
    a = (_basis(x, nx)[:, None, :] * _basis(y, ny)[:, :, None]).reshape(len(x), -1)
    grid = np.linspace(0, 1, 18)
    bx, by = _basis(grid, nx), _basis(grid, ny)
    penalty = np.vstack([np.kron(by, np.diff(bx, n=2, axis=0)),
                         np.kron(np.diff(by, n=2, axis=0), bx),
                         np.kron(np.diff(by, axis=0), np.diff(bx, axis=0))])
    smoothing = (1.35 if land else 7.) * len(pos)/1000
    regularizer = smoothing * penalty.T @ penalty + np.eye(nx*ny)*1.e-9
    center = np.median(colors, axis=0)
    signal = colors-center
    floor = max(np.percentile(abs(signal), 80)*.006, np.max(abs(colors))*1.e-7, 1.e-32)
    weight = confidence.copy()
    for iteration in range(8):
        check()
        lhs = a.T*weight
        coefficients = solve(lhs@a+regularizer, lhs@signal, assume_a='pos')
        diff = signal-a@coefficients
        lum = diff.mean(axis=1)
        # Reject both bright, extended structures and dark dust. Strong color
        # outliers use the same rejection mask as luminance in all channels.
        sigma = np.maximum(1.4826*np.median(abs(diff-np.median(diff, axis=0)), axis=0), floor)
        z = np.sqrt(np.mean((diff/sigma)**2, axis=1))
        threshold = np.where(lum > 0, 2.3, 3.2)
        robust = 1/(1+(z/threshold)**4)
        weight = confidence*np.maximum(.002, robust)
        weight[manual] = confidence[manual]
    # Uniform sampling of the continuous function. Bilinear remapping at export
    # uses one global coordinate system so there is never a tile boundary.
    px, py = _basis(np.linspace(0, 1, 321), nx), _basis(np.linspace(0, 1, 321), ny)
    fitted = np.stack([py@v.reshape(ny, nx)@px.T for v in coefficients.T], axis=-1)+center
    return fitted.astype('f'), weight


def _plane(pos, colors, confidence, manual, check):
    """Conservative option for fields filled with extended emission.

    Restrict the background to a tilted plane. A plane can still remove
    astronomical signal if it dominates the whole frame, so exclusions and
    hand selected sky points still participate in this fit.
    """
    a = np.column_stack((np.ones(len(pos)), pos-.5))
    weight = confidence.copy()
    for _ in range(8):
        check()
        sw = np.sqrt(weight[:, None])
        coeff, _, rank, _ = np.linalg.lstsq(a*sw, colors*sw, rcond=1.e-8)
        if rank < 3:
            raise ValueError('배경 샘플을 하늘 전체에 고르게 지정해 주세요.')
        residual = colors-a@coeff
        sigma = np.maximum(np.median(abs(residual), axis=0)*1.4826, max(1.e-25, np.max(abs(colors))*1.e-7))
        weight = confidence/(1+(np.mean((residual/sigma)**2, axis=1)/6.25)**2)
        weight[manual] = confidence[manual]
    y, x = np.ogrid[-.5:.5:321j, -.5:.5:321j]
    return (coeff[0]+x[..., None]*coeff[1]+y[..., None]*coeff[2]).astype('f'), weight


def _blur_weighted(values, weight, sx, sy):
    """Smooth with no zero or terrain contribution at the support boundary."""
    def blur(a):
        return cv2.GaussianBlur(a, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REPLICATE)
    z = blur(weight)
    field = blur(np.nan_to_num(values)*weight[..., None])
    return field.reshape(values.shape)/np.maximum(z[..., None], .01), z


def _bright_mask(a, valid):
    """Reject bright point cores *and* their wings only for sky estimation."""
    lum = a.mean(-1)
    med = float(np.median(lum[valid]))
    proxy = np.where(valid, lum, med).astype('f')
    hp = proxy-cv2.medianBlur(proxy,5)
    scale = np.median(abs(hp[valid]))
    smooth = cv2.GaussianBlur(proxy,(0,0),6.)
    core = (hp>max(12*scale,abs(med)*.05)) & (proxy>2.6*np.maximum(smooth,med))
    radius = max(3,round(.009*max(a.shape[:2])))
    # Dense star fields and noisy exposures can otherwise punch holes
    # across a large fraction of the surface. Retain broad wings on the
    # brightest stars and use tighter masks on the smaller ones.
    def mask(centers, size):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*size+1,)*2)
        return cv2.dilate(centers.astype('uint8'),kernel).astype(bool)
    covered = mask(core,radius)
    if (covered & valid).sum()>.19*valid.sum():
        giants = core & (proxy>np.maximum(10.*med,8.*smooth))
        covered = mask(giants,radius) | mask(core,max(2,radius//3))
    return valid & ~covered


def _refine(a, valid, ridge, inverted, shape, surface, settings, check):
    """Recover coherent, steep light domes and optical falloff missed by IRLS.

    Only very broad residuals or anomalies strong relative to the typical
    sky qualify. No point-source detection result is written into the image.
    """
    h, w, channels = a.shape
    rows, cols = surface.shape[:2]
    v = cv2.resize(valid.astype('f'), (cols, rows), interpolation=cv2.INTER_AREA)
    field = cv2.resize(np.where(valid[..., None], a, 0), (cols, rows),
                       interpolation=cv2.INTER_AREA).reshape(surface.shape)
    field /= np.maximum(v[..., None], .001)
    for ch in range(channels):
        # Fill missing cells with the first-pass fit for the median only.
        # A rejected bright star must not turn into a dark pit in the fit.
        if ridge is not None:
            field[...,ch] = np.where(v>.5,field[...,ch],surface[...,ch])
        field[..., ch] = cv2.medianBlur(field[..., ch], 5)
    ignore = np.zeros_like(v, bool)
    yy, xx = np.ogrid[0:1:rows*1j, 0:1:cols*1j]
    for x, y in settings.exclude:
        ignore |= (xx-x)**2+(yy-y)**2 < .045**2
    valid_sky = (v > .85) & ~ignore
    if valid_sky.sum() < 100:
        return surface
    scale = abs(float(np.median(field[valid_sky])))
    signal = field-surface
    center = np.median(signal[valid_sky], axis=0)
    deviation = float(np.median(abs(signal[valid_sky]-center)))
    threshold = max(scale*.012, deviation*5., 1.e-25)
    edge = np.minimum(np.minimum(xx, 1-xx), np.minimum(yy, 1-yy))
    perimeter = _smoothstep(1.-edge/.18)
    if ridge is None:
        near = np.zeros_like(v)
    else:
        d = _distance(ridge, inverted, v.shape, shape)/rows
        # A soft low-frequency envelope cannot imprint individual trees or
        # fluctuations of the traced skyline into the light pollution field.
        near = cv2.GaussianBlur(_smoothstep((.24-d)/.18), (0, 0), 8., sigmaY=5.)
    reach = np.maximum(near, perimeter)
    if np.max(reach[valid_sky]) == 0:
        return surface
    # Ignore very dark branches and clipped foreground light sources. Color
    # is always fit jointly. Clipping happens only in the estimator.
    ref = np.maximum(abs(surface.mean(axis=2)), max(scale*.4, threshold))
    lum = signal.mean(axis=2)
    weight = valid_sky.astype('f')
    if ridge is not None:
        weight *= _smoothstep(2.3 + lum/ref*4.)
    # Continuous horizon glare can be several times brighter than the
    # extrapolated dome. A small median neighborhood has removed individual
    # stellar peaks. A weak rather than zero weight leaves no hole at a lamp.
    weight *= .15 + .85*_smoothstep(3.2 - lum/ref*2.5)
    smooth, support = _blur_weighted(signal, weight, 8., 5.)
    evidence = np.maximum(abs(smooth.mean(axis=2)), np.max(abs(smooth), axis=2)*.7)
    gate = _smoothstep((evidence/threshold-.35)/1.35).astype('f')*reach
    # Falloff at the field edge can be substantially steeper than the
    # interior fit. Give sustained negative outskirts more leverage.
    vignette = _smoothstep((-smooth.mean(axis=-1)/threshold-.25)/1.3)
    gate = np.maximum(gate, vignette*_smoothstep(1.-edge/.20))
    gate *= _smoothstep(support*4.)
    gate = cv2.GaussianBlur(gate, (0, 0), 5., sigmaY=4.)
    update = np.zeros_like(signal)
    for sx, sy in ((6., 3.2), (4., 1.95), (3.7, 1.45)):
        check()
        residual = signal-update
        delta, support = _blur_weighted(residual, weight, sx, sy)
        update += delta*_smoothstep(support*3.)[..., None]
    if ridge is not None:
        # The last few percent of sky can contain a steep, broad glow above
        # cloud banks. Suppress only large coherent excess, never a star.
        delta, weight2 = _blur_weighted(signal-update, weight, 2.8, .94)
        glow = _smoothstep((delta.mean(axis=2)/threshold-1.)/4.)
        taper = cv2.GaussianBlur(glow*_smoothstep(weight2*2.5), (0, 0), 3., sigmaY=1.5)
        update += delta*(near*taper)[..., None]
    return surface+(update*gate[..., None]).astype('f')


def _low_altitude(a, valid, ridge, inverted, shape, coarse, surface, settings, check):
    """Estimate residual domes where the gradient continues down into the horizon.

    A strong residual alone is not evidence of ground light. Use a broad
    low-altitude excess relative to the initial spline, continuity towards
    lower altitudes, and stellar crowding. Work in Cartesian image space;
    distance to the ridge controls confidence, never the position of a sample.
    """
    h, w, c = a.shape
    if min(h, w) < 64:
        return surface, None
    n = 2*surface.shape[0]-1
    d = _distance(ridge, inverted, a.shape, shape) / h
    usable = valid.copy()
    if settings.exclude:
        y, x = np.ogrid[0:1:h*1j, 0:1:w*1j]
        for u, v in settings.exclude:
            usable &= (x-u)**2+(y-v)**2 >= .045**2
    if usable.sum() < 160:
        return surface, None
    check()
    # Estimate a stellar occupancy from positive high-pass outliers. Use the
    # same source pixels in all color planes. Keep the original data intact.
    data = np.where(usable[..., None], a, 0.).astype('f')
    lum = data.mean(axis=2)
    hp = lum-cv2.medianBlur(lum, 5)
    quiet = usable & (d > .09)
    if quiet.sum()<128:
        quiet = usable
    level = max(abs(float(np.median(lum[quiet]))), float(np.median(abs(lum[quiet]))), 1e-24)
    noise = max(float(np.median(abs(hp[quiet])))*1.4826, level*.0002)
    freq = np.maximum(5*noise, 5*noise*np.sqrt(np.maximum(lum/level, .2)))
    stars = (hp > freq) & usable
    occupancy = cv2.GaussianBlur(stars.astype('f'),(0,0),max(2.,.017*w),sigmaY=max(2.,.022*h))
    typical = max(float(np.median(occupancy[quiet])), .003)
    crowded = _smoothstep((occupancy/typical-1.25)/1.35)
    # A cell containing a point source contributes a robust local sky level.
    # Using the same validity mask for numerator and denominator avoids dark
    # padding along rotated borders and leaking foreground into the dome.
    for ch in range(c):
        data[...,ch] = cv2.medianBlur(np.where(usable,data[...,ch],level).astype('f'), 5)
    def reduce(v):
        return cv2.resize(v, (n,n), interpolation=cv2.INTER_AREA)
    def grid(v):
        return cv2.resize(v,(n,n),interpolation=cv2.INTER_LINEAR)
    # Subtract the model on the input grid *before* reducing. For a steep
    # linear gradient, resizing a field as if it were point samples adds bias.
    def sample(v):
        xy = np.linspace(0., 1., w, dtype='f')*(v.shape[1]-1)
        yy = np.linspace(0., 1., h, dtype='f')*(v.shape[0]-1)
        xi = np.minimum(xy.astype(int),v.shape[1]-2)
        yi = np.minimum(yy.astype(int),v.shape[0]-2)
        xf = (xy-xi).astype('f')[None,:,None]
        yf = (yy-yi).astype('f')[:,None,None]
        tab = v[:,xi]*(1.-xf)+v[:,xi+1]*xf
        return tab[yi]*(1.-yf)+tab[yi+1]*yf
    validf = usable.astype('f')
    area = reduce(validf)
    def residual(v):
        field = reduce((data-sample(v))*validf[...,None]).reshape(n,n,c)
        return field/np.maximum(area[...,None], .001)
    diff = residual(surface)
    initial = residual(coarse).mean(axis=2)
    support = (area>.65).astype('f')
    elevation = grid(d)
    active = (support>0)&(elevation>.12)
    if active.sum()<80:
        return surface, None
    base = np.median(diff[active],axis=0)
    scatter = float(np.median(abs(diff[active]-base)))
    floor = max(1e-25, .004*level, scatter*1.6, .65*noise)
    # A dome remains present below the candidate. Use a broad, directionally
    # displaced window, falling back to local samples close to the silhouette.
    trend, mass = _blur_weighted(initial[...,None],support,15.,12.)
    trend = trend[...,0]
    lower = np.clip(np.arange(n)+(-1 if inverted else 1)*int(n*.074),0,n-1)
    next_level = np.where(mass[lower]>.30,trend[lower],trend)
    sustained = _smoothstep((next_level/floor-1.1)/5.)
    rise = _smoothstep((next_level-.7*trend+floor)/(4*floor))
    footprint = cv2.GaussianBlur(_smoothstep((.365-elevation)/.16),(0,0),17.,sigmaY=10.)
    near = cv2.GaussianBlur(_smoothstep((.14-elevation)/.11),(0,0),12.,sigmaY=9.)
    evidence = sustained*rise
    protected = grid(crowded)
    # On noisy, weakly structured single exposures, avoid fitting random
    # brightness variation under a canopy as if it were a light dome.
    reliability = _smoothstep((.135-noise/level)/.08)
    gate = footprint*np.maximum(near, evidence*(1.-protected))*reliability
    gate = cv2.GaussianBlur(gate,(0,0),9.,sigmaY=7.)
    # Multiple scales fit the smooth residue first. Narrow structures only
    # participate close to bright sources at the bottom of a light dome.
    weight = support*(1.-.92*protected*(1.-near))
    # A saturated star can cover many estimator cells. Mask its halo too,
    # by measuring excess above a broader reference in both directions.
    proxy = diff.mean(axis=-1)
    floorfield = cv2.medianBlur(proxy.astype('f'),5)
    hot = (proxy-floorfield > 4*floor) & (proxy > np.maximum(6*floor,.026*level))
    radius = cv2.dilate(hot.astype('f'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(17,17)))
    halo = cv2.GaussianBlur(radius,(0,0),3.)
    weight *= 1.-halo*_smoothstep((elevation-.012)/.028)
    # Reject the broad pedestal of luminous stars left after peak masking.
    reference,_ = _blur_weighted(diff, weight, 15.,11.)
    err = (diff-reference).mean(axis=-1)
    weight *= 1.-(1.-near)*_smoothstep((err/floor-1.)/1.8)
    update = np.zeros_like(diff)
    for sx,sy in ((15.,10.),(10.,6.),(8.,3.5)):
        check()
        part,mass = _blur_weighted(diff-update,weight,sx,sy)
        update += part*_smoothstep(mass*3.)[...,None]
    # Fit only high-amplitude foreground glow with the shortest kernel.
    strong = _smoothstep((abs(update.mean(axis=-1))/floor-3.)/9.)
    strong = cv2.GaussianBlur(strong,(0,0),5.,sigmaY=4.)
    for sx,sy in ((5.,2.),(3.6,1.15)):
        check()
        part,mass = _blur_weighted(diff-update,weight,sx,sy)
        update += part*(strong*near*_smoothstep(mass*3.))[...,None]
    if settings.exclude:
        reject = cv2.GaussianBlur(grid((valid&~usable).astype('f')),(0,0),5.)
        gate *= _smoothstep(1.-reject)
    # Surface is on the 321x321 endpoint grid. Its bilinear 2x subdivision
    # reproduces the old model even when residual strength is zero.
    up = np.empty((n,n,c),'f')
    up[::2,::2] = surface
    up[::2,1::2] = (surface[:,:-1]+surface[:,1:])*.5
    up[1::2] = (up[:-1:2]+up[2::2])*.5
    return up, (update*gate[...,None]).astype('f')


def _radial(a, valid, surface, settings, check):
    """Optional optical-axis residual from medians of angular sectors.

    Do not compensate a ring seen on just one side of the frame. Extended
    objects centered on the lens axis can still be degenerate with this
    model, hence explicit opt-in. This is not a substitute for proper flats.
    """
    h, w, c = a.shape
    ny, nx = surface.shape[:2]
    rows, cols = np.mgrid[0:ny, 0:nx]
    x = (cols/(nx-1)-.5)*w
    y = (rows/(ny-1)-.5)*h
    r = np.hypot(x,y)*(92./np.hypot(w,h))
    rings = np.minimum(45, r.astype(int))
    sectors = (np.arctan2(y,x)*(6/np.pi)).astype(float)
    sectors = (np.floor(sectors).astype(int)+6)%12
    v = cv2.resize(valid.astype('f'), (nx, ny), interpolation=cv2.INTER_AREA)
    data = cv2.resize(np.where(valid[..., None], a, 0), (nx, ny),
                      interpolation=cv2.INTER_AREA).reshape(surface.shape)
    data /= np.maximum(v[...,None], .001)
    for u, t in settings.exclude:
        v[(cols/(nx-1)-u)**2+(rows/(ny-1)-t)**2 < .045**2] = 0
    data -= surface
    ids = (rings*12+sectors)[v>.95]
    if ids.size < 100:
        return surface
    order = np.argsort(ids)
    groups = np.split(data[v>.95][order], np.cumsum(np.bincount(ids, minlength=46*12))[:-1])
    profile = np.zeros((46,c), dtype='f')
    for i in range(46):
        if i%10 == 0:
            check()
        values = [np.median(g, axis=0) for g in groups[12*i:12*i+12] if len(g)>=4]
        if len(values) < 4:
            continue
        med = np.median(values,axis=0)
        amp = np.linalg.norm(med)
        scatter = np.median(np.linalg.norm(values-med,axis=1))
        confidence = amp/max(amp+.38*scatter, 1.e-35)
        profile[i] = med*confidence
    profile = gaussian_filter1d(profile, .9, axis=0, mode='nearest')
    return surface+np.stack([np.interp(r, np.arange(46)+.5, line)
                             for line in profile.T],axis=2).astype('f')


def fit(image, settings=Settings(), check=lambda: None, *, foreground=None):
    """Fit once, then reuse the model for previews or full-size output."""
    check()
    _validate(settings)
    if (image.ndim not in (2, 3) or min(image.shape[:2]) < 24
            or (image.ndim == 3 and image.shape[2] != 3)):
        raise ValueError('24픽셀 이상의 흑백 또는 RGB 사진을 선택하세요.')
    ridge, inverted = find_boundary(image, settings.mode, settings.ridge)
    if settings.mode == 'sky':
        foreground = None
    if foreground is not None and (foreground.shape != image.shape[:2] or foreground.dtype != bool):
        raise ValueError('전경 보호 마스크와 사진의 크기 또는 형식이 맞지 않습니다.')
    check()
    a = downsample(image, 1440)
    if a.ndim == 2:
        a = a[..., None]
    h, w = a.shape[:2]
    valid = np.isfinite(a).all(axis=2)
    # Stacking often pads empty, rotated borders with exact zeros.
    live = (a != 0).any(axis=2)
    if (valid & live).sum() > valid.sum()*.4:
        valid &= live
    if ridge is not None:
        valid &= _distance(ridge, inverted, a.shape, image.shape) > max(1, h*.002)
    if foreground is not None:
        # Even partial occupancy biases sample colors and sky gradients.
        valid &= foreground_at(foreground, a.shape) == 0
    pos, colors, confidence, manual = _patches(a, valid, settings, check)
    if np.min(np.ptp(pos, axis=0)) < .08:
        raise ValueError('하늘의 넓은 영역에 배경 샘플이 필요합니다.')
    dome = None
    if settings.diffuse:
        surface, weights = _plane(pos, colors, confidence, manual, check)
    else:
        surface, weights = _surface(pos, colors, confidence, manual, ridge is not None, check)
        coarse = surface
        clean = valid if ridge is None else _bright_mask(a,valid)
        surface = _refine(a, clean, ridge, inverted, image.shape, surface, settings, check)
        if settings.radial:
            surface = _radial(a, valid, surface, settings, check)
        if ridge is not None:
            surface, dome = _low_altitude(a, clean, ridge, inverted, image.shape,
                                          coarse, surface, settings, check)
    selected = weights > .15
    if settings.auto_samples is not None:
        # Freeze the anchors in the same locations chosen in the first fit.
        # Never silently swap them for other grid locations after an edit.
        automatic = {_point_key(p) for p in settings.auto_samples}
        selected = manual | np.fromiter((_point_key(p) in automatic for p in pos), bool, len(pos))
    if selected.sum() < 10:
        raise ValueError('배경을 안정적으로 구할 수 없습니다. 하늘 영역과 샘플을 확인하세요.')
    if settings.auto_samples is not None and np.min(np.ptp(pos[selected], axis=0)) < .08:
        raise ValueError('하늘의 넓은 영역에 배경 샘플이 필요합니다.')
    light = colors[selected].mean(axis=1)
    anchor = float(np.percentile(light, 43))
    info = dict(algorithm=('robust plane' if settings.diffuse else 'robust cubic tensor spline + smooth edge field'),
                anchor=anchor,
                landscape=ridge is not None, inverted=bool(inverted),
                radial=bool(settings.radial and not settings.diffuse),
                manual_ridge=bool(len(settings.ridge)), candidates=len(pos),
                samples=int(selected.sum()), user_samples=int(manual.sum()),
                rejection='joint intensity, color, star density and local scatter')
    if settings.auto_samples is not None or settings.removed:
        info.update(frozen_samples=settings.auto_samples is not None,
                    removed_samples=len(settings.removed))
    check()
    if ridge is not None:
        ground = a[_distance(ridge, inverted, a.shape, image.shape) <= 0]
        if ground.size and np.isfinite(ground).any():
            dark, mid = np.nanpercentile(ground, [1, 50])
            low = min(float(dark)*.85, 0.)
            high = max(low+1.e-25, low+(float(mid)-low)*13, low+(anchor-low)*9.6)
            info['ground_levels'] = [float(low), float(high)]
    if dome is not None:
        info['algorithm'] += ' + altitude and star-density constrained residual'
    if foreground is not None:
        info['foreground_pixels'] = int(np.count_nonzero(foreground))
        if anchor > 0 and ridge is not None:
            # Keep only a coarse display reference in the report. No source
            # pixels, branch coordinates, or native mask are embedded here.
            light = surface if dome is None else surface+dome
            field = cv2.resize(light.mean(axis=2), (32, 32), interpolation=cv2.INTER_AREA)
            gain = np.clip(anchor/np.maximum(field, anchor*.25), .2, 4.)
            # Return to the unmodified ground tone where a trunk crosses
            # the ridge. Interpolate a broad taper, not individual branches.
            altitude = _distance(ridge, inverted, field.shape, image.shape)/len(field)
            gain = 1.+(gain-1.)*_smoothstep((altitude-.03)/.065)
            info['foreground_gain'] = np.round(gain.astype(float), 5).tolist()
    edge = _foreground_reference(image, ridge, inverted) if ridge is not None else None
    return Model(image.shape, ridge, inverted, pos[selected], surface, anchor, info, dome, edge,
                 foreground)


def render(image, model, settings=Settings(), check=lambda: None, kind='corrected'):
    """Subtract only the slowly varying field, in the original numeric units."""
    _validate(settings)
    check()
    if kind not in ('corrected', 'model'):
        raise ValueError('배경 모델 또는 보정 영상을 선택하세요.')
    h, w = image.shape[:2]
    mono = image.ndim == 2
    if (mono and model.surface.shape[2] != 1) or (not mono and image.shape[2] != model.surface.shape[2]):
        raise ValueError('모델과 입력 사진의 채널 수가 일치하지 않습니다.')
    if settings.strength == 0 and kind == 'corrected':
        return image.astype('f', copy=True)
    result = np.empty_like(image, dtype='f')
    ridge = _ridge_at(model.ridge, image.shape, model.shape) if model.ridge is not None else None
    protected = foreground_at(model.foreground, image.shape)
    # Interpolate directly instead of using a remap lookup table with
    # fractional positions quantized to 1/32. Avoid repeated vertical steps
    # in very steep gradients or images wider than the remap size limit.
    x = np.linspace(0, model.surface.shape[1]-1, w, dtype='f')
    y = np.linspace(0, model.surface.shape[0]-1, h, dtype='f')
    xi = np.minimum(x.astype(int), model.surface.shape[1]-2)
    xf = (x-xi).astype('f')[None, :, None]
    surface = model.surface
    if model.dome is not None and settings.low_glow:
        surface = surface+settings.low_glow*model.dome
    tab = surface[:, xi]*(1-xf)+surface[:, xi+1]*xf
    if mono:
        tab = tab[..., 0]
    for top in range(0, h, 160):
        check()
        sl = slice(top, min(h, top+160))
        yi = np.minimum(y[sl].astype(int), tab.shape[0]-2)
        yf = (y[sl]-yi).astype('f').reshape((-1,)+(1,)*(tab.ndim-1))
        sky = tab[yi]*(1-yf)+tab[yi+1]*yf
        if kind == 'model':
            result[sl] = sky
            if ridge is not None:
                rows = np.arange(sl.start, sl.stop)[:, None]
                result[sl][(rows >= ridge) if not model.inverted else (rows <= ridge)] = np.nan
            if protected is not None:
                result[sl][protected[sl] > 0] = np.nan
            continue
        data = image[sl]
        delta = sky-model.anchor
        if not mono and settings.color < 1:
            lum = delta.mean(axis=-1)
            delta = settings.color*delta + (1-settings.color)*lum[..., None]
        if ridge is None:
            result[sl] = data-settings.strength*delta
        else:
            rows = np.arange(sl.start, sl.stop, dtype='f')[:, None]
            distance = (ridge-rows)*(-1 if model.inverted else 1)
            # The sky side of a mixed pixel can carry only a fraction of
            # the modeled sky. A raw-dependent smoothstep on a large
            # subtraction can reverse contrast. Instead join additive
            # subtraction to a proportional shadow response with slopes
            # bounded between anchor/base and 1, including in bright haze.
            base = sky if mono else sky.mean(axis=-1)
            raw = data if mono else data.mean(axis=-1)
            scale = np.maximum(base, max(abs(model.anchor)*.15, 1.e-25))
            deficit = np.maximum(base-raw,0.)
            knee = np.maximum(np.minimum(abs(model.anchor),scale)*.06,1.e-25)
            # Smoothly join without affecting positive stellar residuals.
            soft = np.minimum(deficit,knee)
            fraction = (deficit-soft+.5*soft**2/knee)/scale
            fade = _smoothstep((.14-distance/h)/.11)
            # Join smoothly to black for positive sky backgrounds. A dark
            # branch or gap can lie outside the narrow horizon zone too.
            # The slopes of both alternatives stay positive in luminance.
            limit = np.maximum(0.,raw)/np.maximum(scale-.5*model.anchor,1.e-25)
            alpha = np.where((base>model.anchor)&(model.anchor>0.),
                             np.minimum(1.-fade*np.minimum(fraction,1.),limit),1.)
            alpha = np.where(distance>0.,alpha,0.)
            if not mono:
                alpha = alpha[..., None]
            result[sl] = data-settings.strength*alpha*delta
            np.copyto(result[sl], data, where=alpha == 0)
        # Do not lift the unexposed, zero-filled boundary of a rotated stack.
        blank = data == 0 if mono else (data == 0).all(axis=2)
        result[sl][blank] = 0
        if protected is not None:
            cover = protected[sl]
            if cover.dtype == bool:
                np.copyto(result[sl], data, where=cover if mono else cover[..., None])
            else:
                # At preview resolution only the sky fraction is corrected.
                if not mono:
                    cover = cover[..., None]
                result[sl] += (data-result[sl])*cover
    check()
    return result


def levels(image, model):
    """A linked sky stretch. Discard the foreground and frame borders."""
    a = downsample(image, 1200)
    lum = a if a.ndim == 2 else a.mean(axis=2)
    mask = np.isfinite(lum) & (lum != 0)
    if model.ridge is not None:
        mask &= _distance(model.ridge, model.inverted, a.shape, model.shape) > .055*len(a)
    if model.foreground is not None:
        mask &= foreground_at(model.foreground, a.shape) == 0
    if mask.sum() < 64:
        mask = np.isfinite(lum)
    if not mask.any():
        raise ValueError('표시할 유효한 픽셀이 없습니다.')
    sky = lum[mask]
    median = float(np.median(sky))
    mad = float(1.4826*np.median(np.abs(sky-median)))
    spread = max(mad, abs(median)*.0003, 1.e-25)
    if a.ndim == 3:
        # A large sensor cast must not clip an entire color plane.
        spread = max(spread, float(np.ptp(np.median(a[mask][::5], axis=0)))*.36)
    if model.ridge is not None:
        # A better fit lowers the sky MAD. Keep very narrow stretches from
        # promoting chroma noise and clipping the faint dust lanes.
        spread = max(spread, .24*(float(np.percentile(sky,95))-median))
    return median - 2.5*spread, median+22*spread


def stretch(image, lv, exposure=0., bits=8):
    """Linked display transform with a soft toe and highlight roll-off."""
    if bits not in (8, 16):
        raise ValueError('보기용 출력은 8비트 또는 16비트를 사용하세요.')
    low, high = map(float, lv)
    if not np.isfinite([low, high, exposure]).all() or high <= low:
        raise ValueError('미리보기 밝기 범위를 확인하세요.')
    x = image.astype('f', copy=True)
    x -= low
    x *= 2.**float(exposure)/(high-low)
    bad = ~np.isfinite(x)
    x[bad] = 0.
    negative = x < 0
    toe = .072/(1.-25.*x[negative])
    np.maximum(x, 0, out=x)
    x *= 5.5
    np.arcsinh(x, out=x)
    x *= .326
    x += .072
    x[negative] = toe
    bright = x > .83
    x[bright] = 1.-.17/(1.+(x[bright]-.83)/.17)
    x[bad] = 0.
    dtype = np.uint8 if bits == 8 else np.uint16
    rgb = np.rint(x*((1 << bits)-1)).astype(dtype)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    return np.ascontiguousarray(rgb)


def _horizon_view(image, distance, height, pivot, span, need):
    """Restrict display compression to mixed pixels and strong outliers.

    The first few rows above a stacked foreground can be single exposures.
    Suppress their excess noise gradually without drawing a wide, uniform
    band around every silhouette. Use a common RGB gain, never a spatial
    blur. This display transform does not enter the linear science files.
    """
    near = np.maximum(distance/height, 0.)
    transition = np.exp(-np.square(near/.016))
    reach = _smoothstep(1.-near/.175)
    local = image-pivot
    peak = abs(local) if image.ndim==2 else np.max(abs(local),axis=2)
    ratio = peak/max(span,1.e-25)
    # A bounded shoulder anchored to the sky median controls color excursions
    # in very bright cloud banks, even on narrow histogram stretches.
    factor = 1.+need*(.68*reach+10.*transition+
                      (6.2*reach+8.*transition)*ratio)
    # Even a mild stretch amplifies the one-frame noise right at a ridge.
    factor += (1.-need)*transition*.65
    # Keep bright stellar cores visible in a steep stretch. The gain can
    # only increase beyond the shoulder, so highlight order is preserved.
    recover = _smoothstep((ratio-1.5)/4.)*_smoothstep((near-.012)/.035)
    factor = factor/(1.+(factor-1.)*recover)
    if image.ndim == 3:
        factor = factor[...,None]
    return np.where(factor==1.,image,pivot+local/factor)


def _foreground_reference(image, ridge, inverted):
    """Robust land-side reference for the display of optically mixed pixels."""
    from scipy.ndimage import median_filter
    h,w = image.shape[:2]
    # Sample a small ribbon inside the ground, not scattered sky light at
    # the edge itself. This stays fixed for every band and every zoom level.
    offsets = np.linspace(max(1.,h*.003),max(3.,h*.0065),11)
    yy = np.rint(ridge[None,:]+(-1 if inverted else 1)*offsets[:,None]).astype(int)
    land = image[np.clip(yy,0,h-1),np.arange(w)]
    if land.ndim == 3:
        land = land.mean(-1)
    v = np.median(land,axis=0)
    finite = np.isfinite(v)
    if not finite.any():
        return None
    v = np.interp(np.arange(w),np.where(finite)[0],v[finite])
    smooth = median_filter(v,size=2*max(1,round(.004*w))+1,mode='nearest')
    return gaussian_filter1d(smooth,max(1.,.004*w),mode='nearest').astype('f')


def _edge_rolloff(values, distance, height, edge, ground, exposure=0., *, tree_feather=None):
    """Match the display on opposite sides of a narrow, mixed-pixel zone.

    Limit the local excursion, retaining luminance ordering and RGB detail.
    Neither foreground samples in FITS nor the linear TIFF are retouched.
    """
    w = distance.shape[1]
    width = max(1.35,.0025*height)
    if edge is None or not np.any(abs(distance)<width):
        return values
    if len(edge)!=w:
        edge = np.interp((np.arange(w)+.5)*len(edge)/w-.5,np.arange(len(edge)),edge)
    land = stretch(edge[None,:],ground,exposure,16)[...,0].astype('f')/65535.
    sky = float(stretch(np.full((1,1),ground[0]+(ground[1]-ground[0])*.104,'f'),
                        ground,exposure,16)[0,0,0])/65535.
    # Predict an edge level between the adjacent land and the sky pedestal.
    # Bright distant haze may already be lighter than the sky pedestal.
    center = land+(sky-land)*_smoothstep(.52+distance/width*.82)
    t = _smoothstep(1.-abs(distance)/width)
    if tree_feather is not None:
        # A trunk crossing the horizon has no sky/land seam to compress.
        # The mask stops one pixel above the ridge. Extend the full
        # attenuation slightly past that last pixel even on small previews.
        t *= 1.-_smoothstep(tree_feather/.5)
    t *= 1.-_smoothstep((land-.36)/.25)
    if values.ndim == 3:
        center = center[...,None]
        t = t[...,None]
    local = values-center
    shoulder = .009+.027*_smoothstep(abs(distance)/width)
    # An odd, monotone shoulder. Do not force the seam to a fixed grey.
    if values.ndim==3:
        shoulder = shoulder[...,None]
    adjusted = center + local/(1.+abs(local)/shoulder)
    return values+t*(adjusted-values)


def presentation(image, model, lv, exposure=0., bits=8, *, top=0, shape=None):
    """Render a full image or a band. Keep the foreground on a fixed curve."""
    if model.ridge is None or 'ground_levels' not in model.info:
        return stretch(image, lv, exposure, bits)
    size = image.shape if shape is None else shape
    def valid_view(view):
        # Do not lift padded pixels at the ends of a rotated stack, even
        # when the stored silhouette passes through a missing corner.
        valid = (np.isfinite(image)&(image!=0) if image.ndim==2 else
                 np.isfinite(image).all(2)&(image!=0).any(2))
        view[~valid] = 0
        return view
    r = _ridge_at(model.ridge, size, model.shape)
    rows = np.arange(top, top+len(image), dtype='f')[:, None]
    d = (r-rows)*(-1 if model.inverted else 1)
    width = max(.75, .0006*size[0])
    coverage = foreground_at(model.foreground, size)
    feather = foreground_feather(coverage, size, top, len(image))
    if np.min(d) >= .175*size[0] and (feather is None or not feather.any()):
        return valid_view(stretch(image, lv, exposure, bits))
    gain = foreground_gain(model.info, coverage, size, top, len(image))
    source = image if gain is None else image*(gain if image.ndim == 2 else gain[..., None])
    base = stretch(source, model.info['ground_levels'], exposure, bits)
    unit = float((1 << bits)-1)
    if np.max(d) <= 0:
        view = _edge_rolloff(base.astype('f')/unit,d,size[0],model.edge,
                             model.info['ground_levels'],exposure,tree_feather=feather)
        return valid_view(np.rint(unit*view).astype(base.dtype))
    # A smooth toe and shoulder accommodate real clouds and horizon glow,
    # whose contrast range can far exceed the dark sky at the zenith.
    mid = lv[0]+(lv[1]-lv[0])*(2.5/24.5)
    # Use the same sky curve all the way down for an uncorrected frame.
    # Gradually open up latitude when a steep *display* stretch would clip
    # the low-altitude sky. Map all colors with a shared factor.
    span = lv[1]-lv[0]
    need = float(_smoothstep((abs(model.anchor)/span-.25)/1.6))
    adjusted = _horizon_view(image,d,size[0],mid,span,need)
    softened = stretch(adjusted, lv, exposure, bits)
    t = _smoothstep(d/width)[..., None]
    if feather is not None and feather.any():
        # Recover stars in genuine gaps between branches. Only sky pixels
        # can regain the steep display stretch, never the protected cores.
        protect = foreground_alpha(coverage, size, top, len(image))
        protect = foreground_mix(protect, feather, softened.mean(axis=2, dtype='f')/unit,
                                 base.mean(axis=2, dtype='f')/unit)
        t *= 1.-protect[..., None]
    view = (base+t*(softened.astype('f')-base))/unit
    view = _edge_rolloff(view,d,size[0],model.edge,model.info['ground_levels'],exposure,
                         tree_feather=feather)
    return valid_view(np.rint(unit*view).astype(base.dtype))
