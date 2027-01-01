"""Conservative correction of smooth *additive* corner residuals after extraction.

This is not flat-field calibration. A shared sky offset changes neither stellar
flux above the local background nor the contrast of small-scale structures.
Only observable edge darkening repeated in several directions is eligible.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _samples(a, sky):
    """Spatially uniform sky measurements. Hold out whole patches for validation."""
    h, w, c = a.shape
    step = max(3., min(5., min(h, w)/40.), max(h, w)/120.)
    nx, ny = round(w/step), round(h/step)
    n = min(11, int(step))
    x, y = np.meshgrid(np.arange(nx), np.arange(ny))
    u = (np.arange(n)+.5)/n
    xi = np.floor((x.ravel()[:, None]+u)*w/nx).astype(int)[:, None, :]
    yi = np.floor((y.ravel()[:, None]+u)*h/ny).astype(int)[:, :, None]
    data = a[yi, xi].reshape(-1, n*n, c).astype('f', copy=False)
    good = np.isfinite(data).all(axis=2) & (data != 0).any(axis=2)
    if sky is not None:
        good &= sky[yi, xi].reshape(good.shape) > .9
    use = good.mean(axis=1) >= .8
    data[~good] = np.nan
    if not use.any():
        return np.empty(0), np.empty(0), np.empty((0, c)), np.empty(0, bool)
    value = np.nanmedian(data[use], axis=1).astype(float)
    test = ((x+2*y).ravel()[use] % 3 == 0)
    return (x.ravel()[use]+.5)/nx, (y.ravel()[use]+.5)/ny, value, test


def _radius(x, y, aspect):
    return np.hypot((x-.5)*aspect, y-.5)*2/np.hypot(aspect, 1.)


def _surface(x, y, model):
    """Blend broad radial profiles continuously across the axes of the frame."""
    r = _radius(x, y, model['aspect'])
    xw, yw = _smooth(3*x-1.)[..., None], _smooth(3*y-1.)[..., None]
    profiles = PchipInterpolator(model['radius'], model['offset'], axis=0)
    delta = profiles(np.clip(r, profiles.x[0], profiles.x[-1]))
    top = delta[..., 0, :]*(1-xw)+delta[..., 1, :]*xw
    bottom = delta[..., 2, :]*(1-xw)+delta[..., 3, :]*xw
    return (top*(1-yw)+bottom*yw)*_smooth((r-.50)/.22)[..., None]


def fit(image, sky=None, check=lambda: None):
    """Estimate an optional edge correction in native linear units, JSON-safe."""
    check()
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or a.shape[2] not in (1, 3):
        raise ValueError('흑백 또는 RGB 이미지를 선택하세요.')
    h, w, c = a.shape
    if sky is not None:
        sky = np.asarray(sky)
        if sky.shape != (h, w):
            raise ValueError('하늘 마스크와 사진의 크기가 다릅니다.')
    result = dict(reliable=False, patches=0, before=0., after=0.,
                  warning='모서리의 하늘 표본이 부족해 주변부 보정을 생략했습니다.')
    if min(h, w) < 80:
        return result
    x, y, z, test = _samples(a, sky)
    check()
    result['patches'] = len(z)
    r = _radius(x, y, w/h)
    quadrant = (x >= .5).astype(int)+2*(y >= .5)
    mid = (r > .42) & (r < .64) & ~test
    outer = r > .855
    if mid.sum() < 70 or (outer & test).sum() < 12:
        return result

    # Use one robust reference from the mid-field, never the usually brighter
    # central object. Compare to a local reference too to reject linear slopes.
    anchor = np.median(z[mid], axis=0)
    lum = z.mean(axis=1)
    scatter = 1.4826*np.median(abs(lum[mid]-np.median(lum[mid])))
    floor = max(scatter*.45, np.max(abs(anchor))*1.e-6, 1.e-30)
    radius = np.linspace(.50, .98, 13)
    supported, evidence, curves = [], [], []
    for q in range(4):
        check()
        region = quadrant == q
        m = mid & region
        edge = outer & region & ~test
        if m.sum() < 20 or edge.sum() < 8 or (outer & region & test).sum() < 4:
            continue
        supported.append(q)
        local = np.median(z[m], axis=0)
        rim = np.median(z[edge], axis=0)
        fall = min((local-rim).mean(), (anchor-rim).mean())
        shoulder = region & ~test & (r > .69) & (r < .78)
        # A central nebula can also appear radial, but it should already
        # have faded before the outer edge of the field.
        if (fall <= floor or shoulder.sum() < 8
                or np.median(lum[shoulder])-rim.mean() <= .20*fall):
            continue
        evidence.append(fall)
        # Interpolate through sparse bins, holding the last supported value.
        bins, profile = [], []
        for center in radius:
            here = region & ~test & (abs(r-center) < .03)
            if here.sum() >= 4:
                bins.append(np.median(r[here]))
                profile.append(anchor-np.median(z[here], axis=0))
        if len(bins) < 4:
            return result
        curves.append((q, np.column_stack([np.interp(radius, bins, channel)
                                            for channel in np.array(profile).T])))
    if len(supported) < 2 or (len(supported) < 3 and sky is None):
        return result
    result['warning'] = '여러 모서리에서 일관된 밝기 저하가 확인되지 않아 보정을 생략했습니다.'
    needed = min(len(supported), 3)
    if len(evidence) < needed:
        return result
    # A foreground or a bad stack edge in one direction must not determine
    # the whole correction. Require comparable drops and limit extrapolation.
    typical = np.median(evidence)
    if np.count_nonzero(np.asarray(evidence) > .20*typical) < needed:
        return result
    common = np.median([p for _, p in curves], axis=0)
    offsets = np.zeros((len(radius), 4, c))
    for q, p in curves:
        blend = .85*p + .15*common
        offsets[:, q] = np.clip(blend, 0., 2.3*typical)
    offsets = gaussian_filter1d(offsets, .78, axis=0, mode='nearest')
    model = dict(radius=radius.tolist(), offset=offsets.tolist(), aspect=w/h)
    check()
    held = outer & test & np.isin(quadrant, supported)
    delta = _surface(x[held], y[held], model)
    diff = z[held]-anchor
    if c == 3:
        # A luminance falloff alone is not evidence for color shading.
        # Preserve existing color if held-out chroma doesn't improve.
        def chroma(a):
            return np.median(abs(a-a.mean(axis=1, keepdims=True)))
        if chroma(diff+delta) >= .95*chroma(diff):
            offsets[:] = offsets.mean(axis=2, keepdims=True)
            model['offset'] = offsets.tolist()
            delta = _surface(x[held], y[held], model)
    before = float(np.median(abs(diff.mean(axis=1))))
    after = float(np.median(abs((diff+delta).mean(axis=1))))
    result.update(before=before, after=after)
    # A horizon may expose only two corners. Compare with a planar gradient
    # on the very same held-out samples to avoid treating tilt as falloff.
    if needed == 2:
        train = mid | (outer & ~test)
        plane = np.column_stack((x, y, np.ones(len(z))))
        slope = np.linalg.lstsq(plane[train], lum[train], rcond=None)[0]
        if np.median(abs(lum[held]-plane[held] @ slope)) < max(.3*before, after):
            return result
    if after >= .84*before or np.median(abs(diff+delta)) > np.median(abs(diff)):
        result['warning'] = '검증 표본의 밝기·색 편차가 충분히 감소하지 않아 보정을 생략했습니다.'
        return result
    return dict(result, **model, reliable=True, warning='')


def apply(image, model, strength, *, top=0, shape=None, left=0):
    """Correct a full frame, scaled preview or tile. The caller blends the sky mask."""
    out = np.array(image, dtype='f', copy=True, order='C')
    if not model or not model.get('reliable') or not strength:
        return out
    if not 0. <= strength <= 1.:
        raise ValueError('주변부 보정량은 0~100% 사이로 설정하세요.')
    a = out[..., None] if out.ndim == 2 else out
    if a.ndim != 3 or a.shape[2] not in (1, 3):
        raise ValueError('흑백 또는 RGB 이미지를 선택하세요.')
    h, w = a.shape[:2] if shape is None else shape[:2]
    if top < 0 or left < 0 or top+a.shape[0] > h or left+a.shape[1] > w:
        raise ValueError('주변부 보정 좌표가 사진 영역을 벗어났습니다.')
    if not a.size:
        return out
    # The surface is smooth. Interpolate on the same grid for all strips
    # and all preview scales, in pixel-center coordinates.
    size = 160
    x = (left+np.arange(a.shape[1])+.5)*(size/w)
    y = (top+np.arange(a.shape[0])+.5)*(size/h)
    i, j = x.astype(int), y.astype(int)
    fx, fy = (x-i).astype('f')[:, None], (y-j).astype('f')[:, None, None]
    axis = np.linspace(0., 1., size+1)
    rows = _surface(axis[None, :], axis[j.min():j.max()+2, None], model).astype('f')
    if rows.shape[-1] != a.shape[-1]:
        raise ValueError('주변부 보정 모델과 사진의 채널 수가 다릅니다.')
    rows *= strength
    grid = rows[:, i]*(1-fx)+rows[:, i+1]*fx
    j -= j.min()
    for start in range(0, len(a), 96):
        s = slice(start, start+96)
        change = grid[j[s]]*(1-fy[s])+grid[j[s]+1]*fy[s]
        # Do not fill registration voids or partially invalid RGB pixels.
        block = a[s]
        if a.shape[2] == 1:
            valid = np.isfinite(block[..., 0]) & (block[..., 0] != 0)
        else:
            red, green, blue = np.moveaxis(block, -1, 0)
            valid = np.isfinite(red) & np.isfinite(green) & np.isfinite(blue)
            valid &= (red != 0) | (green != 0) | (blue != 0)
        np.add(block, change, out=block, where=valid[..., None])
    return out
