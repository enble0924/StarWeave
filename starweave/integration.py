"""Linear, validity-aware, tiled registration and integration."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .terrain import mix_foreground
from . import trails


def noise_estimate(image, ridge=None):
    """Adjacent second differences cancel gradients, robustly ignoring stars."""
    h, w = image.shape[:2]
    s = max(1, max(h, w)//500)
    x = np.arange(1, w-1, s)
    y = np.arange(0, h, s)
    p = image[np.ix_(y, x)]
    d = image[np.ix_(y, x-1)] - 2*p + image[np.ix_(y, x+1)]
    if ridge is not None:
        d = d[y[:, None] < ridge[x] - .02*h]
    d = d[np.isfinite(d)]
    if not d.size:
        raise ValueError('노이즈를 측정할 유효한 하늘 영역이 부족합니다.')
    return max(float(np.median(np.abs(d - np.median(d)))) * 1.4826 / np.sqrt(6.),
               float(np.nanmedian(np.abs(p))) * 1e-7, 1e-12)


def flux_gain(reference, moving, alignment):
    """Estimate one overall scale from the brighter matched, unsaturated stars."""
    i = cKDTree(reference.xy).query(alignment.reference_xy)[1]
    j = cKDTree(moving.xy).query(alignment.moving_xy)[1]
    a = reference.flux[i]
    b = moving.flux[j]
    if len(a) < 12:
        return 1.
    ranks = np.argsort(a*b)
    selected = ranks[len(ranks)//3: max(len(ranks)//3+1, int(len(ranks)*.93))]
    ratio = np.log(a[selected] / np.maximum(b[selected], 1e-20))
    center = np.median(ratio)
    spread = np.median(abs(ratio-center))
    if not np.isfinite(center) or spread > .28 or abs(center) < max(.02, 2*spread/np.sqrt(len(ratio))):
        return 1.
    return float(np.clip(np.exp(center), .5, 2.))


def _inverse_map(inverse, x, y, correction):
    z = inverse[2, 0]*x + inverse[2, 1]*y + inverse[2, 2]
    sx = (inverse[0, 0]*x + inverse[0, 1]*y + inverse[0, 2])/z
    sy = (inverse[1, 0]*x + inverse[1, 1]*y + inverse[1, 2])/z
    if correction is not None:
        dx, dy = correction.maps(x, y)
        sx += dx
        sy += dy
    return sx, sy


def _sky_difference(difference, valid, offset):
    """Match only slowly varying differences between aligned landscape skies.

    An independent grid of samples must favor the field over a constant. The
    common astronomical signal in both frames cancels before any smoothing.
    """
    h, w = valid.shape
    block = max(12, int(round(max(h, w)/20)))
    ny, nx = h//block, w//block
    if min(nx, ny) < 5:
        return None
    data = (difference-offset).reshape(h, w, -1)
    grid = np.zeros((ny, nx, data.shape[-1]), np.float32)
    weight = np.zeros((ny, nx), np.float32)
    row, col = np.indices(valid.shape)
    valid = valid & np.isfinite(data).all(-1)
    holdout = valid & ((row+2*col) % 5 == 0)
    train = valid & ~holdout
    for j in range(ny):
        for i in range(nx):
            sl = np.s_[j*block:(j+1)*block, i*block:(i+1)*block]
            a = data[sl][train[sl]]
            if len(a) >= block**2//4:
                grid[j,i] = np.median(a, axis=0)
                weight[j,i] = 1
    if weight.sum() < .35*weight.size or holdout.sum() < 100:
        return None
    # Normalized convolution does not pull the background towards zero at
    # clipped or irregular silhouettes. Do not extrapolate into empty regions.
    den = cv2.GaussianBlur(weight, (7, 7), .95, borderType=cv2.BORDER_REPLICATE)
    field = cv2.GaussianBlur(grid, (7, 7), .95, borderType=cv2.BORDER_REPLICATE)
    field = field.reshape(grid.shape) / np.maximum(.06, den[..., None])
    prediction = cv2.remap(field, ((col+.5)/block-.5).astype('f'),
                           ((row+.5)/block-.5).astype('f'),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    actual = data[holdout]
    if np.median(abs(actual-prediction[holdout].reshape(actual.shape))) >= .965*np.median(abs(actual)):
        return None
    return field, block


def align_to_file(image, reference, matrix, correction, ridge, ref_ridge, gain, output, alpha, check,
                  footprint=None, objects=None, fixed=None):
    """Inverse map only once. Unsupported warp footprints are not black samples."""
    h, w = image.shape[:2]
    inverse = np.linalg.inv(matrix).astype(np.float32)
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    # Measure per-channel sky offsets in the actual overlap, comparing identical
    # locations at a sparse grid. A constant preserves extended sky structures.
    stride = max(1, max(h, w)//360)
    sx, sy = _inverse_map(inverse, x[:, ::stride], y[::stride], correction)
    valid = (sx >= 4) & (sy >= 4) & (sx < w-4) & (sy < h-4)
    if ref_ridge is not None:
        valid &= y[::stride] < ref_ridge[None, ::stride] - .025*h
    if ridge is not None:
        valid &= sy < ridge[np.clip(np.rint(sx).astype(int), 0, w-1)] - .025*h
    # Veto any exposure whose Lanczos footprint touches an obstruction in
    # that camera frame, including where the reference sees clear sky.
    veto = None
    if objects is not None:
        veto = cv2.dilate(objects.astype(np.uint8), np.ones((9, 9), np.uint8))
        valid &= cv2.remap(veto, sx, sy, cv2.INTER_NEAREST) == 0
    if fixed is not None:
        valid &= ~fixed[::stride, ::stride]
    sampled = cv2.remap(image, sx, sy, cv2.INTER_LINEAR)
    dif = reference[::stride, ::stride] - sampled * gain
    if np.isfinite(dif[valid]).sum() < 100:
        raise ValueError('기준 사진과 겹치는 유효 영역이 부족합니다.')
    offset = np.nanmedian(dif[valid], axis=0)
    if not np.isfinite(offset).all():
        raise ValueError('배경 밝기를 맞출 수 없습니다.')
    field = _sky_difference(dif, valid, offset) if ref_ridge is not None else None
    feather = max(8., min(h,w)*.035)
    for top in range(0, h, 192):
        check()
        sx, sy = _inverse_map(inverse, x, y[top:top+192], correction)
        margin = np.minimum(np.minimum(sx-3, w-4-sx), np.minimum(sy-3, h-4-sy))
        if footprint is not None:
            footprint[top:top+192] = margin > 0
        if ridge is not None:
            sky_edge = np.interp(sx, np.arange(w), ridge).astype(np.float32)
            margin = np.minimum(margin, sky_edge - max(4, .005*h) - sy)
        valid = margin > 0
        if veto is not None:
            valid &= cv2.remap(veto, sx, sy, cv2.INTER_NEAREST) == 0
        if fixed is not None:
            valid &= ~fixed[top:top+192]
        if alpha is not None:
            t = np.clip(margin/feather, 0, 1)
            np.maximum(1, np.rint(255*t*t*(3-2*t))).astype('uint8').tofile(alpha)
        warped = cv2.remap(image, sx, sy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        warped *= gain
        warped += offset
        if field is not None:
            grid, block = field
            gx, gy = np.broadcast_arrays((x/stride+.5)/block-.5, (y[top:top+192]/stride+.5)/block-.5)
            warped += cv2.remap(grid, gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped[~valid] = np.nan
        warped.tofile(output)
    return np.atleast_1d(offset).tolist(), field is not None


def _midpoint(a, counts):
    """Median along the first axis. NaN samples sort last."""
    ordered = np.sort(a, axis=0)
    n = np.maximum(1, counts).astype(np.intp)
    if a.ndim == 4:
        n = n[..., None]
    left = np.take_along_axis(ordered, ((n-1)//2)[None], axis=0)[0]
    right = np.take_along_axis(ordered, (n//2)[None], axis=0)[0]
    return .5*(left+right)


def combine(samples, method, weights, noise, feather=None, exclude=None):
    """Use a joint rejection decision for all RGB channels at each pixel."""
    rgb = samples.ndim == 4
    valid = np.isfinite(samples).all(axis=3) if rgb else np.isfinite(samples)
    coverage = valid.sum(axis=0, dtype=np.int32)
    count = coverage
    if exclude is not None:
        # Only discard a crossed exposure if two other observations remain.
        # Mutate this short-lived band mask to report actual exclusions.
        exclude &= valid
        exclude &= (coverage - exclude.sum(axis=0) >= 2)[None]
        valid &= ~exclude
        count = valid.sum(axis=0, dtype=np.int32)
    samples[~valid] = np.nan
    rejected = np.zeros_like(count)
    if method == 'median':
        return _midpoint(samples, count), coverage, coverage-count
    if method == 'clip':
        median = _midpoint(samples, count)
        dev = np.abs(samples - median)
        # A noise floor also protects low-count pixels and flat sensor values.
        mad = _midpoint(dev, count)
        scale = np.maximum(mad * 1.4826, max(float(noise), 1e-12))
        outlier = dev > 4.5*scale
        if rgb:
            outlier = outlier.any(axis=3)
        outlier &= valid & (count[None] >= 3)
        # Do not erase all samples in an unusual RGB combination.
        outlier &= (count - outlier.sum(axis=0) >= 2)[None]
        rejected = outlier.sum(axis=0, dtype=np.int32)
        valid &= ~outlier
        del dev, outlier
    samples[~valid] = 0
    if feather is None:
        den = np.einsum('i,ijk->jk', weights, valid, dtype=np.float64)
        total = np.einsum('i,i...->...', weights, samples, dtype=np.float64)
    else:
        local = feather * weights[:, None, None]
        local[~valid] = 0
        den = local.sum(axis=0, dtype=np.float64)
        total = np.einsum('ijk,ijk...->jk...', local, samples, dtype=np.float64)
    if rgb:
        den = den[..., None]
    result = np.divide(total, den, out=np.full_like(total, np.nan), where=den > 0)
    return result.astype(np.float32), coverage, rejected+(coverage-count)


def integrate(cache, reference, ridge, weights, noise, method, tick, alpha=None, tracks=None,
              trail_counts=None, trail_map=None, fixed=None):
    """Read bounded row bands from a single temporary file even for long runs."""
    n = len(weights)
    h, w = reference.shape[:2]
    shape = reference.shape
    result = np.empty_like(reference)
    cover = np.empty((h, w), np.int32)
    reject = np.empty_like(cover)
    size = int(np.prod(shape[1:]))
    rows = max(1, min(160, (48 << 20)//(4*n*size)))
    weights = np.asarray(weights, np.float32)
    with cache.open('rb') as stream:
        for top in range(0, h, rows):
            tick(top/h)
            bottom = min(h, top+rows)
            block = np.empty((n, bottom-top, *shape[1:]), np.float32)
            block[0] = reference[top:bottom]
            feather = None
            if alpha is not None:
                feather = np.empty((n, bottom-top, w), np.uint8)
                feather[0] = 255
            for i in range(1, n):
                stream.seek(((i-1)*h+top)*size*4)
                if stream.readinto(block[i]) != block[i].nbytes:
                    raise OSError('임시 정렬 파일을 끝까지 읽을 수 없습니다.')
                if alpha is not None:
                    alpha.seek(((i-1)*h+top)*w)
                    if alpha.readinto(feather[i]) != feather[i].nbytes:
                        raise OSError('겹침 영역 정보를 읽을 수 없습니다.')
            sl = slice(top, bottom)
            skip = trails.band(tracks, top, bottom, w, ridge, h) if tracks else None
            result[sl], cover[sl], reject[sl] = combine(block, method, weights, noise, feather, skip)
            if skip is not None:
                trail_counts += skip.sum(axis=(1,2), dtype=np.int64)
                trail_map[sl] = skip.sum(axis=0,dtype=np.int32)
            del block
            mix_foreground(result[sl], reference, ridge, top)
            if ridge is not None:
                land = np.arange(top, bottom)[:, None] >= ridge[None, :] - max(4., h*.005)
                if fixed is not None:
                    # Hold the real edge exactly. Only the sky side gets a
                    # short taper to avoid a hard change in the noise level.
                    lo, hi = max(0, top-5), min(h, bottom+5)
                    if fixed[lo:hi].any():
                        dist = cv2.distanceTransform((~fixed[lo:hi]).astype('uint8'), cv2.DIST_L2, 3)
                        t = np.minimum(1., dist[top-lo:bottom-lo]*.25)
                        edge = (t < 1) & (t > 0) & ~land
                        mix = t[edge]
                        mix = mix*mix*(3-2*mix)
                        if reference.ndim == 3:
                            mix = mix[:, None]
                        result[sl][edge] = reference[sl][edge]*(1-mix) + result[sl][edge]*mix
                        result[sl][fixed[sl]] = reference[sl][fixed[sl]]
                        land |= fixed[sl]
                good = np.isfinite(reference[sl])
                cover[sl][land] = (good.all(axis=2) if good.ndim == 3 else good)[land]
                reject[sl][land] = 0
                if skip is not None:
                    trail_counts -= (skip & land[None]).sum(axis=(1,2),dtype=np.int64)
                    trail_map[sl][land] = 0
    return result, cover, reject


def largest_rectangle(mask):
    """Exact axis-aligned overlap via a row histogram with equal runs merged."""
    h, w = mask.shape
    heights = np.zeros(w, int)
    best, bounds = 0, None
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        starts = np.r_[0, np.flatnonzero(np.diff(heights)) + 1, w]
        stack = []
        for x in starts:
            level = heights[x] if x < w else 0
            left = x
            while stack and stack[-1][1] > level:
                left, height = stack.pop()
                area = (x-left)*height
                if area > best:
                    best = area
                    bounds = tuple(map(int, (left, y+1-height, x, y+1)))
            if level and (not stack or stack[-1][1] != level):
                stack.append((left, level))
    if not bounds:
        raise ValueError('모든 사진이 겹치는 영역이 없습니다. 공통 영역 자르기를 끄세요.')
    return bounds
