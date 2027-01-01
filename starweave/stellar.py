"""Relative stellar white balance and a neutral-point estimate for linear data.

This measures the median color of the available stars. Their actual colors,
interstellar reddening and sensor response are unknown. The result is a
heuristic white balance, not an absolute photometric calibration.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree


_UNIT = (1., 1., 1.)
_MIN_STARS = 12


@dataclass(frozen=True)
class Estimate:
    background: tuple[float, float, float]
    gains: tuple[float, float, float]
    stars: np.ndarray
    reliable: bool
    reason: str
    scatter: float


def _region(shape, roi):
    h, w = shape
    if roi is None:
        return 0, 0, w, h
    try:
        box = np.asarray(roi, float)
    except (TypeError, ValueError) as exc:
        raise ValueError('배경 선택 영역의 위치를 확인하세요.') from exc
    if box.shape != (4,) or not np.all((box >= 0.) & (box <= 1.)):
        raise ValueError('배경 선택 영역은 사진 안에 지정하세요.')
    a, b = np.sort(box.reshape(2, 2), axis=0)
    start = np.floor(a*[w, h]).astype(int)
    end = np.ceil(b*[w, h]).astype(int)
    if np.any(end-start < 5):
        raise ValueError('배경 영역을 가로와 세로 각각 5픽셀 이상으로 넓혀 주세요.')
    return *start, *end


def _background(image, sky, roi):
    """Measure colors jointly in low-texture patches within the requested area."""
    x0, y0, x1, y1 = _region(image.shape[:2], roi)
    cols, rows = x1-x0, y1-y0
    nx, ny = min(28, max(1, cols//11)), min(24, max(1, rows//11))
    rx, ry = min(5, (cols-1)//2), min(5, (rows-1)//2)
    gx, gy = np.meshgrid(x0+(np.arange(nx)+.5)*cols/nx, y0+(np.arange(ny)+.5)*rows/ny)
    y, x = np.mgrid[-ry:ry+1, -rx:rx+1].reshape(2, -1)
    pos = gy.astype(int).reshape(-1, 1)+y, gx.astype(int).reshape(-1, 1)+x
    pixels = image[pos].astype(float)
    valid = np.isfinite(pixels).all(axis=2)
    if sky is not None:
        valid &= sky[pos]
    if not valid.any():
        raise ValueError('선택한 배경에 유효한 하늘 픽셀이 없습니다.')
    nonzero = np.any(pixels != 0., axis=2)
    # Registration padding is usually a minority of the field. If the
    # actual sky has a zero pedestal, do not select only the stars instead.
    if np.count_nonzero(valid & nonzero) > .5*np.count_nonzero(valid):
        valid &= nonzero
    use = valid.mean(axis=1) > .7
    if not use.any():
        raise ValueError('배경을 측정할 하늘이 부족합니다. 영역을 넓혀 주세요.')
    pixels = pixels[use]
    pixels[~valid[use]] = np.nan
    lum = pixels.mean(axis=2)
    center = np.nanmedian(lum, axis=1)
    dev = lum-center[:, None]
    scatter = np.nanmedian(abs(dev), axis=1)
    # Keep all three values from each pixel. Discard hot cores and the
    # brighter, more textured cells where diffuse emission is likely.
    keep = (dev >= -3.5*scatter[:, None]) & (dev <= 2.8*scatter[:, None])
    levels = np.nanmedian(np.where(keep[..., None], pixels, np.nan), axis=1)
    density = np.mean(dev > 5*scatter[:, None], axis=1)
    structure = scatter * (1.+5.*density)
    use = (structure <= np.percentile(structure, 68)) & (center <= np.percentile(center, 72))
    if not use.any():
        use = structure <= np.median(structure)
    rgb = np.median(levels[use], axis=0)
    return tuple(map(float, np.broadcast_to(rgb, (3,))))


def _candidates(image, sky, check):
    """Bound the peak count per tile so dense regions cannot dominate."""
    h, w = image.shape[:2]
    side, border = 640, 14
    kernel = np.ones((7, 7), np.uint8)
    quota = int(np.clip(2000*side**2/(h*w), 18, 550))
    result = []
    for top in range(0, h, side):
        for left in range(0, w, side):
            check()
            y0, x0 = max(0, top-border), max(0, left-border)
            box = np.s_[y0:top+side+border, x0:left+side+border]
            if sky is not None and not sky[box].any():
                continue
            tile = image[box].astype(np.float32, copy=False)
            lum = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
            valid = np.isfinite(lum)
            if sky is not None:
                valid &= sky[box]
            valid[:border, :] = False
            valid[-border:, :] = False
            valid[:, :border] = False
            valid[:, -border:] = False
            if not valid.any():
                continue
            high = cv2.GaussianBlur(lum, (7, 7), 1.05) - cv2.GaussianBlur(lum, (23, 23), 3.5)
            sample = high[::4, ::4][valid[::4, ::4]]
            sample = sample[np.isfinite(sample)]
            if len(sample) < 15:
                continue
            mid = np.median(sample)
            noise = 1.4826*np.median(abs(sample-mid))
            threshold = mid + max(6.*noise, 1e-6*np.max(abs(sample)), 1e-30)
            y, x = np.nonzero(valid & (high > threshold) & (high == cv2.dilate(high, kernel)))
            if len(y) > quota:
                topk = np.argpartition(high[y, x], -quota)[-quota:]
                y, x = y[topk], x[topk]
            if len(y):
                result.append(np.column_stack((x+x0, y+y0)))
    return np.vstack(result) if result else np.empty((0, 2), int)


def _apertures(image, sky, peaks, check):
    """Joint RGB aperture photometry with local annular sky subtraction."""
    y, x = np.mgrid[-13:14, -13:14].reshape(2, -1)
    r2 = x*x + y*y
    ring = (r2 >= 9**2) & (r2 <= 13**2)
    outer = (r2 > 6**2) & (r2 <= 10**2)
    inner = r2 <= 6**2
    core = r2 <= 3**2
    positions = np.column_stack((x, y))
    accepted = []
    if len(peaks) > 1:
        spacing = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
        peaks = peaks[spacing > 12.]
    for start in range(0, len(peaks), 128):
        check()
        xy = peaks[start:start+128]
        coords = xy[:, 1, None]+y, xy[:, 0, None]+x
        patch = image[coords].astype(float)
        ok = np.isfinite(patch).all(axis=(1, 2))
        if sky is not None:
            ok &= np.all(sky[coords], axis=1)
        if not ok.any():
            continue
        patch, xy = patch[ok], xy[ok]
        sky_rgb = np.median(patch[:, ring], axis=1)
        signal = patch-sky_rgb[:, None, :]
        noise = 1.4826*np.median(abs(signal[:, ring]), axis=1)
        peak = signal[:, core].max(axis=1)
        noise = np.maximum(noise, np.maximum(abs(peak)*1e-6, 1e-30))
        # Reject a clipped core even if only one channel has a plateau.
        flat = (signal[:, core] >= peak[:, None]*.998).sum(axis=1)
        ok = (flat <= 3).all(axis=1) & (peak > 4.*noise).all(axis=1)
        lum = signal.mean(axis=2)
        sigma = noise.mean(axis=1)
        bright = lum[:, core].max(axis=1)
        ok &= bright > 8.*sigma
        ok &= lum[:, outer].max(axis=1) < .35*bright+4.*sigma
        # Shape from a thresholded aperture; the photometric sum below uses
        # signed samples so a noisy color channel is not biased upward.
        weights = np.maximum(lum[:, inner]-1.5*sigma[:, None], 0.)
        mass = weights.sum(axis=1)
        ok &= (mass > 3.*bright) & (mass < 52.*bright)
        weights /= np.maximum(1e-30, mass[:, None])
        center = weights @ positions[inner]
        delta = positions[inner]-center[:, None]
        cov = delta.transpose(0, 2, 1) @ (delta*weights[..., None])
        var = np.linalg.eigvalsh(cov)
        ok &= (var[:, 0] > .32) & (var[:, 1] < 3.5*var[:, 0])
        ok &= np.linalg.norm(center, axis=1) < 1.8
        radius = np.clip(3.*np.sqrt(var.mean(axis=1)), 3.5, 7.5)
        dist = np.linalg.norm(positions-center[:, None], axis=2)
        aperture = np.clip(radius[:, None] + .5 - dist, 0., 1.)
        flux = (signal*aperture[..., None]).sum(axis=1)
        area = aperture.sum(axis=1)
        error = np.sqrt(area*(1.+1.6*area/ring.sum()))[:, None]*noise
        ok &= (flux > 9.*error).all(axis=1)
        if ok.any():
            accepted.append(np.column_stack((xy[ok]+center[ok], flux[ok], (sky_rgb+peak)[ok])))
    return np.vstack(accepted) if accepted else np.empty((0, 8))


def _ensemble(rows, shape):
    h, w = shape
    scatter = 0.
    gains = _UNIT
    if len(rows) >= _MIN_STARS + 5:
        # The input may already have had a spatially varying background
        # removed. Do not assume that saturation is exactly 1 or 65535.
        maxima = rows[:, 5:8]
        ceiling = np.percentile(maxima, 99., axis=0)
        # A population of equally bright, unclipped sources is valid too.
        # Drop only a distinct upper tail, never the whole population.
        distinct = np.mean(maxima >= ceiling, axis=0) < .1
        rows = rows[((maxima < ceiling) | ~distinct).all(axis=1)]
    if len(rows):
        ratios = np.log(rows[:, [2, 4]] / rows[:, 3:4])
        offset = np.median(ratios, axis=0)
        width = np.maximum(.04, 1.4826*np.median(abs(ratios-offset), axis=0))
        good = np.linalg.norm((ratios-offset)/width, axis=1) < 3.5
        rows, ratios = rows[good], ratios[good]
    if len(rows):
        center = np.median(ratios, axis=0)
        scatter = float(np.max(1.4826*np.median(abs(ratios-center), axis=0)))
        gains = float(np.exp(-center[0])), 1., float(np.exp(-center[1]))
    stars = rows[:, :2] / [w-1, h-1]
    if len(rows) < _MIN_STARS:
        reason = f'색을 측정할 별이 부족합니다. {_MIN_STARS}개 이상 필요합니다.'
    elif scatter > .55:
        reason = '별 색의 편차가 커서 수동 조절을 권장합니다.'
    elif min(gains) < .4 or max(gains) > 2.5:
        reason = '추정된 색 배율이 너무 큽니다. 채널과 배경을 확인하세요.'
    else:
        return gains, stars, True, '별의 색상 비율 중앙값으로 추정했습니다.', scatter
    return _UNIT, stars, False, reason, scatter


def analyze(image, sky=None, roi=None, check=lambda: None) -> Estimate:
    """Measure a linear image without modifying it. ROI only affects the background.

    Gains are relative to green. Scatter is the larger robust standard deviation
    of the natural-log R/G and B/G ratios. Coordinates use normalized x,y.
    """
    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[2] not in (1, 3) or min(image.shape[:2]) < 5:
        raise ValueError('5픽셀 이상의 흑백 또는 RGB 영상이 필요합니다.')
    if sky is not None:
        sky = np.asarray(sky, bool)
        if sky.shape != image.shape[:2]:
            raise ValueError('하늘 마스크와 사진의 크기가 다릅니다.')
    check()
    background = _background(image, sky, roi)
    if image.shape[-1] == 1:
        return Estimate(background, _UNIT, np.empty((0, 2)), False, '흑백 사진은 색 보정이 필요하지 않습니다.', 0.)
    peaks = _candidates(image, sky, check)
    stars = _apertures(image, sky, peaks, check)
    check()
    return Estimate(background, *_ensemble(stars, image.shape[:2]))
