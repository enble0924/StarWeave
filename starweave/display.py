"""A single linked, asinh display transform for comparable before/after views."""
import cv2
import numpy as np


def downsample(data, size=1800):
    h, w = data.shape[:2]
    ratio = min(1., size / max(h, w))
    # Avoid modifying a source array or a read-only memory-mapped tile.
    if ratio == 1.:
        return data.astype(np.float32, copy=True)
    # FITS memory maps are big-endian. OpenCV expects native byte order.
    return cv2.resize(data.astype(np.float32, copy=False),
                      (max(1, round(w * ratio)), max(1, round(h * ratio))),
                      interpolation=cv2.INTER_AREA)


def limits(sample):
    a = sample if sample.ndim == 2 else sample.mean(axis=-1)
    valid = a[np.isfinite(a)]
    if not valid.size:
        raise ValueError('미리 볼 유효한 픽셀이 없습니다.')
    low, center, high = np.percentile(valid, [.25, 50, 99.97])
    mad = 1.4826 * np.median(np.abs(valid - center))
    black = min(low, center - 2.5 * mad)
    # Lamps and saturated stars can be two orders of magnitude brighter than
    # the actual sky. Keep the median visible even on an untracked nightscape.
    white = max(min(high, black + 15 * (center-black)), center + 5 * mad, black + 1e-10)
    return float(black), float(white)


def preview8(array, levels=None):
    small = downsample(array)
    low, high = levels or limits(small)
    return _stretch(small, low, high)


def full_preview(array, levels, check):
    """Render all source pixels for 1:1 inspection in the desktop viewer."""
    h, w = array.shape[:2]
    result = np.empty((h, w, 3), np.uint8)
    for y in range(0, h, 160):
        check()
        result[y:y+160] = _stretch(array[y:y+160].astype(np.float32, copy=True), *levels)
    return result


def _stretch(small, low, high):
    np.nan_to_num(small, copy=False, nan=low, posinf=low, neginf=low)
    small -= low
    small *= 12. / max(high - low, 1e-10)
    np.maximum(small, 0, out=small)
    np.arcsinh(small, out=small)
    small *= 255. / np.arcsinh(12.)
    rgb = np.rint(np.clip(small, 0, 255)).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2)
    return np.ascontiguousarray(rgb)
