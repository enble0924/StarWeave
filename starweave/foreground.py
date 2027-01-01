"""Opaque silhouettes above a landscape horizon, measured in camera pixels."""
from __future__ import annotations

import cv2
import numpy as np


def _luma(image):
    if image.ndim == 2:
        return np.asarray(image, 'f')
    return cv2.transform(image, np.full((1, 3), 1/3, 'f'))


def _proxy(image):
    h, w = image.shape[:2]
    factor = max(1, int(np.ceil(max(h, w)/3072)))
    if factor > 1:
        # Integer binning over almost all RAW formats. Keep the edge pixels too.
        image = cv2.resize(image, (round(w/factor), round(h/factor)), interpolation=cv2.INTER_AREA)
    return _luma(image)


def _field(image, ridge):
    h, w = image.shape[:2]
    grey = _proxy(image)
    ny, nx = grey.shape
    line = np.interp((np.arange(nx)+.5)*w/nx-.5, np.arange(w), ridge)
    valid = np.isfinite(grey)
    if not valid.all():
        # Missing detector columns or a FITS invalid border are not silhouettes.
        # Fill only for the local filters, and never classify the filled pixels.
        if not valid.any():
            return None
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        grey = grey[tuple(nearest)]
    sky = (np.arange(ny)[:, None]+.5)*h/ny-.5 < line
    sample = grey[::5, ::5][sky[::5, ::5]]
    if len(sample) < 32:
        return None
    center = float(np.median(sample))
    if center <= 0:
        return None
    # Suppress positive outliers BEFORE building the stationary image, otherwise
    # a series of star trails looks like disconnected holes in a branch.
    grey = np.where(sky, grey/center, 0.).astype('f', copy=False)
    local = cv2.medianBlur(grey, 5)
    grey = np.minimum(grey, local+.08*np.maximum(.35, local))
    return grey, sky


class Stationary:
    """Accumulate a bounded tripod-coordinate guide, without registering stars."""
    def __init__(self):
        self.total = self.count = self.shape = None

    def add(self, image, ridge):
        if ridge is None or (self.shape is not None and image.shape != self.shape):
            return
        field = _field(image, ridge)
        if field is None:
            return
        grey, sky = field
        if self.total is None:
            self.shape = image.shape
            self.total = np.zeros_like(grey)
            self.count = np.zeros_like(grey)
        self.total += grey
        self.count += sky

    def guide(self, image, ridge, check):
        if self.total is None or self.shape != image.shape or self.count.max() < 2:
            return None
        grey = self.total/np.maximum(self.count, 1)
        sky = self.count >= self.count.max()*.6
        grey[~sky] = 0
        return _silhouettes(grey, sky, check)


def _silhouettes(grey, sky, check):
    """Trace high-contrast structures connected to a border or the skyline.

    Closing estimates the unoccluded sky behind branches at two scales. A
    broad dark region alone is ambiguous (dust, clouds, lens shading). Demand
    fine-scale edges before following fainter connected filaments.
    """
    h, w = grey.shape
    size = min(h, w)
    if size < 32:
        return None
    check()
    smooth = cv2.GaussianBlur(grey, (5, 5), .87)
    residual = (smooth - cv2.blur(smooth, (5, 5)))[::4, ::4][sky[::4, ::4]]
    if not residual.size:
        return None
    noise = max(.001, 1.483*float(np.median(abs(residual-np.median(residual)))))
    clean = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((5, 5), 'uint8'))
    def close(radius):
        return cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((2*radius+1,)*2, 'uint8'))
    fine = close(max(4, round(.004*size)))
    mid = close(max(7, round(.014*size)))
    wide = close(max(12, round(.045*size)))
    scale = np.maximum(.23, mid)
    delta = mid-smooth
    detail = fine-smooth
    deep = (wide-smooth > .51*np.maximum(.23, wide) + 2*noise)
    # Hard roof lines, poles and solid trunks may be wider than the fine
    # closing. Require a sharp boundary as well as a large, deep shadow.
    local_high = cv2.dilate(smooth, np.ones((7, 7), 'uint8'))
    rim = (local_high - smooth) > .30*np.maximum(.23, local_high) + 2*noise
    if noise < .014 and np.count_nonzero(rim & sky) > .08*size:
        broad = close(max(16, round(.155*size)))
        solid = (broad-smooth > .69*np.maximum(.23, broad) + 3*noise) & sky
        # Require a substantial sharp rim. Gradual darkening at the corners
        # (vignetting) also appears in a very large closing.
        _, parts, stats, _ = cv2.connectedComponentsWithStats(solid.astype('uint8'))
        edges = np.bincount(parts[solid & rim], minlength=len(stats))
        solid_parts = edges >= .35*(stats[:, 2]+stats[:, 3])
        solid_parts[0] = False
        deep |= solid_parts[parts]
    core = ((delta > .24*scale + 2.5*noise) | deep) & sky
    sharp = core & ((detail > .112*scale + 2*noise) | (deep & rim))
    if sharp.sum() < max(5, .025*size):
        return None
    check()
    # Bridge interruptions (star centres, wind and gaps against the horizon)
    # for the component test ONLY. The filled gaps never become foreground.
    r = max(2, round(.004*size))
    joined = cv2.dilate(core.astype('uint8'), np.ones((2*r+1,)*2,'uint8'))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    anchors = np.unique(np.concatenate([labels[0], labels[:,0], labels[:,-1], labels[-1],
                                       labels[~sky]]))
    hits = np.bincount(labels[sharp], minlength=len(stats))
    use = np.zeros(len(stats), bool)
    use[anchors] = True
    use[0] = False
    use &= (stats[:, 3]-2*r >= max(9, .025*size)) & (hits >= max(5, .025*size))
    if not use.any():
        return None
    support = use[labels]
    limit = max(3, round(.012*size))
    near = cv2.dilate(support.astype('uint8'), np.ones((2*limit+1,)*2, 'uint8'))
    # Grow to weaker leaves and twigs only in the vicinity of proven objects.
    weak = ((delta > .16*scale + 2*noise) | deep |
            (detail > .065*scale + 2.1*noise)) & sky & (near != 0)
    _, groups, stats, _ = cv2.connectedComponentsWithStats(weak.astype('uint8'))
    keep = stats[:, 4] >= max(6, size*.009)
    keep[0] = False
    shape = keep[groups]
    if not shape.any() or shape.sum() > .55*sky.sum():
        return None
    return shape


def detect(image, ridge, check=lambda: None, guide=None):
    """Return a native boolean silhouette above the ridge, or None.

    The optional temporal guide can only strengthen a local detection. It
    cannot stamp a tree into a frame where the camera or branches moved.
    """
    if ridge is None:
        return None
    field = _field(image, ridge)
    if field is None:
        return None
    grey, sky = field
    single = _silhouettes(grey, sky, check)
    if single is None and guide is None:
        return None
    if guide is not None:
        local = cv2.GaussianBlur(grey, (5, 5), .9)
        r = max(5, round(.012*min(grey.shape)))
        level = cv2.morphologyEx(local, cv2.MORPH_CLOSE, np.ones((2*r+1,)*2,'uint8'))
        persistent = guide & (local < level - .05*np.maximum(.23, level))
        single = persistent if single is None else single | persistent
    check()
    h, w = image.shape[:2]
    mask = cv2.resize(single.astype('f'), (w, h), interpolation=cv2.INTER_LINEAR) >= .42
    mask &= np.arange(h)[:, None] < ridge[None, :]
    if not np.any(mask & (np.arange(h)[:,None] < ridge[None,:] - max(5, .01*h))):
        return None
    for top in range(0,h,256):
        strip = np.isfinite(image[top:top+256])
        mask[top:top+256] &= strip if image.ndim == 2 else strip.all(axis=2)
    return mask if mask.any() else None
