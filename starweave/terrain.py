"""Find a sustained sky-to-land transition for fixed-camera nightscapes."""
import cv2
import numpy as np
from scipy import ndimage as ndi

from .bg_mask import _bridge_glare, _native_edge, _trace
from .display import downsample


def horizon(image, mode='auto'):
    """Return one y per original column, or None if no reliable silhouette.

    Score the first sustained skyline visible from the sky. A narrow dark
    foreground alone may have a much stronger edge than a distant mountain.
    The mask is measured on each exposure before stellar registration.
    """
    if mode == 'sky':
        return None
    h, w = image.shape[:2]
    small = downsample(image, 960)
    if small.ndim == 3:
        small = small.mean(axis=2)
    sh, sw = small.shape
    valid = np.isfinite(small)
    if min(sh, sw) < 32 or valid.mean() < .25:
        return None
    low, median, high = np.percentile(small[valid], [5, 50, 95])
    span = max(float(high-low), abs(float(median))*.02, 1.e-25)
    field = np.where(valid, small, median).astype('f')
    sm = ndi.gaussian_filter(ndi.median_filter(field, (3, 5)), (.72, 1.2))
    valid = cv2.erode(valid.astype('uint8'), np.ones((5, 5), 'uint8')).astype(bool)
    step = max(2, round(.0075*sh))
    ys = np.arange(max(6*step, int(.07*sh)), sh-2*step)
    xs = np.arange(sw)
    above, below = sm[ys-step], sm[ys+step]
    far = sm[ys-5*step]
    mid = sm[ys+2*step]
    deep = sm[np.minimum(sh-1, ys+5*step)]
    level = np.maximum(np.abs(above), np.float32(.43*span))
    drop = (above-below)/level
    edge = (sm[ys-1]-sm[ys+1])/level
    sustain = (above-mid)/level
    wide = (far-deep)/level
    # Cap each edge score so a nearer black ridge cannot win by contrast
    # alone. Demand both a sharp drop and darker land at wider baselines.
    confidence = .5*(np.clip(drop/.19, 0., 1.) + np.clip(edge/.09, 0., 1.))
    confidence *= np.clip(.42+sustain/.27, 0., 1.)
    confidence *= np.clip(.8+np.maximum(wide, (far-mid)/level)/.42, 0., 1.)
    confidence *= np.clip(1.1+(far-below)/(.21*level), 0., 1.)
    confidence *= np.clip(1.+(above-deep)/(.37*level), .58, 1.)
    confidence *= valid[ys-step] & valid[ys+2*step-1]
    support = cv2.blur(confidence, (5, 1))
    preceding = np.maximum(0, np.arange(ys.size)-2*step)
    score = support - .85*np.maximum.accumulate(support, axis=0)[preceding]
    # Cloud rims often return to their original sky level on the far side.
    score -= .48*np.clip(((below-far)/level+.12)/.12, 0., 1.)
    score += .28*np.clip(edge, -.12, .5) + .16*np.clip(drop, -.12, .6)
    excess = (above-far)/level
    score -= np.clip(excess-.4-.5*drop, 0., .6)
    score -= .65*np.clip(-excess-.20, 0., .9)
    # Suppress broad, peaked glare but keep steep silhouettes against a
    # bright horizon. The global path can bridge short unsupported spans.
    peak = ndi.maximum_filter1d(sm, size=4*step+1, axis=0)[ys-2*step]
    lamp = (peak > far+.70*level) & (peak > above+.17*level)
    lamp |= (excess > .26) & (edge < excess*.48) & (below > .38*far)
    score[lamp] = 0.
    np.maximum(score, 0., out=score)
    automatic = mode == 'auto'
    for attempt in range(2):
        idx = _trace(score)
        at = (idx, xs)
        ridge = ys[idx]
        good = (drop[at] > (.11 if automatic else .07)) & (confidence[at] > .32)
        if good.mean() < (.56 if automatic else .37):
            return None
        wider = (sm[np.maximum(0, ridge-9*step), xs]-sm[np.minimum(sh-1, ridge+9*step), xs])/level[at]
        if attempt or np.median(wider) > .02:
            break
        # A frame-wide dark cloud can mask an otherwise reliable skyline.
        # Retrace with sustained contrast emphasized on both sides, then
        # require the same support and falloff checks as for the first pass.
        support *= np.clip(.25+wide/.23, .12, 1.)
        score = support - .85*np.maximum.accumulate(support, axis=0)[preceding]
        score[lamp] = 0.
    steep = edge[at]/np.maximum(drop[at], .02)
    if (np.median(wider[good]) < (.055 if automatic else .02)
            or np.median(steep[good]) < min(.33, .95/step)):
        return None
    if automatic:
        high_sky = sm[np.maximum(0, ridge-24*step), xs]
        ground = sm[np.minimum(sh-1, ridge+24*step), xs]
        delta = np.maximum(above[at]-below[at], .08*level[at])
        if (np.median(((high_sky-ground)/level[at])[good]) < .03
                or np.median(((above[at]-high_sky)/delta)[good]) > .91
                or np.median(((ground-below[at])/delta)[good]) > .80):
            return None
    # A blank registration border can resemble a dark foreground. A real
    # black silhouette should have a nontrivial outline in that case.
    lower = (np.arange(sh)[:, None] > ridge+2*step) & valid
    if not lower.any():
        return None
    if np.max(abs(sm[lower])) < span*1e-4:
        trend = np.polyval(np.polyfit(xs[good], ridge[good], 1), xs[good])
        if np.median(abs(ridge[good]-trend)) < max(2, .008*sh):
            return None

    # Refine along the local slope, then use the full-resolution edge
    # ribbon shared with the extraction editor for subpixel localization.
    offsets = np.arange(-step, step+1)[:, None]
    rows = np.clip(ridge+offsets, 1, sh-2)
    gradient = (sm[rows-1, xs]-sm[rows+1, xs])/np.maximum(sm[rows-1, xs], .38*level[at])
    local = rows[(gradient-.035*(offsets/step)**2).argmax(axis=0), xs]
    local = ndi.median_filter(local, size=3)
    bridge = _bridge_glare(sm, local, step, span)
    trusted = (below[at] < .50*far[at]) & (peak[at] > far[at]+.62*level[at])
    weight = ndi.gaussian_filter1d(ndi.maximum_filter1d(trusted, size=step*2+1).astype(float), 1.)
    ridge = ndi.gaussian_filter1d(bridge + weight*(local-bridge), 1.6)
    ridge = np.interp((np.arange(w)+.5)*sw/w-.5, xs, (ridge+.5)*h/sh-.5)
    return _native_edge(image, ridge, h/sh)


def sky_mask(shape, ridge):
    if ridge is None:
        return None
    h, w = shape[:2]
    return np.arange(h)[:, None] < ridge[None, :] - max(6, h*.012)


def mix_foreground(accumulated, reference, ridge, y0):
    """Pin the transition to one real exposure, never warp the ground."""
    if ridge is None:
        return
    h = reference.shape[0]
    rows = np.arange(y0, y0+len(accumulated))
    margin = max(4., h*.005)
    t = np.clip((ridge[None, :] - rows[:, None] - margin) / (margin*2), 0., 1.)
    t = (t*t*(3.-2.*t)).astype(np.float32)
    if np.all(t == 1):
        return
    original = reference[y0:y0+len(rows)]
    if accumulated.ndim == 3:
        t = t[..., None]
    np.copyto(accumulated, original, where=(t == 0))
    blend = (t > 0) & (t < 1) & np.isfinite(original)
    np.copyto(accumulated, original + t * (accumulated - original), where=blend)
