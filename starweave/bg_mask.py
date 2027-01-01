"""Column-wise sky boundaries for additive background estimation."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from .display import downsample


def _manual(shape, points):
    h, w = shape
    try:
        p = np.asarray(points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError('능선 점은 가로와 세로 위치 두 값으로 입력하세요.') from exc
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
        raise ValueError('능선 위에 가로 위치가 다른 점을 두 개 이상 지정하세요.')
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError('능선 점의 위치는 0에서 1 사이여야 합니다.')
    x, y = p[np.argsort(p[:, 0])].T
    if np.any(np.diff(x) < 1e-9):
        raise ValueError('능선 점의 가로 위치가 겹칩니다. 점을 옮기거나 삭제하세요.')
    # Piecewise monotone cubics never overshoot a marked summit or trough.
    # At unmarked ends keep the closest height instead of extending a slope.
    cols = np.clip(np.linspace(0., 1., w), x[0], x[-1])
    return np.clip(PchipInterpolator(x, y)(cols), 0., 1.) * (h-1)


def _trace(score):
    """Most consistent path across the frame, with a cost for vertical jumps."""
    h, w = score.shape
    offsets = np.arange(-4, 5)
    penalty = (.10 * np.abs(offsets) + .018 * offsets**2)[:, None]
    prev = np.zeros((w, h), np.int8)
    cost = -score[:, 0]
    idx = np.arange(h)
    for x in range(1, w):
        options = np.lib.stride_tricks.sliding_window_view(
            np.pad(cost, 4, constant_values=np.inf), 9).T + penalty
        choice = options.argmin(axis=0)
        prev[x] = offsets[choice]
        cost = options[choice, idx] - score[:, x]
    path = np.empty(w, int)
    path[-1] = cost.argmin()
    for x in range(w-1, 0, -1):
        path[x-1] = path[x] + prev[x, path[x]]
    return path


def _bridge_glare(sm, ridge, step, span):
    """Bridge a short occlusion from uncontaminated skyline slopes on each side."""
    h, w = sm.shape
    xs = np.arange(w)
    rows = np.clip(ridge[None, :] + np.arange(-5*step, 3*step+1)[:, None], 0, h-1)
    peak = sm[rows, xs].max(axis=0)
    sky = sm[np.maximum(0, ridge-9*step), xs]
    glare = peak > sky + .62*np.maximum(abs(sky), .45*span)
    # A genuine horizon can be much brighter than the zenith. Keep it if
    # the peak ends in a steep edge as opposed to a rounded lamp halo.
    edge = sm[np.maximum(0, ridge-1), xs] - sm[np.minimum(h-1, ridge+1), xs]
    glare &= edge < .30*np.maximum(abs(peak), .45*span)
    glare = ndi.binary_closing(glare, np.ones(step+1, bool))
    glare = ndi.binary_dilation(glare, iterations=step)
    result = ridge.astype(float)
    baseline = ndi.gaussian_filter1d(result, 1.2)
    for start, end in np.flatnonzero(np.diff(np.r_[False, glare, False])).reshape(-1, 2):
        n = max(4, 2*step)
        if start < n+1 or end >= w-n or end-start > .16*w:
            continue
        left, right = start-1, end
        slopes = [(baseline[left]-baseline[left-n])/n, (baseline[right+n]-baseline[right])/n]
        model = CubicHermiteSpline([left, right], baseline[[left, right]], np.clip(slopes, -.8, .8))
        bridge = model(xs[start:end])
        result[start:end] = np.clip(bridge, min(result[left], result[right])-2*step,
                                    max(result[left], result[right])+2*step)
    return result


def _candidate(sm, valid, span, forced):
    h, w = sm.shape
    step = max(2, round(h*.007))
    ys = np.arange(max(5*step, round(.06*h)), h-step)
    xs = np.arange(w)
    above, below = sm[ys-step], sm[ys+step]
    distant = sm[ys-5*step]
    deep = sm[np.minimum(ys+5*step, h-1)]
    level = np.maximum(abs(above), np.float32(.45*span))
    drop = (above-below) / level
    edge = (sm[ys-1]-sm[ys+1]) / level
    persistent = (above-deep) / level
    coherent = (distant-deep) / level
    # Cap contrast so a lamp or dark foreground tree cannot outrank a real,
    # less prominent skyline several ridges farther away.
    sustained = np.maximum(persistent, (above-sm[np.minimum(ys+2*step, h-1)])/level)
    evidence = (np.clip(drop/.16, 0., 1.)*.56 + np.clip(edge/.09, 0., 1.)*.44)
    evidence *= np.clip(.45 + sustained/.36, 0., 1.)
    evidence *= np.clip(.75 + (sustained + (distant-above)/level)/.60, 0., 1.)
    evidence *= valid[ys+step] & valid[ys-step] & valid[np.minimum(ys+4*step, h-1)]
    evidence = cv2.blur(evidence, (5, 1))
    # Penalize a second step behind a sustained first one. Otherwise different
    # columns can hop between the far mountain and a darker nearby shoreline.
    preceding = np.maximum.accumulate(evidence, axis=0)
    score = evidence - .92 * preceding[np.maximum(0, np.arange(len(ys))-2*step)]
    score += .20 * np.clip(edge, -.1, .5)
    # A bright lamp has both an upward and a downward edge a few rows
    # apart. Mask the downward edge before tracing through the occlusion.
    prior_peak = ndi.maximum_filter1d(sm, size=4*step+1, axis=0)[ys-2*step]
    high_sky = sm[np.maximum(0, ys-8*step)]
    lamp = (prior_peak > high_sky + .65*level) & (prior_peak > above+.05*level)
    score[lamp] = np.minimum(0., score[lamp])
    score -= 1.6*np.clip((above-distant)/level - .28, 0., .7)
    score -= .6*np.clip((distant-above)/level - .2, 0., 1.)
    score[-1] = np.maximum(score[-1], .06)
    path = _trace(score)
    at = (path, xs)
    ridge = ys[path]
    use = ((drop[at] > (.06 if forced else .11)) &
           (persistent[at] > (.04 if forced else .09)) &
           (coherent[at] > (.02 if forced else .055)) & (evidence[at] > .22))
    cover = use.mean()
    if cover < (.35 if forced else .51):
        return None
    # The sky is on the same side over most of the frame. A bright cloud or
    # nebula loses contrast once both flanks are sampled beyond its core.
    ys_far = np.maximum(0, ridge-9*step)
    ys_deep = np.minimum(h-1, ridge+9*step)
    wide = (sm[ys_far, xs] - sm[ys_deep, xs]) / level[at]
    sharp = edge[at]/np.maximum(drop[at], .02)
    if (np.median(wide[use]) < (.025 if forced else .075) or
            np.median(sharp[use]) < min(.39, 1.15/step)):
        return None
    far_above = sm[np.maximum(0, ridge-25*step), xs]
    far_below = sm[np.minimum(h-1, ridge+25*step), xs]
    if not forced:
        if np.median(((far_above-far_below) / level[at])[use]) < .04:
            return None
        # A cloud rim can produce two convincing but opposite paths. Reject
        # the one whose contrast largely reverses across either flank.
        strength = np.maximum(above[at]-below[at], .04*level[at])
        if (np.median(((above[at]-far_above)/strength)[use]) > .78 or
                np.median(((far_below-below[at])/strength)[use]) > .72):
            return None
    # A nonzero pedestal in an unused registration border can look like
    # terrain. Its supposed foreground still has no spatial structure.
    lower = (np.arange(h)[:, None] > ridge+2*step) & valid
    if not lower.any():
        return None
    if np.ptp(sm[lower]) < span * 1e-4:
        # A pure silhouette may also have constant intensity. Require a
        # genuinely curved outline, not a straight or rotated crop edge.
        trend = np.polyval(np.polyfit(xs[use], ridge[use], 1), xs[use])
        if np.median(abs(ridge[use]-trend)) < max(2, .008*h):
            return None
    # Remove isolated false peaks without averaging across a long slope.
    offsets = np.arange(-step, step+1)[:, None]
    rows = np.clip(ridge + offsets, 1, h-2)
    gradient = (sm[rows-1, xs] - sm[rows+1, xs]) / level[at]
    local = rows[(gradient - .025*(offsets/step)**2).argmax(axis=0), xs]
    ridge = _bridge_glare(sm, ndi.median_filter(local, size=3), step, span)
    ridge = ndi.gaussian_filter1d(ridge, 1.6)
    return ridge, float(cover * np.median(evidence[at][use]))


def _native_edge(image, ridge, ratio):
    """Localize the strongest supported transition in a narrow native ribbon.

    Flatten the coarse path first so neighbouring columns on steep slopes
    reinforce the same edge. Work on first differences between adjacent native
    pixels, whose coordinates are half-integers. Only automatic curves move.
    """
    if ratio < 1.25:
        return ridge
    h, w = image.shape[:2]
    limit = min(14, max(3, int(np.ceil(1.7*ratio))))
    radius = limit + 6
    x = np.arange(w)
    center = np.rint(ridge).astype(int)
    rows = center + np.arange(-radius, radius+1)[:, None]
    strip = image[np.clip(rows, 0, h-1), x].astype(np.float32, copy=False)
    if strip.ndim == 3:
        strip = strip.mean(axis=2)
    usable = (np.isfinite(strip).all(axis=0) & (rows[0] >= 0) & (rows[-1] < h))
    strip = np.where(usable, strip, 0.)
    high = np.median(strip[:5], axis=0)
    low = np.median(strip[-5:], axis=0)
    contrast = high-low
    scale = np.maximum(np.maximum(abs(high), abs(low)), 1e-25)
    usable &= contrast > .10*scale
    # Interpolate the signed finite differences onto the common subpixel path.
    # Normalizing by local contrast prevents a bright edge pulling on its peers.
    delta = strip[:-1] - strip[1:]
    delta /= np.maximum(contrast, .1*scale)
    delta[:, ~usable] = 0.
    fraction = (ridge-center + .5).astype(np.float32)
    gradient = delta[:-1]*(1.-fraction) + delta[1:]*fraction
    gradient = ndi.gaussian_filter(np.clip(gradient, -.55, .55), (.86, 1.35))
    offsets = np.arange(-limit, limit+1)[:, None]
    indices = offsets + radius-1
    score = gradient[indices[:, 0]] - .035*(offsets/limit)**2
    at = score.argmax(axis=0)
    i = at + radius-1-limit
    left, peak, right = gradient[i-1, x], gradient[i, x], gradient[i+1, x]
    fine = .5*(right-left)/np.maximum(2*peak-left-right, 1e-7)
    shift = at - limit + np.clip(fine, -.5, .5)
    # Faint or broad profiles get little weight. Smooth and bound shifts so
    # independent hot pixels or tree gaps cannot produce a striped transition.
    weight = np.clip((peak-.07)/.11, 0., 1.) * usable
    weight *= np.clip((contrast/scale-.10)/.18, 0., 1.)
    weight *= np.clip((limit+.5-abs(shift))/(.35*limit), 0., 1.)
    shift = ndi.median_filter(shift, size=5)
    correction = ndi.gaussian_filter1d(weight*shift, 2.)
    # Suppress unusually large jumps near ambiguous tree or building edges.
    broad = ndi.gaussian_filter1d(correction, 5.)
    correction = broad + 1.6*np.tanh((correction-broad)/1.6)
    return np.clip(ndi.gaussian_filter1d(ridge+correction, .65), 0., h-1.)


def _automatic(image, mode):
    h, w = image.shape[:2]
    small = downsample(image, 1080)
    if small.ndim == 3:
        small = small.mean(axis=2)
    sh, sw = small.shape
    valid = np.isfinite(small) & (small != 0)
    if min(sh, sw) < 48 or valid.mean() < .15:
        return None, False
    low, median, high = np.percentile(small[valid], [5, 50, 95])
    span = max(high-low, abs(median)*.02, 1e-30)
    field = np.where(valid, small, median).astype(np.float32)
    sm = ndi.gaussian_filter(ndi.median_filter(field, (3, 5)), (.70, 1.25))
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    forced = mode != 'auto'
    best, inverted = None, False
    for flip in ([False, True] if not forced else [mode == 'inverted']):
        direction = -1 if flip else 1
        found = _candidate(sm[::direction], valid[::direction], span, forced)
        if found is not None and (best is None or found[1] > best[1]):
            best, inverted = found, flip
    if best is None:
        return None, False
    ridge = np.interp((np.arange(w)+.5)*sw/w-.5, np.arange(sw), (best[0]+.5)*h/sh-.5)
    ridge = _native_edge(image[::-1] if inverted else image, ridge, h/sh)
    return (h-1-ridge if inverted else ridge), inverted


def find_boundary(image, mode='auto', points=()):
    """Return original display y per x and whether the ground lies above it.

    User points are normalized display coordinates. They override automatic
    detection and assume sky above unless inverted mode was selected.
    """
    if mode not in ('auto', 'sky', 'landscape', 'inverted'):
        raise ValueError('하늘 영역 선택 방식을 확인하세요.')
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 2:
        raise ValueError('능선을 찾을 영상의 크기를 확인하세요.')
    if points is not None and len(points):
        return _manual(image.shape[:2], points), mode == 'inverted'
    if mode == 'sky':
        return None, False
    result = _automatic(image, mode)
    if result[0] is None and mode in ('landscape', 'inverted'):
        raise ValueError('뚜렷한 능선을 찾지 못했습니다. 능선 위에 점을 찍거나 하늘 전체를 선택하세요.')
    return result


def find_ridge(image, mode='auto', points=()):
    """Return the standard sky-above ridge. Use find_boundary for orientation."""
    ridge, inverted = find_boundary(image, mode, points)
    return None if inverted and mode == 'auto' else ridge
