"""Measure the native stellar images, then compare only like exposures.

Scores are a ranking within the current sequence, not a photometric calibration
or a probability. A warning may be useful even when the evidence is insufficient
to discard an exposure.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _luminance(samples):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim == 2:
        return samples
    if samples.shape[-1] == 1:
        return samples[..., 0]
    return samples @ np.array([.299, .587, .114])


def _shapes(image, stars, ridge):
    """Second moments of isolated stars in small, sky-subtracted native patches."""
    h, w = image.shape[:2]
    fwhm = _number(stars.fwhm)
    if fwhm is None or fwhm <= 0:
        return []
    # Detection may have binned broad stars. The catalogue reports widths in
    # original pixels, so a fixed 5-pixel aperture would hide a long trail.
    radius = int(np.clip(np.ceil(2.25*fwhm), 7, 32))
    xy = np.asarray(stars.xy, float).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 5:
        return []
    separation = cKDTree(xy).query(xy, k=2)[0][:, 1]
    inside = ((xy[:, 0] >= radius+.5) & (xy[:, 0] < w-radius-.5)
              & (xy[:, 1] >= radius+.5) & (xy[:, 1] < h-radius-.5))
    candidates = xy[inside & (separation > 1.35*radius)]
    yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
    shapes = []
    # The catalogue is brightness sorted. Limit both work and peak memory
    # independently of the pixel count; do not build a full luminance image.
    for x, y in candidates[:192]:
        ix, iy = round(x), round(y)
        if ridge is not None and iy+radius >= np.min(ridge[ix-radius:ix+radius+1]):
            continue
        patch = _luminance(image[iy-radius:iy+radius+1, ix-radius:ix+radius+1])
        if not np.isfinite(patch).all():
            continue
        dx, dy = xx+(ix-x), yy+(iy-y)
        r2 = dx*dx + dy*dy
        annulus = patch[(r2 >= (.77*radius)**2) & (r2 <= radius**2)]
        background = np.median(annulus)
        noise = 1.4826*np.median(np.abs(annulus-background))
        signal = patch-background
        peak = np.max(signal[r2 < max(2., (.45*fwhm)**2)])
        if peak <= max(6*noise, 0.):
            continue
        weight = np.maximum(signal-max(1.5*noise, .02*peak), 0.)
        # A compact circular window suppresses faint companions and background
        # gradients. Subtract its precision from the measured Gaussian moments.
        sigma = max(2., fwhm)
        weight *= np.exp(-.5*r2/sigma**2)
        weight[r2 > (.76*radius)**2] = 0.
        total = weight.sum()
        if total <= 0:
            continue
        weight /= total
        cx, cy = np.sum(weight*dx), np.sum(weight*dy)
        if np.hypot(cx, cy) > max(1., .3*fwhm):
            continue
        dx -= cx
        dy -= cy
        a, b, c = np.sum(weight*dx*dx), np.sum(weight*dy*dy), np.sum(weight*dx*dy)
        spread = np.hypot(a-b, 2*c)
        minor, major = .5*(a+b-spread), .5*(a+b+spread)
        if minor < .12 or major >= .9*sigma**2:
            continue
        ratio = np.sqrt((major/minor)*(sigma**2-minor)/(sigma**2-major))
        # arctan2 returns twice the major-axis angle, invariant under 180°.
        shapes.append((ratio, np.arctan2(2*c, a-b), peak/max(noise, 1e-12)))
    return shapes


def measure(data, stars, ridge=None) -> dict:
    """Return JSON-safe measurements. Missing evidence is represented by None."""
    h, w = data.shape[:2]
    step = max(1, (max(h, w)+383)//384)
    rows = np.arange(step//2, h, step)
    cols = np.arange(step//2, w, step)
    sample = _luminance(data[np.ix_(rows, cols)])
    valid = np.isfinite(sample)
    if ridge is not None:
        ridge = np.asarray(ridge, float)
        valid &= rows[:, None] < ridge[cols] - max(4, .025*h)
    sky = sample[valid]
    sky_median = float(np.median(sky)) if len(sky) else None
    metrics = dict(background=sky_median, elongation=None, shape_stars=0,
                   trail_coherence=None, stellar_snr=None)
    shapes = _shapes(data, stars, ridge)
    metrics["shape_stars"] = len(shapes)
    if len(shapes) >= 5:
        ratio, angle, snr = np.array(shapes).T
        metrics["elongation"] = float(max(1., np.median(ratio)))
        metrics["trail_coherence"] = float(abs(np.mean(np.exp(1j*angle))))
        metrics["stellar_snr"] = _number(np.median(snr))
    return metrics


def _relative(values, high=True):
    """Directional ratio and robust departure on a multiplicative scale."""
    valid = np.isfinite(values) & (values > 0)
    ratio = np.ones(len(values))
    if valid.sum() < 2:
        return ratio, np.zeros(len(values))
    logs = np.log(values[valid])
    center = np.median(logs)
    spread = max(.05, 1.4826*np.median(np.abs(logs-center)))
    distance = np.zeros(len(values))
    distance[valid] = (logs-center) * (1 if high else -1)
    ratio[valid] = np.exp(np.clip(distance[valid], -10, 10))
    return ratio, distance/spread


def assess(metrics: list[dict], reference: int | None = None) -> list[dict]:
    """Score a compatible sequence, never auto-discarding a forced reference.

    Ratios AND robust distances must both be large for exclusion. A naturally
    broad or elongated field therefore remains usable when the sequence agrees.
    Three frames or fewer yield warnings only. Bright sky alone can also mean
    changing twilight, so haze requires independent loss of detected stars.
    """
    n = len(metrics)
    if reference is not None and not 0 <= reference < n:
        raise ValueError("기준 사진 번호가 범위를 벗어났습니다.")
    if not n:
        return []

    def column(name):
        return np.array([_number(m.get(name)) for m in metrics], dtype=float)

    counts = column("stars")
    stars, z_stars = _relative(counts, high=False)
    widths, z_widths = _relative(column("fwhm"))
    noise = column("noise")
    noise_ratio, z_noise = _relative(noise)
    elongation = column("elongation")
    aspect, z_aspect = _relative(elongation)
    snr, z_snr = _relative(column("stellar_snr"), high=False)
    background = column("background")
    b = background[np.isfinite(background)]
    baseline = np.median(b) if b.size else 0.
    mad = 1.4826*np.median(abs(b-baseline)) if b.size else 0.
    noise_floor = np.median(noise[np.isfinite(noise)]) if np.isfinite(noise).any() else 0.
    sky_rise = (background-baseline)/max(mad, 3*noise_floor, abs(baseline)*.06, 1e-12)
    decisions = []
    suspects = []
    for i, frame in enumerate(metrics):
        reasons = []
        blurry = widths[i] > 1.35 and z_widths[i] > 3.
        shape_count = frame.get("shape_stars", frame.get("stars", 0)) or 0
        reliable_shape = shape_count >= 8 and np.isfinite(elongation).sum() >= 3
        coherence = _number(frame.get("trail_coherence"))
        trailed = (reliable_shape and elongation[i] > 1.55 and aspect[i] > 1.3
                   and z_aspect[i] > 3.)
        sparse = stars[i] > 1.6 and z_stars[i] > 3.
        noisy = noise_ratio[i] > 1.6 and z_noise[i] > 3.
        hazy = sparse and (sky_rise[i] > 3.5 or noisy or (snr[i] > 1.8 and z_snr[i] > 3.))
        if trailed:
            reasons.append("별 늘어짐" if coherence is None or coherence >= .55 else "별 모양 불균일")
        if blurry:
            reasons.append("별 크기 증가")
        if hazy:
            reasons.append("구름·옅은 안개 의심")
        elif sparse:
            reasons.append("검출된 별 감소")
        if noisy:
            reasons.append("배경 노이즈 증가")
        # The score is relative to the median frame. Avoid a cloud flag from
        # star-count saturation, missing shape estimates, or low counts alone.
        penalty = (46*np.log(widths[i]) + 26*np.log(stars[i])
                   + 17*np.log(noise_ratio[i]) + 39*np.log(aspect[i]))
        score = int(np.clip(round(90.-penalty), 0, 100))
        reject = ((trailed and aspect[i] > 1.55 and z_aspect[i] > 4.
                   and (coherence is None or coherence > .55 or aspect[i] > 2.))
                  or (blurry and widths[i] > 1.75 and z_widths[i] > 4.)
                  or (hazy and stars[i] > 2.25 and z_stars[i] > 4.))
        if reject and i == reference:
            reasons.append("지정한 기준 사진 유지")
        elif reject and n >= 4:
            suspects.append(i)
        decisions.append(dict(quality=score, warning=" · ".join(reasons), reject=False))
    # If many exposures disagree, there may be two valid groups. Keep all and
    # expose the warnings instead of arbitrarily selecting one population.
    if len(suspects) < n/2:
        for i in suspects:
            decisions[i]["reject"] = True
    return decisions
