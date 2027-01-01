"""Robust circular stellar point-spread functions from native linear samples."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .stellar import _candidates


@dataclass(frozen=True)
class Model:
    kernel: np.ndarray
    fwhm: float
    stars: np.ndarray
    info: dict


_MIN_STARS = 10
_LOG2 = np.log(2.)
_FAIL = '신뢰할 수 있는 별이 부족합니다. 하늘 영역을 확인하거나 별 폭을 수동으로 지정하세요.'


def _profile(r2, width, tail):
    # Parameterize Moffat by inverse beta, with a Gaussian limit at zero.
    u = 4*r2/width**2
    if tail == 0.:
        return np.exp(-_LOG2*u)
    return np.exp(-np.log1p(np.expm1(tail*_LOG2)*u)/tail)


def _make(width, tail, stars, **details):
    width = float(width)
    tail = float(tail) if tail >= .05 else 0.
    radius = min(15, max(3, int(np.ceil(width*(3.4 if tail else 1.9)))))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    profile = _profile(x*x+y*y, width, tail)
    kernel = (profile/profile.sum()).astype(np.float32)
    info = dict(matches=len(stars), method='Moffat' if tail else 'Gaussian',
                fwhm=width, beta=1./tail if tail else None, size=len(kernel),
                **details)
    return Model(kernel, width, stars, info)


def manual(fwhm) -> Model:
    """A normalized circular Gaussian of user-selected FWHM in pixels."""
    try:
        width = float(fwhm)
    except (ValueError, TypeError) as exc:
        raise ValueError('별 폭을 픽셀 단위로 입력하세요.') from exc
    if not 1. <= width <= 12.:
        raise ValueError('수동 별 폭은 1~12픽셀 사이로 지정하세요.')
    return _make(width, 0., np.empty((0, 2)), automatic=False)


_Y, _X = np.mgrid[-13:14, -13:14].reshape(2, -1)
_R2 = _X**2+_Y**2
_RING = (_R2 >= 10**2) & (_R2 <= 13**2)
_CORE = _R2 <= 3**2
_DISK = _R2 <= 8**2
_POS = np.column_stack((_X[_DISK], _Y[_DISK]))


def _patches(frame, sky, peaks, check, max_variance_ratio=2.15):
    """Filter connected features, close pairs, saturated cores and bad patches."""
    spacing = cKDTree(peaks).query(peaks, k=2)[0][:, 1]
    peaks = peaks[spacing > 13.]
    result = []
    for start in range(0, len(peaks), 96):
        check()
        xy = peaks[start:start+96]
        pos = xy[:, 1, None]+_Y, xy[:, 0, None]+_X
        pixels = frame[pos].astype(float)
        valid = np.isfinite(pixels).all(axis=(1, 2))
        if sky is not None:
            valid &= sky[pos].all(axis=1)
        if not valid.any():
            continue
        pixels, xy = pixels[valid], xy[valid]
        # The clipping level can differ by channel after linear calibration.
        # Flat cores are still recognizable without assuming 1.0 or 65535.
        levels = np.median(pixels[:, _RING], axis=1)
        core = pixels[:, _CORE] - levels[:, None]
        peak = core.max(axis=1)
        flat = (core >= .998*peak[:, None]).sum(axis=1)
        good = ((flat <= 3) | (peak <= 0.)).all(axis=1)
        lum = pixels.mean(axis=2)
        # Median slope of opposite samples is resistant to other stars in
        # the annulus and preserves the unfiltered shape of the stellar core.
        for axis in (_X, _Y):
            side = _RING & (axis > 6)
            slope = np.median((lum[:, side]-lum[:, ::-1][:, side])/(2*axis[side]), axis=1)
            lum -= slope[:, None]*axis
        background = np.median(lum[:, _RING], axis=1)
        lum -= background[:, None]
        signal = lum[:, _CORE].max(axis=1)
        noise = np.maximum(1e-30, 1.4826*np.median(abs(lum[:, _RING]), axis=1))
        good &= signal > 15*noise
        good &= lum[:, _RING].max(axis=1) < .18*signal + 5*noise
        weights = np.maximum(0., lum[:, _DISK]-2.*noise[:, None])
        mass = weights.sum(axis=1)
        good &= (mass > 2.*signal) & (mass < 115.*signal)
        weights /= np.maximum(1e-30, mass[:, None])
        centroid = weights @ _POS
        offset = _POS - centroid[:, None]
        cov = offset.transpose(0, 2, 1) @ (weights[..., None]*offset)
        var = np.linalg.eigvalsh(cov)
        good &= (var[:, 0] > .22) & (var[:, 1] < max_variance_ratio*var[:, 0])
        good &= np.linalg.norm(centroid, axis=1) < 1.5
        if good.any():
            shape = np.sqrt(np.maximum(var.mean(axis=1), 0.))*2.355
            snr = signal[good]/noise[good]
            result.append(np.column_stack((xy[good], centroid[good], shape[good], snr,
                                           lum[good][:, _DISK]/signal[good, None])))
    if not result:
        raise ValueError(_FAIL)
    return np.vstack(result)


def _fit(row):
    """Fit one native star, jointly solving for center, wings, flux and sky."""
    x, y, dx, dy, initial, snr = row[:6]
    observed = row[6:]

    def residual(params):
        u, v, width, tail, peak, base = params
        r2 = (_POS[:, 0]-u)**2+(_POS[:, 1]-v)**2
        return base+peak*_profile(r2, width, tail)-observed

    def jacobian(params):
        # Analytic derivatives avoid six extra profile evaluations per step.
        u, v, width, tail, peak, _ = params
        tx, ty = _POS[:, 0]-u, _POS[:, 1]-v
        radial = 4.*(tx*tx+ty*ty)/width**2
        slope = np.expm1(_LOG2*tail)
        z = slope*radial
        log = np.log1p(z)
        profile = np.exp(-log/tail)
        common = peak*profile/(tail*(1.+z))
        shift = 8.*slope/width**2*common
        wing = common*((1.+z)*log/tail-radial*(1.+slope)*_LOG2)
        return np.column_stack((shift*tx, shift*ty, 2.*z/width*common, wing, profile,
                                np.ones_like(profile)))

    start = [dx, dy, np.clip(initial, 1.2, 9.), .2, 1., 0.]
    result = least_squares(residual, start, jac=jacobian, loss='soft_l1', f_scale=max(.016, 1./snr),
                           bounds=([-2., -2., .85, .0001, .65, -.20],
                                   [2., 2., 12., .66, 2., .20]),
                           max_nfev=24, ftol=2e-5, xtol=2e-5)
    u, v, width, tail, peak, base = result.x
    # Unlike the robust objective, this untrimmed score sees asymmetric wings,
    # unresolved companions and one-channel clipping at the center.
    r2 = (_POS[:, 0]-u)**2+(_POS[:, 1]-v)**2
    core = r2 < max(2.5, width)**2
    rms = np.sqrt(np.mean(result.fun[core]**2))/peak
    if (not result.success or rms > .095 or np.max(abs(result.fun))/peak > .30
            or not 1.15 < width < 10.5 or abs(base) > .14):
        return None
    return x+u, y+v, width, tail, rms


def estimate(image, sky=None, check=lambda: None) -> Model:
    """Measure a single shift-invariant PSF using isolated unsaturated stars.

    Coordinates refer to original zero-based pixel centers. A model is refused
    if too few sources agree, or if one width cannot describe the field.
    """
    check()
    frame = np.asarray(image)
    if frame.ndim == 2:
        frame = frame[..., None]
    if frame.ndim != 3 or frame.shape[2] not in (1, 3) or min(frame.shape[:2]) < 32:
        raise ValueError('별 폭 측정에는 32픽셀 이상의 흑백 또는 RGB 영상이 필요합니다.')
    h, w = frame.shape[:2]
    if sky is not None:
        sky = np.asarray(sky, bool)
        if sky.shape != (h, w):
            raise ValueError('하늘 마스크와 사진의 크기가 다릅니다.')
    # A monochrome broadcast is a view. Only individual detection tiles
    # and at most 96 small color patches are materialized at once.
    peaks = _candidates(np.broadcast_to(frame, (h, w, 3)), sky, check)
    if len(peaks) < _MIN_STARS:
        raise ValueError(_FAIL)
    patches = _patches(frame, sky, peaks, check)
    # Round-robin by S/N within tiles to avoid giving a rich star cluster
    # control of the entire image. Bound the number of nonlinear fits.
    cell = (patches[:, 0]*6/w).astype(int)+6*(patches[:, 1]*5/h).astype(int)
    ranks = np.empty(len(cell), int)
    for i in np.unique(cell):
        ids = np.flatnonzero(cell == i)
        ranks[ids[np.argsort(-patches[ids, 5])]] = np.arange(len(ids))
    rows = []
    for i, idx in enumerate(np.lexsort((-patches[:, 5], ranks))[:320]):
        # In aberrated fields, the brightest stars can have distorted wings.
        # Search deeper for round stars without relaxing the shape criteria.
        if i >= 140 and len(rows) >= 24:
            break
        if i % 8 == 0:
            check()
        fit = _fit(patches[idx])
        if fit is not None:
            rows.append(fit)
    if len(rows) < _MIN_STARS:
        raise ValueError(_FAIL)
    sample = np.asarray(rows)
    width = np.median(sample[:, 2])
    spread = 1.4826*np.median(abs(sample[:, 2]-width))
    if spread > .25*width:
        raise ValueError('별 폭의 편차가 커서 하나의 PSF로 보정하기 어렵습니다. 별 폭을 수동으로 지정하세요.')
    selected = sample[abs(sample[:, 2]-width) <= max(.10*width, 2.8*spread)]
    if len(selected) < _MIN_STARS:
        raise ValueError(_FAIL)
    width, tail, error = np.median(selected[:, 2:], axis=0)
    if not 1.4 <= width <= 9.:
        raise ValueError('측정한 별 폭이 자동 범위 1.4~9픽셀을 벗어납니다. 수동 설정을 사용하세요.')
    stars = selected[:, :2].copy()
    coverage = np.ptp(stars, axis=0)/[w, h]
    if coverage.min() < .12:
        raise ValueError('별이 한곳에 몰려 있습니다. 넓은 하늘 영역을 선택하거나 별 폭을 지정하세요.')
    check()
    return _make(width, tail, stars, automatic=True, candidates=len(peaks), fitted=len(rows),
                 width_mad_px=float(spread), profile_rms=float(error), coverage=coverage.tolist())
