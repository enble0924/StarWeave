"""White-balanced linear sensor RGB to linear sRGB (D65).

These matrices approximate a colorimetric observer. They are specific to the
SPCC response and white, not a replacement for individual filter measurements.
The model is a fit to smooth spectra and stellar continua, not narrow lines.
"""
from __future__ import annotations

import numpy as np

from . import spcc


# Column-vector convention. D65 XYZ is the sum of the three sRGB primaries.
# https://www.w3.org/TR/css-color-4/#color-conversion-code
_SRGB_TO_XYZ = np.array([[.41239080, .35758434, .18048079],
                         [.21263901, .71516868, .07219232],
                         [.01933082, .11919478, .95053215]])
_BRADFORD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367],
                      [.0389, -.0685, 1.0296]])
_UNSTABLE = '이 센서 응답으로는 안정적인 sRGB 변환을 구할 수 없습니다. 광대역 RGB 응답을 확인하세요.'


def _observer(nm):
    """CIE 1931 2° approximation, Wyman, Sloan & Shirley (2013), Eq. 4.
    https://jcgt.org/published/0002/02/01/
    """
    def lobe(center, left, right):
        distance = (nm - center) * np.where(nm < center, left, right)
        return np.exp(-.5 * distance**2)

    x = (.362 * lobe(442., .0624, .0374) + 1.056 * lobe(599.8, .0264, .0323)
         - .065 * lobe(501.1, .0490, .0382))
    y = .821 * lobe(568.8, .0213, .0247) + .286 * lobe(530.9, .0613, .0322)
    z = 1.217 * lobe(437., .0845, .0278) + .681 * lobe(459., .0385, .0725)
    xyz = np.column_stack((x, y, z))
    xyz[(nm < 360.) | (nm > 830.)] = 0.
    return xyz


def _planck(nm, kelvin):
    return (nm / 550.)**-5 / np.expm1(1.438776877e7 / (nm * kelvin))


def _weights(qe, white):
    """Match the SPCC white-normalized photon integrals to energy integrals."""
    nm = spcc._GRID
    ref = ((nm / 550.)**-2 if white == 'flat_fnu' else
           _planck(nm, 5772. if white == 'solar' else 6500.))
    step = np.full(len(nm), 2.)
    step[[0, -1]] *= .5
    camera = qe * (nm * step)[:, None]
    camera /= ref @ camera
    xyz = _observer(nm) * step[:, None]
    illuminant = ref @ xyz
    # Bradford chromatic adaptation from the selected SPCC neutral to D65.
    relative = illuminant / illuminant[1]
    ratios = (_BRADFORD @ _SRGB_TO_XYZ.sum(axis=1)) / (_BRADFORD @ relative)
    adaptation = np.linalg.solve(_BRADFORD, ratios[:, None] * _BRADFORD)
    target = xyz @ np.linalg.solve(_SRGB_TO_XYZ, adaptation).T / illuminant[1]
    return camera, target


def _validate(matrix):
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.max(np.abs(matrix)) > 4. or np.min(matrix.diagonal()) < .3
            or not np.allclose(matrix.sum(axis=1), 1., rtol=0., atol=1.e-5)
            or np.linalg.det(matrix) <= 0. or np.linalg.cond(matrix) > 8.):
        raise ValueError(_UNSTABLE)


def derive(profile, white):
    """Return serializable metadata. Apply the 3×3 matrix to column RGB."""
    if white not in spcc.whites():
        raise ValueError('백색 기준을 다시 선택하세요.')
    qe, info = spcc._response(profile)
    if info['approximate']:
        raise ValueError('sRGB 변환에는 실측 센서 응답 또는 사용자 CSV가 필요합니다.')
    nm = spcc._GRID
    # Ignore arbitrary per-band QE scales. Reject narrowband, swapped,
    # heavily IR-sensitive or nearly redundant passbands before fitting.
    q = qe / qe.sum(axis=0)
    centers = nm @ q
    if (np.any(-np.diff(centers) < 18.) or np.any(q.max(axis=0) > .065)
            or np.max(q[(nm < 360.) | (nm > 760.)].sum(axis=0)) > .15
            or np.linalg.cond(q) > 10.):
        raise ValueError(_UNSTABLE)
    camera, target = _weights(qe, white)
    # A set of smooth color bands spans both chromatic axes. Emphasize
    # stellar continua without allowing the brightest spectra to dominate.
    offset = nm - np.arange(420., 681., 10.)[:, None]
    bands = np.vstack([np.exp(-.5 * (offset / sigma)**2) for sigma in (24., 48.)])
    stars = _planck(nm, np.geomspace(2200., 35000., 36)[:, None])
    train = np.vstack((bands, stars))
    x, y = train @ camera, train @ target
    scale = np.maximum(x.max(axis=1), y.max(axis=1))[:, None]
    scale[len(bands):] /= 2.
    x, y = x / scale, y / scale
    # Fit corrections in R-G and B-G. This enforces M @ white = white
    # exactly. A small ridge term dampens excessive separation of noisy RGB.
    axes = np.array([[1., -1., 0.], [0., -1., 1.]])
    a = x @ axes.T
    delta = np.linalg.solve(a.T @ a + .03 * np.eye(2), a.T @ (y - x))
    matrix = np.eye(3) + delta.T @ axes
    _validate(matrix)
    # Measure errors on the normalized spectra. Using the larger of target
    # and camera peaks avoids dividing by a vanishing observer response at
    # the band edges. Undo the double weight of the stellar spectra.
    residual = x @ matrix.T - y
    star_error = float(np.sqrt(np.mean(residual[len(bands):]**2)) / 2.)
    band_error = float(np.sqrt(np.mean(residual[:len(bands)]**2)))
    if star_error > .08 or band_error > .30:
        raise ValueError(_UNSTABLE)
    diagnostics = dict(condition=float(np.linalg.cond(matrix)),
                       continuum_fit_rms=star_error, band_fit_rms=band_error)
    return dict(info, profile_id=profile, white=spcc.whites()[white], white_id=white,
                label='센서 RGB → 선형 sRGB · D65', output_space='linear sRGB',
                matrix=matrix.tolist(), observer='CIE 1931 2° (analytic approximation)',
                adaptation='Bradford', diagnostics=diagnostics)


def apply(image, matrix, strength, background):
    """Transform linear RGB about a scalar or RGB sky level without clipping HDR.

    Reduce the correction along its own direction if it would push a channel
    below the pixel's original negative floor. Signed noise and non-finite
    masks are retained, and no gamma curve is applied here.
    """
    matrix = np.asarray(matrix, dtype=float)
    _validate(matrix)
    pivot = np.asarray(background, dtype=float)
    strength = float(strength)
    if (pivot.shape not in ((), (3,)) or not np.isfinite(pivot).all()
            or not 0. <= strength <= 1.):
        raise ValueError('색 변환 강도와 배경 기준을 확인하세요.')
    output = np.array(image, dtype=np.float32, copy=True, order='C')
    if output.ndim < 1 or output.shape[-1] != 3:
        raise ValueError('RGB 3채널 데이터가 필요합니다.')
    if not strength:
        return output
    pivot = np.broadcast_to(pivot, (3,))
    offset = pivot[[0, 2]] - pivot[1]
    change = (matrix - np.eye(3))[:, [0, 2]] * strength
    flat = output.reshape(-1, 3)
    for start in range(0, len(flat), 131072):
        block = flat[start:start + 131072]
        # Float64 intermediates preserve small differences on a large bias.
        rgb = block.T.astype(float, order='C')
        with np.errstate(invalid='ignore', over='ignore'):
            rg = rgb[0] - rgb[1] - offset[0]
            bg = rgb[2] - rgb[1] - offset[1]
            mapped = np.empty_like(rgb)
            floor = np.minimum(0., np.minimum(np.minimum(rgb[0], rgb[1]), rgb[2]))
            risk = np.zeros(len(block), dtype=bool)
            valid = np.ones(len(block), dtype=bool)
            for c, (a, b) in enumerate(change):
                mapped[c] = rgb[c] + (a * rg + b * bg)
                risk |= mapped[c] < floor + .10 * (rgb[c] - floor)
                valid &= np.abs(mapped[c]) <= np.finfo(np.float32).max
            # Compress only the last 10% of available headroom. One factor
            # per pixel keeps all channels on the same RGB line segment.
            risk &= valid
            if risk.any():
                src = rgb[:, risk]
                delta = mapped[:, risk] - src
                room = src - floor[risk]
                limit = np.full_like(delta, 1. / .9)
                np.divide(room, -delta, out=limit, where=delta < -.9 * room)
                t = limit.min(axis=0)
                # For t=room/(-delta), asymptote to the floor as t→0 and
                # meet the linear part with unit slope at t=1/0.9.
                factor = t * (1. - .01 * t / (1. - .8 * t))
                mapped[:, risk] = np.maximum(src + delta * factor, floor[risk])
            if not valid.all():
                mapped[:, ~valid] = rgb[:, ~valid]
            block[:] = mapped.T
    return output
