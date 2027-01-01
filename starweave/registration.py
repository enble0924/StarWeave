"""Star centroids and image-to-reference transforms in original pixel coordinates."""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class StarField:
    xy: np.ndarray
    flux: np.ndarray
    fwhm: float


@dataclass(frozen=True)
class Alignment:
    matrix: np.ndarray
    matches: int
    rms: float
    reference_xy: np.ndarray
    moving_xy: np.ndarray


_MIN_STARS = 8
_RADIUS = 6
_Y, _X = np.mgrid[-_RADIUS:_RADIUS + 1, -_RADIUS:_RADIUS + 1].reshape(2, -1)
_R2 = _X**2 + _Y**2
_RING = _R2 >= 25


def _measure(lum, y, x):
    """Estimate subpixel centroids on the original signal, not the detection filter."""
    patch = lum[y[:, None] + _Y, x[:, None] + _X].astype(float)
    edge = patch[:, _RING]
    pedestal = np.median(edge, axis=1)
    noise = 1.4826 * np.median(np.abs(edge - pedestal[:, None]), axis=1)
    excess = patch - pedestal[:, None]
    peak = np.max(excess[:, _R2 <= 2], axis=1)
    # Suppress one-pixel impulses and extended features. The faint wings of a
    # nearby companion should have little influence on this star's position.
    signal = np.maximum(excess - noise[:, None], 0.) * (_R2 <= 25)
    flux = signal.sum(axis=1)
    keep = (peak > 4 * noise) & (flux > 2.45 * peak) & (flux < 52 * peak)
    if not np.any(keep):
        return None
    signal = signal[keep]
    flux = flux[keep]
    x, y = x[keep], y[keep]
    dx = dy = np.zeros(len(x))
    for _ in range(3):
        r2 = (_X - dx[:, None])**2 + (_Y - dy[:, None])**2
        weighted = signal * np.exp(-r2 / 8.)
        weighted /= np.maximum(weighted.sum(axis=1, keepdims=True), 1e-30)
        dx = np.sum(weighted * _X, axis=1)
        dy = np.sum(weighted * _Y, axis=1)
    xx = np.sum(weighted * _X**2, axis=1) - dx**2
    yy = np.sum(weighted * _Y**2, axis=1) - dy**2
    xy = np.sum(weighted * (_X * _Y), axis=1) - dx * dy
    variance = (xx + yy) * .5
    ellipticity = np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-15)
    keep = (variance > .30) & (variance < 2.9) & (ellipticity < .60)
    keep &= dx**2 + dy**2 < 2.25
    # Unweight the second moment of a Gaussian PSF measured with sigma=2 px.
    v = variance[keep]
    fwhm = 2.35482 * np.sqrt(v / (1 - v / 4.))
    return np.column_stack(((x + dx)[keep], (y + dy)[keep], flux[keep], fwhm))


def _psf_precision(signal, x, y, sigma):
    """Estimate a shared elliptical aperture from several bright, broad stars."""
    if sigma < 2.4 or len(signal) < _MIN_STARS:
        return np.eye(2) / sigma**2
    # Undo the circular weighting in the principal axes of the median PSF.
    # Bounded axes prevent a bright extended source dictating the aperture.
    weights = np.maximum(0., signal[:40]) * np.exp(-.5 / sigma**2 * (x*x + y*y))
    weights /= np.maximum(1e-30, weights.sum(axis=1, keepdims=True))
    points = np.column_stack((x, y))
    offsets = points - (weights @ points)[:, None, :]
    moments = offsets.transpose(0, 2, 1) @ (offsets * weights[:, :, None])
    variances, axes = np.linalg.eigh(np.median(moments, axis=0))
    corrected = variances / np.maximum(1. - variances / sigma**2, .3)
    widths = np.sqrt(np.clip(corrected, .25*sigma**2, 2.25*sigma**2))
    return axes @ np.diag(1. / widths**2) @ axes.T


def _refine_centroids(frame, sky, field):
    """Refit just the retained stars on their original, unbinned samples.

    The thresholded, fixed aperture used for detection pulls a centroid
    towards the nearest integer pixel. Use signed intensities, a moving
    Gaussian weight and a robust local sky plane for the final positions.
    """
    xy = field.xy.copy()
    sigma = float(np.clip(field.fwhm / 2.1, 1., 6.))
    radius = int(np.clip(np.ceil(4.5 * sigma), 6, 21))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1].reshape(2, -1)
    edge = x*x + y*y >= (.85 * radius)**2
    centers = np.rint(xy).astype(int)
    safe = ((centers >= radius) & (centers < np.array(frame.shape[1::-1]) - radius)).all(axis=1)
    indices = np.flatnonzero(safe)
    aperture = None
    for start in range(0, len(indices), 128):
        ids = indices[start:start+128]
        ix, iy = centers[ids].T
        coords = iy[:, None] + y, ix[:, None] + x
        pixels = frame[coords]
        if pixels.ndim == 3 and pixels.shape[-1] == 3:
            pixels = cv2.cvtColor(pixels.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)
        pixels = pixels.reshape(len(ids), -1).astype(float)
        valid = np.isfinite(pixels).all(axis=1)
        if sky is not None:
            valid &= np.asarray(sky[coords], bool).all(axis=1)
        if not valid.any():
            continue
        ids, pixels = ids[valid], pixels[valid]
        # Opposite edges cancel a symmetric stellar halo. Medians resist
        # neighbours and cosmic rays in the background annulus.
        def slope(axis):
            pos = edge & (axis > radius / 2)
            return np.median((pixels[:, pos] - pixels[:, ::-1][:, pos]) / (2*axis[pos]), axis=1)

        signal = pixels - slope(x)[:, None]*x - slope(y)[:, None]*y
        signal -= np.median(signal[:, edge], axis=1, keepdims=True)
        if aperture is None:
            aperture = _psf_precision(signal, x, y, sigma)
        dx, dy = (xy[ids] - centers[ids]).T
        for _ in range(6):
            tx, ty = x - dx[:, None], y - dy[:, None]
            r2 = aperture[0, 0]*tx**2 + 2*aperture[0, 1]*tx*ty + aperture[1, 1]*ty**2
            weights = signal * np.exp(-.5 * r2)
            total = weights.sum(axis=1)
            scale = np.divide(1.6, total, out=np.zeros_like(total), where=total > 0)
            dx += np.clip((weights * tx).sum(axis=1)*scale, -.5, .5)
            dy += np.clip((weights * ty).sum(axis=1)*scale, -.5, .5)
        refined = centers[ids] + np.column_stack((dx, dy))
        # A large jump usually means the aperture also contains a companion.
        good = (total > 0) & (np.linalg.norm(refined - xy[ids], axis=1) < .6*sigma)
        xy[ids[good]] = refined[good]
    return StarField(xy, field.flux, field.fwhm)


def detect(image: np.ndarray, sky: np.ndarray | None = None) -> StarField:
    """Detect stars on native pixels, with a broader PSF pass for trailed fields.

    Binning affects the detection catalog only. All returned coordinates, flux
    estimates and widths are converted back to original source-pixel units.
    """
    frame = np.asarray(image)
    if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] not in (1, 3)):
        raise ValueError('별 검출에는 흑백 또는 RGB 영상이 필요합니다.')
    h, w = frame.shape[:2]
    if sky is not None and np.shape(sky) != (h, w):
        raise ValueError('하늘 마스크 크기가 사진과 다릅니다.')
    if min(h, w) < 32:
        raise ValueError('별을 검출하기에 사진이 너무 작습니다.')
    native = _detect_scale(frame, sky)
    if min(h, w) >= 192 and (native is None or len(native.xy) < 180 and native.fwhm > 4.):
        # A wide/trailed PSF may split into several peaks within the native
        # filter. Use full-area 3x3 bins, not decimation or an output-image blur.
        scale = 3
        ny, nx = h // scale, w // scale
        core = np.s_[:ny*scale, :nx*scale]
        binned = cv2.resize(frame[core].astype(np.float32, copy=False), (nx, ny),
                            interpolation=cv2.INTER_AREA)
        mask = None
        if sky is not None:
            mask = np.asarray(sky[core], bool).reshape(ny, scale, nx, scale).all(axis=(1, 3))
        broad = _detect_scale(binned, mask)
        if (broad is not None and broad.fwhm * scale > 5.5 and
                (native is None or len(broad.xy) > 1.3 * len(native.xy))):
            native = StarField(broad.xy * scale + (scale-1)/2, broad.flux * scale**2,
                               broad.fwhm * scale)
    if native is None:
        raise ValueError(f'정렬할 별이 부족합니다. 최소 {_MIN_STARS}개가 필요합니다. 초점과 하늘 영역을 확인하세요.')
    return _refine_centroids(frame, sky, native)


def _detect_scale(frame, sky):
    h, w = frame.shape[:2]
    # Read native pixels in overlapping tiles so large RAW frames do not need
    # several extra full-size working images. Only each tile's core owns peaks.
    found = []
    side, halo = 640, 20
    kernel = np.ones((5, 5), np.uint8)
    for top in range(0, h, side):
        for left in range(0, w, side):
            y0, x0 = max(0, top - halo), max(0, left - halo)
            tile = frame[y0:top + side + halo, x0:left + side + halo]
            if tile.ndim == 3 and tile.shape[-1] == 3:
                lum = cv2.cvtColor(tile.astype(np.float32, copy=False), cv2.COLOR_RGB2GRAY)
            else:
                lum = np.ascontiguousarray(tile.reshape(tile.shape[:2]), dtype=np.float32)
            valid = np.isfinite(lum)
            if sky is not None:
                valid &= np.asarray(sky[y0:top + side + halo, x0:left + side + halo], bool)
            if valid.sum() < 48:
                continue
            if not valid.all():
                lum = np.where(valid, lum, np.median(lum[valid])).astype(np.float32)
                valid = cv2.erode(valid.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool)
            valid[:max(_RADIUS, top-y0)] = False
            valid[:, :max(_RADIUS, left-x0)] = False
            valid[min(top + side-y0, len(lum)-_RADIUS):] = False
            valid[:, min(left + side-x0, lum.shape[1]-_RADIUS):] = False
            if not valid.any():
                continue
            high = (cv2.GaussianBlur(lum, (7, 7), .92) -
                    cv2.GaussianBlur(lum, (25, 25), 3.5))
            sample = high[::3, ::3][valid[::3, ::3]]
            if not sample.size:
                continue
            med = np.median(sample)
            sigma = 1.4826 * np.median(np.abs(sample - med))
            threshold = med + max(5.5 * sigma, 2e-6 * float(np.max(np.abs(lum))))
            yy, xx = np.nonzero(valid & (high > threshold) & (high == cv2.dilate(high, kernel)))
            if not len(xx):
                continue
            if len(xx) > 800:
                best = np.argpartition(high[yy, xx], -800)[-800:]
                yy, xx = yy[best], xx[best]
            measured = _measure(lum, yy, xx)
            if measured is not None and len(measured):
                measured[:, :2] += (x0, y0)
                found.append(measured)
    if not found:
        return None
    stars = np.concatenate(found)
    stars = stars[np.argsort(-stars[:, 2], kind='stable')]
    # A flat saturated peak can yield several co-located local maxima.
    neighbours = cKDTree(stars[:, :2]).query_pairs(3., output_type='ndarray')
    unique = np.ones(len(stars), bool)
    unique[neighbours[:, 1]] = False
    stars = stars[unique][:2500]
    if len(stars) < _MIN_STARS:
        return None
    return StarField(stars[:, :2].copy(), stars[:, 2].copy(), float(np.median(stars[:300, 3])))


def _triangles(points):
    """Local star triangles, ordered by opposite side length and handedness."""
    count = min(len(points), 8)
    indices = cKDTree(points).query(points, k=count)[1]
    pairs = np.array(list(combinations(range(1, count), 2)))
    triple = indices[:, np.column_stack((np.zeros(len(pairs), int), pairs))].reshape(-1, 3)
    triple = np.unique(np.sort(triple, axis=1), axis=0)
    v = points[triple]
    sides = np.linalg.norm(v[:, [1, 2, 0]] - v[:, [2, 0, 1]], axis=2)
    order = sides.argsort(axis=1)
    triple = np.take_along_axis(triple, order, axis=1)
    sides = np.take_along_axis(sides, order, axis=1)
    ratio = sides[:, :2] / np.maximum(sides[:, 2:], 1e-12)
    ok = (sides[:, 2] > 9) & (ratio[:, 0] > .18) & (ratio.sum(axis=1) > 1.045)
    v = points[triple[ok]]
    u, w = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    sign = np.sign(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
    return np.column_stack((ratio[ok], sign)), triple[ok]


def _seeds(ref, mov, shape):
    """Vote on rotation, scale and translation from matching star triangles."""
    rd, ri = _triangles(ref)
    md, mi = _triangles(mov)
    if not len(rd) or not len(md):
        return []
    distance, index = cKDTree(rd).query(md, k=3, distance_upper_bound=.020)
    q, j = np.nonzero(np.isfinite(distance))
    if not len(q):
        return []
    dst = ref[ri[index[q, j]]]
    src = mov[mi[q]]
    # Complex least squares gives a similarity transform for every triangle.
    a = src[..., 0] + 1j * src[..., 1]
    b = dst[..., 0] + 1j * dst[..., 1]
    ac, bc = a.mean(axis=1), b.mean(axis=1)
    centered = a - ac[:, None]
    z = np.sum(centered.conj() * (b - bc[:, None]), axis=1) / np.sum(abs(centered)**2, axis=1)
    t = bc - ac * z
    h, w = shape
    middle = (w + 1j*h) / 2
    shift = middle * (z - 1) + t
    use = (abs(z) >= .55) & (abs(z) <= 1.8) & (abs(shift) < .85 * np.hypot(h, w))
    z, t, shift = z[use], t[use], shift[use]
    if not len(z):
        return []
    size = np.hypot(h, w)
    params = np.column_stack((shift.real, shift.imag, z.real * size/3, z.imag * size/3))
    radius = max(3., size * .006)
    votes = cKDTree(params).query_ball_point(params, radius, return_length=True)
    # Try distinct hypotheses so a stationary structure cannot monopolize the
    # fit when there is also a population of drifting astronomical sources.
    candidates = []
    remaining = np.argsort(-votes, kind='stable')
    while len(remaining) and len(candidates) < 24:
        i = remaining[0]
        candidates.append(np.array([[z[i].real, -z[i].imag, t[i].real],
                                    [z[i].imag, z[i].real, t[i].imag], [0., 0., 1.]]))
        delta = params[remaining] - params[i]
        remaining = remaining[np.sum(delta**2, axis=1) > (.4 * radius)**2]
    return candidates


def _by_isolation(xy):
    """Promote isolated stars when brightness rankings disagree.

    Local spacing is insensitive to translation, rotation and exposure. A
    common scale factor leaves the ordering unchanged. Keep all other stars
    for geometric verification and the final fit.
    """
    if len(xy) <= 160:
        return xy
    distances = cKDTree(xy).query(xy, k=6)[0]
    return xy[np.argsort(-distances[:, 1:].mean(axis=1), kind='stable')]


def _project(matrix, points):
    return ((points @ matrix[:2, :2].T + matrix[:2, 2]) /
            (points @ matrix[2:, :2].T + matrix[2, 2]))


def _pairs(tree, moving, matrix, radius):
    # One-to-one nearest matches, retaining the smaller residual on collisions.
    residual, index = tree.query(_project(matrix, moving), distance_upper_bound=radius)
    candidates = np.flatnonzero(np.isfinite(residual))
    candidates = candidates[np.argsort(residual[candidates])]
    take = candidates[np.unique(index[candidates], return_index=True)[1]]
    return take, index[take], residual[take]


def _similarity(src, dst):
    a = src[:, 0] + 1j * src[:, 1]
    b = dst[:, 0] + 1j * dst[:, 1]
    z = np.vdot(a - a.mean(), b - b.mean()) / np.sum(abs(a - a.mean())**2)
    t = b.mean() - z * a.mean()
    return np.array([[z.real, -z.imag, t.real], [z.imag, z.real, t.imag], [0., 0., 1.]])


def _plausible(matrix, shape):
    if matrix is None or not np.isfinite(matrix).all():
        return False
    h, w = shape
    xy = np.array([[0., 0.], [w, 0.], [w, h], [0., h]])
    if np.min(xy @ matrix[2, :2] + matrix[2, 2]) < .60:
        return False
    corners = _project(matrix, xy)
    jac = np.stack([_project(matrix, xy + delta) - corners for delta in ((1., 0.), (0., 1.))], axis=2)
    s = np.linalg.svd(jac, compute_uv=False)
    return (np.linalg.det(jac).min() > 0 and s.min() > .45 and s.max() < 2. and
            np.max(s[:, 0]/s[:, 1]) < 1.45)


def _wide_field_seed(ref, mov, matrix, radius, shape):
    """Bootstrap perspective fits from one matching patch of a wide field.

    Triangles elsewhere in the frame can see a different apparent rotation
    and scale. A robust homography must improve alignment across the actual
    catalogue, not just the three stars that voted for the patch.
    """
    tree = cKDTree(ref[:800])
    i, j, error = _pairs(tree, mov[:800], matrix, radius * 1.6)
    if len(i) < 18 or np.median(error) < .5:
        return matrix
    tolerance = min(2.5, max(.8, radius * .25))
    model, mask = cv2.findHomography(mov[i], ref[j], cv2.RANSAC, tolerance,
                                     maxIters=1000, confidence=.995)
    if (not _plausible(model, shape) or int(mask.sum()) < max(12, .28 * len(i))):
        return matrix
    _, _, refined = _pairs(tree, mov[:800], model, tolerance)
    if len(refined) > np.sum(error < tolerance) * 1.10:
        return model
    return matrix


def _fit(src, dst, shape):
    """Allow affine/projective distortion only if it predicts held-out stars."""
    simple = _similarity(src, dst)
    if len(src) < 18:
        return simple
    validation = np.arange(len(src)) % 4 == 0
    a, b = src[~validation], dst[~validation]

    def affine(x, y):
        return np.vstack((np.linalg.lstsq(np.column_stack((x, np.ones(len(x)))), y, rcond=None)[0].T,
                          [0., 0., 1.]))

    def projective(x, y):
        return cv2.findHomography(x, y, 0)[0]

    def error(model):
        residual = np.linalg.norm(_project(model, src[validation]) - dst[validation], axis=1)
        return np.percentile(residual, 70)

    best = error(_similarity(a, b))
    for fit in (affine, projective):
        if fit is projective and len(src) < 28:
            continue
        model = fit(a, b)
        if not _plausible(model, shape):
            continue
        score = error(model)
        if score < best * .90 and best - score > .012:
            refined = fit(src, dst)
            if _plausible(refined, shape):
                simple, best = refined, score
    return simple


def _robust_transform(matrix, src, dst, shape):
    """Re-estimate the selected model on the final pairs, downweighting blends."""
    if len(src) < 12:
        return matrix
    # Normalize pixel coordinates for a well-conditioned linear solve. For
    # perspective, divide algebraic residuals by their current denominator.
    size = max(shape)
    x, y = (src / size).T
    u, v = (dst / size).T
    one, zero = np.ones(len(src)), np.zeros(len(src))
    projective = np.any(matrix[2, :2] != 0)
    simple = (not projective and matrix[0, 0] == matrix[1, 1] and matrix[0, 1] == -matrix[1, 0])
    if simple:
        design = np.stack([[x, -y, one, zero], [y, x, zero, one]], axis=0)
    else:
        design = np.stack([[x, y, one, zero, zero, zero], [zero, zero, zero, x, y, one]])
        if projective:
            design = np.concatenate((design, [[-x*u, -y*u], [-x*v, -y*v]]), axis=1)
    design = design.transpose(2, 0, 1).reshape(2*len(src), -1)
    target = (dst / size).ravel()
    refined = matrix
    for _ in range(4):
        d = np.linalg.norm(_project(refined, src) - dst, axis=1)
        limit = max(.02, 2.5*np.median(d))
        weights = 1. / np.sqrt(1. + (d/limit)**2)
        if projective:
            weights /= 1. + src @ refined[2, :2]
        weights = np.repeat(weights, 2)
        p, _, rank, _ = np.linalg.lstsq(design * weights[:, None], target * weights, rcond=None)
        if rank < len(p):
            return matrix
        if simple:
            a, b, dx, dy = p
            refined = np.array([[a, -b, dx*size], [b, a, dy*size], [0., 0., 1.]])
        else:
            refined = np.eye(3)
            refined[:2] = p[:6].reshape(2, 3)
            refined[:2, 2] *= size
            if projective:
                refined[2, :2] = p[6:] / size
        if not _plausible(refined, shape):
            return matrix
    return refined


def register(reference: StarField, moving: StarField, shape: tuple[int, int]) -> Alignment:
    """Return a source-to-reference transform, rejecting ambiguous alignments."""
    ref, mov = (np.asarray(field.xy, dtype=float) for field in (reference, moving))
    if min(len(ref), len(mov)) < _MIN_STARS:
        raise ValueError(f'정렬할 별이 최소 {_MIN_STARS}개 필요합니다.')
    if not np.isfinite(ref).all() or not np.isfinite(mov).all():
        raise ValueError('별 위치에 유효하지 않은 값이 있습니다.')
    try:
        return _register(ref, mov, shape, reference.fwhm, isolated=False)
    except ValueError as first:
        if max(len(ref), len(mov)) <= 160:
            raise
        try:
            return _register(ref, mov, shape, reference.fwhm, isolated=True)
        except ValueError:
            raise first from None


def _register(full_ref, full_mov, shape, fwhm, *, isolated):
    failure = '별 무늬가 충분히 일치하지 않습니다. 같은 하늘을 촬영한 사진인지 확인하세요.'
    h, w = shape
    coarse_radius = max(2.3, np.hypot(h, w) * .0015)
    if isolated:
        ref, mov = _by_isolation(full_ref), _by_isolation(full_mov)
        seed_count = 384
    else:
        ref, mov = full_ref, full_mov
        seed_count = 160
    initial = max(320, seed_count)
    tree = cKDTree(ref[:initial])
    best, matrix = 0., None
    for candidate in _seeds(ref[:seed_count], mov[:seed_count], shape):
        _, _, distance = _pairs(tree, mov[:initial], candidate, coarse_radius)
        score = np.sum(1 - (distance/coarse_radius)**2)
        if score > best:
            best, matrix = score, candidate
    if matrix is None or best < 5.5:
        raise ValueError(failure)
    refined = _wide_field_seed(ref, mov, matrix, coarse_radius, shape)
    if refined is not matrix:
        matrix = refined
        coarse_radius = min(3.5, coarse_radius)
    # Start with the seed population, but always finish in the original
    # catalogue order. Reject outliers before estimating the next model.
    stages = ((ref[:initial], mov[:initial]), (ref[:800], mov[:800]), (full_ref, full_mov))
    for ref, mov in stages:
        tree = cKDTree(ref)
        i, j, _ = _pairs(tree, mov, matrix, coarse_radius)
        if len(i) < _MIN_STARS:
            raise ValueError(failure)
        for _ in range(3):
            matrix = _fit(mov[i], ref[j], shape)
            if not _plausible(matrix, shape):
                raise ValueError(failure)
            d = np.linalg.norm(_project(matrix, mov[i]) - ref[j], axis=1)
            cutoff = max(.35, min(coarse_radius, 3. * np.median(d)))
            i, j, _ = _pairs(tree, mov, matrix, cutoff)
            if len(i) < _MIN_STARS:
                raise ValueError(failure)
        coarse_radius = max(1.5, cutoff)
    matrix = _robust_transform(matrix, mov[i], ref[j], shape)
    distances = np.linalg.norm(_project(matrix, mov[i]) - ref[j], axis=1)
    rms = float(np.sqrt(np.mean(distances**2)))
    area = cv2.contourArea(cv2.convexHull(ref[j].astype(np.float32)))
    if area < .025 * h*w or np.min(np.ptp(ref[j], axis=0) / [w, h]) < .14:
        raise ValueError('일치한 별이 좁은 구역에 몰려 정확하게 정렬할 수 없습니다.')
    # Chance neighbour counts grow with source density. Require a substantial
    # excess over chance even for very dense fields and cropped overlap.
    chance = len(ref) * len(mov) * np.pi * cutoff**2 / (h*w)
    required = max(_MIN_STARS, .08 * min(len(ref), len(mov)), chance + 5*np.sqrt(chance))
    if len(i) < required or rms > min(2.3, max(.9, .6 * fwhm)):
        raise ValueError(failure)
    return Alignment(matrix, len(i), rms, ref[j], mov[i])


@dataclass(frozen=True)
class ResidualWarp:
    """A smooth residual map in source pixels, sampled in reference coordinates."""
    grid: np.ndarray
    shape: tuple[int, int]
    report: dict

    def maps(self, x, y):
        """Offsets to add to inverse-homography source coordinates before remap."""
        h, w = self.shape
        gx, gy = np.broadcast_arrays(np.asarray(x, np.float32) * ((self.grid.shape[1]-1)/(w-1)),
                                     np.asarray(y, np.float32) * ((self.grid.shape[0]-1)/(h-1)))
        # Interpolate the small correction field, not the image. Star pixels
        # still go through just one resampling in the stacker's inverse warp.
        out_shape = gx.shape
        gx, gy = np.atleast_2d(gx), np.atleast_2d(gy)
        sampled = cv2.remap(self.grid, gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return sampled[..., 0].reshape(out_shape), sampled[..., 1].reshape(out_shape)


def _poly(xy, degree):
    x, y = xy.T
    return np.column_stack([x**(n-j)*y**j for n in range(degree + 1) for j in range(n + 1)])


def _robust_fit(design, error):
    # A weak ridge prior regularizes fits when the sky covers only part of the
    # frame. Reweight outlying stars (blends, cosmic rays or false neighbours).
    regularizer = np.eye(design.shape[1]) * 1e-5 * len(design)
    weights = np.ones(len(error))
    for _ in range(5):
        lhs = design.T * weights
        coef = np.linalg.solve(lhs @ design + regularizer, lhs @ error)
        residual = np.linalg.norm(error - design @ coef, axis=1)
        limit = max(.04, 2.2 * np.median(residual))
        weights = np.minimum(1., limit / np.maximum(residual, 1e-12))
    return coef


def _correction_grid(shape, xy, error, coef, degree):
    h, w = shape
    nx, ny = 97, 97
    p = np.mgrid[-1:1:complex(ny), -1:1:complex(nx)][::-1].reshape(2, -1).T
    raw = _poly(p, degree) @ coef
    amplitude = np.linalg.norm(raw, axis=1)
    limit = min(6., max(.25, 1.3 * np.percentile(np.linalg.norm(error, axis=1), 98)))
    # A local support radius follows the density of measured stars. The
    # correction decays continuously to zero far outside the observations.
    tree = cKDTree(xy)
    spacing = np.median(tree.query(xy, k=5)[0][:, -1])
    support = float(np.clip(1.6 * spacing, .10, .30))
    d = tree.query(p, k=4)[0][:, -1]
    attenuation = np.clip(2 - d / support, 0, 1)
    attenuation = attenuation**2 * (3 - 2 * attenuation)
    raw *= (attenuation * np.minimum(1., limit / np.maximum(amplitude, 1e-12)))[:, None]
    grid = raw.reshape(ny, nx, 2).astype(np.float32)
    return ResidualWarp(grid, (h, w), dict(degree=degree, coefficients=coef.tolist(),
        amplitude_limit_px=float(limit), support_radius_normalized=support,
        grid_shape=[ny, nx], coordinate_system='x,y in [-1,1], relative to reference image',
        basis='constant, x, y, x^2, x*y, y^2, ... in ascending total degree',
        direction='add to inverse homography in moving image pixels'))


def fit_residual(alignment: Alignment, shape: tuple[int, int]) -> ResidualWarp | None:
    """Correct smooth optical distortion only when disjoint sky regions benefit.

    All on/off comparisons use the same inlier stars. Errors are measured in
    source pixels since the engine performs a single inverse-coordinate remap.
    """
    h, w = shape
    ref = np.asarray(alignment.reference_xy, float)
    mov = np.asarray(alignment.moving_xy, float)
    if len(ref) < 80 or min(shape) < 64 or alignment.rms < .08:
        return None
    delta = mov - _project(np.linalg.inv(alignment.matrix), ref)
    xy = ref / [(w-1)/2, (h-1)/2] - 1
    if not np.isfinite(delta).all() or not np.isfinite(xy).all():
        return None
    # Hold out contiguous blocks, including border regions. Random per-star
    # splits would hide unsupported extrapolation near the corners.
    bins = np.clip(np.floor((xy+1)*4), 0, 7).astype(int)
    if len(np.unique(bins, axis=0)) < 10:
        return None
    folds = (bins[:, 0] + 2*bins[:, 1]) % 5
    if np.bincount(folds, minlength=5).min() < 3:
        return None

    def rms(error):
        return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))

    baseline = rms(delta)
    best, selected = baseline, None
    for degree in (2, 3):
        design = _poly(xy, degree)
        prediction = np.empty_like(delta)
        better = 0
        for k in range(5):
            held = folds == k
            coeff = _robust_fit(design[~held], delta[~held])
            trial = _correction_grid(shape, xy[~held], delta[~held], coeff, degree)
            prediction[held] = np.column_stack(trial.maps(*ref[held].T))
            better += rms(delta[held] - prediction[held]) < rms(delta[held])
        score = rms(delta - prediction)
        if better < 4 or score > .90 * baseline or best - score < max(.02, best * .04):
            continue
        coeff = _robust_fit(design, delta)
        model = _correction_grid(shape, xy, delta, coeff, degree)
        training = rms(delta - np.column_stack(model.maps(*ref.T)))
        if training > score * 1.1:
            continue
        model.report.update(stars=int(len(ref)), baseline_rms_px=baseline,
                            training_rms_px=training, validation_rms_px=score,
                            improved_folds=better, validation='five spatially blocked folds')
        selected, best = model, score
    return selected
