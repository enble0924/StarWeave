"""Offline stellar pattern acquisition, tangent-plane astrometry and validation."""
from __future__ import annotations

import math
import types
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from astropy.wcs import NoConvergence, Sip, WCS, WcsError
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Solution:
    wcs: WCS
    info: dict
    stars: np.ndarray


_WCS_ERRORS = (WcsError, NoConvergence, ValueError, TypeError, AttributeError, IndexError,
               RuntimeError, ArithmeticError, np.linalg.LinAlgError)
_BAD_WCS = 'FITS 헤더의 적경·적위 좌표, 픽셀 크기 또는 렌즈 왜곡 정보를 확인하세요.'


@lru_cache(maxsize=1)
def _database(database=None):
    try:
        import tetra3
        # The released solver still refers to np.math.factorial. Adapt just
        # its imports, keeping the application's NumPy namespace unchanged.
        if not hasattr(tetra3.tetra3.np, 'math'):
            tetra3.tetra3.np = types.SimpleNamespace(**dict(vars(np), math=math))
        return tetra3.Tetra3() if database is None else tetra3.Tetra3(Path(database))
    except (ImportError, OSError, KeyError, ValueError) as exc:
        raise ValueError('로컬 별 패턴 데이터베이스를 불러올 수 없습니다.') from exc


def _vectors(rd):
    ra, dec = np.deg2rad(rd).T
    c = np.cos(dec)
    return np.column_stack((c*np.cos(ra), c*np.sin(ra), np.sin(dec)))


def _radec(v):
    x, y, z = v.T
    return np.column_stack((np.rad2deg(np.arctan2(y, x)) % 360.,
                            np.rad2deg(np.arctan2(z, np.hypot(x, y)))))


def _basis(center):
    ra, dec = np.deg2rad(center)
    a, b = np.cos(ra), np.sin(ra)
    c, d = np.cos(dec), np.sin(dec)
    return np.array([[-b, a, 0.], [-a*d, -b*d, c], [a*c, b*c, d]])


def _tan(v, center):
    xyz = v @ _basis(center).T
    return np.rad2deg(xyz[:, :2]/xyz[:, 2:])


def _separation(v, u):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(v, u), axis=-1), (v*u).sum(axis=-1)))


def _optical_seed(xy, world, shape, width, fov):
    """Extrapolate from a small off-axis crop using a physical camera model."""
    h, w = shape
    p = (xy - [(w-1)/2, (h-1)/2]) * (2/max(shape))
    focal = width / (max(shape)*np.tan(np.deg2rad(fov/2)))
    v = _vectors(world)
    def rays(f, k):
        q = p * (1.+k*(p*p).sum(axis=1, keepdims=True))
        r = np.column_stack((q, np.full(len(q), f)))
        return r / np.linalg.norm(r, axis=1, keepdims=True)
    u, _, vt = np.linalg.svd(v.T @ rays(focal, 0.))
    orient = u @ vt
    def error(params):
        rot = Rotation.from_rotvec(params[:3]).as_matrix() @ orient
        return ((rays(params[3], params[4]) @ rot.T - v)*focal*max(shape)/2).ravel()
    fit = least_squares(error, [0., 0., 0., focal, 0.],
                        bounds=([-1.]*3+[.4*focal, -.18], [1.]*3+[1.8*focal, .25]),
                        loss='soft_l1', f_scale=2., max_nfev=70)
    rot = Rotation.from_rotvec(fit.x[:3]).as_matrix() @ orient
    center = _radec(rot[:, 2:].T)[0]
    linear = _basis(center)[:2] @ rot[:, :2]
    scale = 2/max(shape)
    cd = np.rad2deg(linear * scale / fit.x[3])
    k = fit.x[4]*scale**2
    a, b = np.zeros((2, 4, 4))
    a[3, 0] = a[1, 2] = b[0, 3] = b[2, 1] = k
    return _wcs(shape, center, cd, a, b)


def _wcs(shape, center, cd, a=None, b=None):
    h, w = shape
    model = WCS(naxis=2)
    suffix = '' if a is None else '-SIP'
    model.wcs.ctype = ['RA---TAN'+suffix, 'DEC--TAN'+suffix]
    model.wcs.crpix = [(w+1)/2, (h+1)/2]
    model.wcs.crval = center
    model.wcs.cd = cd
    if a is not None:
        model.sip = Sip(a, b, None, None, model.wcs.crpix)
    model.pixel_shape = (w, h)
    return model


def _predict(model, world):
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        return model.all_world2pix(world, 0, tolerance=1e-5, maxiter=40,
                                   adaptive=True, quiet=True)


def _fit(xy, world, shape, degree, initial):
    """Fit a TAN-SIP model with the reference pixel fixed at sensor center."""
    h, w = shape
    size = max(shape)/2
    u, v = ((xy-[(w-1)/2, (h-1)/2])/size).T
    terms = [(n-j, j) for n in range(degree+1) for j in range(n+1)]
    design = np.column_stack([u**i*v**j for i, j in terms])
    vectors = _vectors(world)
    center = initial.wcs.crval
    weights = np.ones(len(xy))
    for _ in range(6):
        target = _tan(vectors, center)
        coeff, _, rank, _ = np.linalg.lstsq(design*weights[:, None], target*weights[:, None], rcond=None)
        if rank < len(terms):
            raise ValueError('좌표를 계산할 별이 한곳에 몰려 있습니다.')
        step = coeff[0]
        if np.linalg.norm(step) > 1e-11:
            center = _radec(np.r_[np.deg2rad(step), 1.] @ _basis(center))[0]
        d = np.linalg.norm(design @ coeff - target, axis=1)
        limit = max(1e-10, 2.2*np.median(d))
        weights = 1./np.sqrt(1.+(d/limit)**2)
    cd = coeff[1:3].T / size
    if degree == 1:
        return _wcs(shape, center, cd)
    a, b = np.zeros((2, degree+1, degree+1))
    sip = coeff @ np.linalg.inv(cd).T
    for k, (i, j) in enumerate(terms[3:], start=3):
        a[i, j], b[i, j] = sip[k]/size**(i+j)
    return _wcs(shape, center, cd, a, b)


def _pairs(model, catalog, stars, shape, radius):
    """Use only unambiguous one-to-one nearest neighbours."""
    h, w = shape
    pred = _predict(model, catalog)
    idx = np.flatnonzero(((pred >= 0) & (pred < [w, h])).all(axis=1))
    # quiet=True also returns an unconverged SIP inverse's last iterate. Never
    # use a finite but incorrect iterate as evidence for a catalog association.
    if model.has_distortion and len(idx):
        recovered = model.all_pix2world(pred[idx], 0)
        discrepancy = _separation(_vectors(recovered), _vectors(catalog[idx]))
        scale = np.linalg.norm(model.pixel_scale_matrix, ord=2)
        idx = idx[discrepancy < .05*scale]
    dist, nearest = cKDTree(stars).query(pred[idx], k=2)
    ok = (dist[:, 0] < radius) & (dist[:, 1] > 1.6*dist[:, 0])
    i, j = idx[ok], nearest[ok, 0]
    _, unique, counts = np.unique(j, return_index=True, return_counts=True)
    keep = unique[counts == 1]
    return stars[j[keep]], catalog[i[keep]]


def _residual(model, xy, world):
    return np.linalg.norm(_predict(model, world)-xy, axis=1)


def _footprint(model, shape):
    h, w = shape
    center = (np.array([w, h])-1)/2
    try:
        if (not isinstance(model, WCS) or model.pixel_n_dim != 2 or
                not model.wcs.ctype[0].startswith('RA--') or
                not model.wcs.ctype[1].startswith('DEC-')):
            raise ValueError(_BAD_WCS)
        rd = model.all_pix2world(np.array([center, [-.5, center[1]], [w-.5, center[1]]]), 0)
        if not np.isfinite(rd).all() or np.max(abs(rd[:, 1])) > 90.:
            raise ValueError(_BAD_WCS)
        vectors = _vectors(rd)
        fov = float(_separation(vectors[1], vectors[2]))
        if not 0. < fov < 180.:
            raise ValueError(_BAD_WCS)
    except _WCS_ERRORS as exc:
        raise ValueError(_BAD_WCS) from exc
    return float(rd[0, 0]%360.), float(rd[0, 1]), fov


def _centroids(image, sky, check):
    """Rank stars on a reduced image, then remeasure positions at native scale."""
    from .registration import StarField, _refine_centroids
    try:
        import tetra3
    except ImportError as exc:
        raise ValueError('별 위치 측정에 필요한 tetra3가 설치되지 않았습니다.') from exc
    check()
    if image.ndim not in (2, 3) or image.ndim == 3 and image.shape[2] not in (1, 3):
        raise ValueError('천구 좌표 계산에는 흑백 또는 RGB 영상이 필요합니다.')
    h, w = image.shape[:2]
    ratio = min(1., 2000/max(h, w))
    sw, sh = round(w*ratio), round(h*ratio)
    if min(sw, sh) < 48:
        raise ValueError('별을 찾기에 영상이 너무 작습니다.')
    small = cv2.resize(image.astype(np.float32, copy=False), (sw, sh), interpolation=cv2.INTER_AREA)
    lum = small if small.ndim == 2 else small.mean(axis=-1)
    valid = np.isfinite(lum)
    if sky is not None:
        if sky.shape != (h, w):
            raise ValueError('하늘 마스크와 사진의 크기가 다릅니다.')
        valid &= cv2.resize(sky.astype('uint8'), (sw, sh), interpolation=cv2.INTER_NEAREST) != 0
    if not valid.any():
        raise ValueError('좌표 측정에 쓸 수 있는 하늘 영역이 없습니다.')
    check()
    # A plateau or NaN boundary is not a celestial source.
    lum = np.where(valid, lum, np.median(lum[valid]))
    valid = cv2.erode(valid.astype('uint8'), np.ones((31, 31), np.uint8))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=DeprecationWarning, module='tetra3.tetra3')
        points = tetra3.get_centroids_from_image(lum, sigma=3., filtsize=31, min_area=2,
                    max_area=350, binary_open=False, max_axis_ratio=2.7, max_returned=4000)
    if len(points):
        points = points[valid[points[:, 0].astype(int), points[:, 1].astype(int)] != 0]
    if len(points) < 10:
        raise ValueError('천구 좌표를 검증할 별이 부족합니다. 하늘 영역과 초점을 확인하세요.')
    xy = points[:, ::-1]*[w/sw, h/sh]-.5
    check()
    field = StarField(xy, np.ones(len(xy)), max(2.8, 1.35/ratio))
    centers = _refine_centroids(image, sky, field).xy
    return xy, centers


def _catalog_stars(image, sky, check):
    """Supplement blind patterns with faint native detections for deep catalogs.

    A few bright objects can set an overly high detection threshold on the
    reduced image. Native detection uses local noise and better separates close
    pairs. Retain bright, broad objects missed by that second detector.
    """
    from .registration import detect
    _, bright = _centroids(image, sky, check)
    if max(image.shape[:2]) <= 2000:
        return bright
    check()
    try:
        native = detect(image, sky)
    except ValueError:
        return bright
    check()
    separation = max(3., .9*native.fwhm)
    extra = cKDTree(bright).query(native.xy)[0] > separation
    return np.vstack((bright, native.xy[extra]))


def _catalog(ra, dec):
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if ra.ndim != 1 or dec.shape != ra.shape:
        raise ValueError('별 목록의 적경과 적위 개수가 맞지 않습니다.')
    good = np.isfinite(ra) & np.isfinite(dec) & (abs(dec) <= 90.)
    if good.sum() < 12:
        raise ValueError('검증할 수 있는 별 목록 좌표가 12개 미만입니다.')
    return np.column_stack((ra[good] % 360., dec[good]))


def _model_ok(model, shape):
    """Reject malformed, singular and non-invertible coordinate transformations."""
    try:
        with np.errstate(all='ignore'):
            return bool(_validate_geometry(model, shape))
    except _WCS_ERRORS:
        return False


def _validate_geometry(model, shape):
    h, w = shape
    _footprint(model, shape)
    # CD and PC+CDELT are equivalent encodings. get_pc/get_cdelt, used by
    # Astropy here, include FITS defaults and the signs of both scale factors.
    linear = model.pixel_scale_matrix
    if linear.shape != (2, 2) or not np.isfinite(linear).all():
        return False
    s = np.linalg.svd(linear, compute_uv=False)
    if s[1] <= 0 or s[0]/s[1] >= 1.2:
        return False
    x, y = np.meshgrid(np.linspace(0, w-1, 9), np.linspace(0, h-1, 9))
    xy = np.column_stack((x.ravel(), y.ravel()))
    world = model.all_pix2world(xy, 0)
    if not np.isfinite(world).all() or np.max(abs(world[:, 1])) > 90.:
        return False
    back = _predict(model, world)
    if not np.isfinite(back).all() or np.max(abs(xy-back)) > .05:
        return False
    if model.sip is not None:
        if not np.allclose(model.sip.crpix, model.wcs.crpix, rtol=0., atol=1e-6):
            return False
        base = model.sip_pix2foc(xy, 0)
        jac = np.stack([model.sip_pix2foc(xy+d, 0)-base for d in ([1., 0.], [0., 1.])], axis=2)
        if not np.isfinite(jac).all():
            return False
        scales = np.linalg.svd(jac, compute_uv=False)
        if np.min(np.linalg.det(jac)) < .5 or scales.min() < .65 or scales.max() > 1.55:
            return False
    return True


def _celestial(model, shape):
    """Extract the spatial WCS from an image cube before catalog matching."""
    try:
        if not isinstance(model, WCS) or not model.has_celestial:
            raise ValueError(_BAD_WCS)
        spatial = model if model.pixel_n_dim == 2 else model.celestial
        if not _model_ok(spatial, shape):
            raise ValueError(_BAD_WCS)
        return spatial
    except _WCS_ERRORS as exc:
        raise ValueError(_BAD_WCS) from exc


def _finish(seed, catalog, stars, shape, method, check):
    """Grow matches beyond the seed's footprint. Reserve stars from final fitting."""
    h, w = shape
    bad = '카탈로그와 사진의 별 위치가 충분히 일치하지 않아 좌표를 확정할 수 없습니다.'
    ra, dec, fov = _footprint(seed, shape)
    if not np.isfinite([ra, dec, fov]).all():
        raise ValueError(bad)
    # Prevent distant, off-chip stars from entering the inverse SIP iteration.
    radius = min(87., np.rad2deg(np.arctan(np.tan(np.deg2rad(fov/2))*np.hypot(h, w)/w))*1.22)
    catalog = catalog[_vectors(catalog) @ _vectors([[ra, dec]])[0] > np.cos(np.deg2rad(radius))]
    if len(catalog) < 12:
        raise ValueError(bad)
    model = seed
    initial = np.clip(max(shape)*.0038, 5., 25.)
    for radius in (initial, max(4., initial*.55), 6., 4.):
        check()
        xy, rd = _pairs(model, catalog, stars, shape, radius)
        if len(xy) < 12:
            raise ValueError(bad)
        if len(xy) < 28:
            candidate = _optical_seed(xy, rd, shape, w, fov)
        else:
            degree = 3 if len(xy) >= 34 else 2
            candidate = _fit(xy, rd, shape, degree, model)
        if _model_ok(candidate, shape):
            model = candidate
    xy, rd = _pairs(model, catalog, stars, shape, 3.)
    if len(xy) < 12:
        raise ValueError(bad)
    # Trim mismatches by the two-dimensional distance, not axes separately.
    dist = _residual(model, xy, rd)
    good = dist < np.clip(4.*np.median(dist), 1.1, 3.)
    xy, rd = xy[good], rd[good]
    coverage = np.ptp(xy, axis=0)/[w, h] if len(xy) else np.zeros(2)
    if len(xy) < 12 or coverage.min() < .28:
        raise ValueError(bad)
    hull = cv2.contourArea(cv2.convexHull(xy.astype(np.float32)))
    if hull < .06*h*w:
        raise ValueError(bad)
    # In a dense catalog require a clear excess over chance associations.
    # This also rejects misleading, nearly random small-image WCS headers.
    cutoff = min(3., max(1.1, 4.*np.median(dist)))
    chance = np.pi*cutoff**2 * len(stars)*len(catalog) / (h*w)
    if len(xy) < chance+5.*np.sqrt(chance):
        raise ValueError(bad)
    # Hold back one subset for the final residual check. Select model order
    # using a different subset, never the reported validation residuals.
    test = np.arange(len(xy)) % 5 == 0
    train = ~test
    tune = np.arange(len(xy)) % 5 == 1
    fit = train & ~tune
    best, selected = np.inf, None
    def fit_model(keep, degree):
        if degree == 'radial':
            return _optical_seed(xy[keep], rd[keep], shape, w, fov)
        return _fit(xy[keep], rd[keep], shape, degree, model)

    families = [(1, 6), (2, 13), (3, 25), (5, 78)]
    if len(xy) < 45:
        families.append(('radial', 6))
    for degree, minimum in families:
        check()
        if fit.sum() < minimum:
            continue
        trial = fit_model(fit, degree)
        err = _residual(trial, xy[tune], rd[tune])
        # Limit the influence of an isolated mismatched binary on model
        # selection only. Final and validation RMS include every residual.
        rms = float(np.sqrt(np.mean(np.minimum(err, np.percentile(err, 95))**2)))
        if np.isfinite(rms) and rms < best*.93:
            best, selected = rms, degree
    if selected is None or best > 1.8:
        raise ValueError(bad)
    degree = selected
    validation_model = fit_model(train, degree)
    errors = _residual(validation_model, xy[test], rd[test])
    validation_rms = float(np.sqrt(np.mean(errors**2)))
    p95 = float(np.percentile(errors, 95))
    if not np.isfinite(errors).all() or p95 > 3. or validation_rms > 1.8:
        raise ValueError(bad)
    final = fit_model(np.ones(len(xy), bool), degree)
    if not _model_ok(final, shape):
        raise ValueError(bad)
    rms = float(np.sqrt(np.mean(_residual(final, xy, rd)**2)))
    if not np.isfinite(rms) or rms > 1.8:
        raise ValueError(bad)
    ra, dec, fov = _footprint(final, shape)
    info = dict(ra=ra, dec=dec, fov=fov, matches=len(xy), rms_px=rms, method=method,
                sip_degree=final.sip.a_order if final.sip else 0, coverage=coverage.tolist(),
                validation_stars=int(test.sum()), validation_rms_px=validation_rms, validation_p95_px=p95)
    return Solution(final, info, xy)


def _hint(hint):
    try:
        ra, dec, fov = [float(hint[k]) for k in ('ra', 'dec', 'fov')]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('적경, 적위, 가로 시야를 도 단위로 입력하세요.') from exc
    if not (0 <= ra < 360 and -90 <= dec <= 90 and .01 <= fov < 155):
        raise ValueError('적경 0~360°, 적위 −90~90°, 가로 시야 0.01~155°를 확인하세요.')
    return ra, dec, fov


def _hint_matches(result, hint):
    ra, dec, fov = _hint(hint)
    center = result.info['ra'], result.info['dec']
    a, b = _vectors([[ra, dec], center])
    return .66*fov < result.info['fov'] < 1.5*fov and _separation(a, b) < .6*fov


def _windows(shape, hint, database):
    h, w = shape
    fov = None if hint is None else _hint(hint)[2]
    # A crop away from the optical axis is only a seed. The final WCS refers
    # to the full image, and always uses pixel centers at zero-based indices.
    yield 0, 0, w, h, fov, False
    yield 0, 0, w, h, fov, True
    for frac, cx, cy in ((.50,.5,.32), (.66,.5,.40), (.42,.5,.50),
                         (.38,.29,.31), (.38,.71,.31), (.50,.5,.68)):
        side = int(min(h, w)*frac)
        size = None
        if fov is not None:
            size = np.rad2deg(2*np.arctan(np.tan(np.deg2rad(fov/2))*side/w))
            if size < 7.:
                continue
        yield int(cx*w-side/2), int(cy*h-side/2), side, side, size, False
    if hint is None:
        # The first pass uses tetra3's midpoint projection. Perspective
        # changes triangle ratios near the field edges, so retry the ends
        # of this index's supported range before reporting failure.
        for key in ('min_fov', 'max_fov'):
            yield 0, 0, w, h, float(database.database_properties[key]), False


def _spaced(xy, width):
    """Allow only a single bright star per cluster in the first pattern trials."""
    selected = []
    for i, point in enumerate(xy[:600]):
        if not selected or np.min(np.linalg.norm(xy[selected]-point, axis=1)) > .09*width:
            selected.append(i)
        if len(selected) == 30:
            break
    return xy[selected]


def solve(image, sky=None, hint=None, check=lambda: None, database=None) -> Solution:
    """Blind local acquisition. A hint constrains matches but never becomes a solution."""
    if hint is not None:
        _hint(hint)
    check()
    solver = _database(database)
    try:
        centroids, stars = _centroids(image, sky, check)
        return _acquire(solver, image.shape[:2], centroids, stars, hint, check)
    except ValueError:
        if max(image.shape[:2]) <= 2000 or (hint and _hint(hint)[2] < 8):
            raise
    # Faint undersampled stars in broad fields can disappear on downsampling.
    # Retry using the native-noise detector with its own brightness ranking.
    from .registration import detect
    check()
    native = detect(image, sky).xy
    check()
    solved = _acquire(solver, image.shape[:2], native, native, hint, check)
    solved.info['native_detection'] = True
    return solved


def _acquire(solver, shape, centroids, stars, hint, check):
    catalog = np.rad2deg(solver.star_table[:, :2].astype(float))
    if hint is not None and _hint(hint)[2] < 35:
        try:
            seed = _pattern_seed(stars, catalog, shape, hint, check)
            solved = _finish(seed, catalog, stars, shape, 'local catalog triangles', check)
            if _hint_matches(solved, hint):
                return solved
        except (ValueError, np.linalg.LinAlgError):
            pass
    for x, y, w, h, fov, spaced in _windows(shape, hint, solver):
        local = centroids-[x, y]
        local = local[((local >= 0) & (local < [w, h])).all(axis=1)]
        if spaced:
            local = _spaced(local, w)
        if len(local) < 9:
            continue
        for flip in (False, True):
            check()
            points = local[:, ::-1].copy()+.5
            if flip:
                points[:, 0] = h-points[:, 0]
            try:
                result = solver.solve_from_centroids(points, (h, w), pattern_checking_stars=11 if spaced else 10,
                    fov_estimate=fov, fov_max_error=None if fov is None else fov*.35,
                    solve_timeout=750, match_radius=.005 if spaced else .01, match_threshold=.1,
                    distortion=0, return_matches=True)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if result.get('RA') is None or result['Matches'] < 8:
                continue
            xy = np.asarray(result['matched_centroids'])[:, ::-1]-.5
            if flip:
                xy[:, 1] = h-1-xy[:, 1]
            rd = np.asarray(result['matched_stars'])[:, :2]
            try:
                seed = _optical_seed(xy+[x, y], rd, shape, w, result['FOV'])
                source = str(solver.database_properties['star_catalog'])
                solved = _finish(seed, catalog, stars, shape, 'local tetra3 '+source, check)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if hint is None or _hint_matches(solved, hint):
                solved.info.update(seed_matches=int(result['Matches']), mirrored=flip)
                return solved
    raise ValueError('로컬 별 패턴으로 좌표를 검증하지 못했습니다. 좁은 시야라면 적경·적위·가로 시야를 입력하세요.')


def from_wcs(image, wcs, sky=None, check=lambda: None) -> Solution:
    """Verify a FITS celestial WCS against real image stars in the local database."""
    check()
    spatial = _celestial(wcs, image.shape[:2])
    catalog = np.rad2deg(_database().star_table[:, :2].astype(float))
    _, stars = _centroids(image, sky, check)
    return _finish(spatial, catalog, stars, image.shape[:2], 'FITS WCS + local Hipparcos', check)


def refine(image, solution, ra, dec, sky=None, check=lambda: None) -> Solution:
    """Refit a seed against supplied Gaia coordinates without accessing the network."""
    check()
    shape = image.shape[:2]
    spatial = _celestial(solution.wcs, shape)
    catalog = _catalog(ra, dec)
    stars = _catalog_stars(image, sky, check)
    h, w = shape
    xy, rd = _pairs(spatial, catalog, stars, shape, 2.5)
    if len(xy) >= 16:
        # A catalog cone often covers only a central patch of wide landscapes.
        # In that case a high-order refit would extrapolate outside its support.
        # Validate the original WCS against independent Gaia positions instead.
        residual = _residual(spatial, xy, rd)
        ok = residual < np.clip(5*np.median(residual), 1., 2.)
        if ok.sum() >= 16 and np.median(residual) < .65:
            coverage = np.ptp(xy[ok], axis=0)/[w, h]
            if coverage.min() < .56 and coverage.min() >= .12:
                error = residual[ok]
                rms = float(np.sqrt(np.mean(error**2)))
                info = dict(solution.info)
                r, d, f = _footprint(spatial, shape)
                info.update(ra=r, dec=d, fov=f, matches=len(error), rms_px=rms,
                            method='Gaia verification, original WCS retained',
                            coverage=coverage.tolist(), validation_stars=len(error),
                            validation_rms_px=rms, validation_p95_px=float(np.percentile(error, 95)))
                return Solution(spatial, info, xy[ok])
    return _finish(spatial, catalog, stars, shape, 'Gaia refinement', check)


def _pattern_seed(stars, catalog, shape, hint, check):
    """Solve rotation and parity using local triangle votes near a pointing hint."""
    from .registration import _pairs as pairs, _seeds
    h, w = shape
    ra, dec, fov = _hint(hint)
    center = np.array([(w-1)/2, (h-1)/2])
    scale = w/(2*np.tan(np.deg2rad(fov/2)))
    vectors = _vectors(catalog)
    nearby = vectors @ _vectors([[ra, dec]])[0] > 0.
    predicted = np.deg2rad(_tan(vectors[nearby], (ra, dec)))*scale
    in_cone = np.linalg.norm(predicted, axis=1) < .73*np.hypot(h, w)
    ref, rd = predicted[in_cone], catalog[nearby][in_cone]
    if len(rd) < 12:
        raise ValueError('입력한 중심 좌표 부근의 별 목록이 부족합니다.')
    best = 0.
    seed = None
    radius = np.clip(max(shape)*.0025, 2.5, 16.)
    for n in (60, 160, 380):
        check()
        for direction in (1., -1.):
            plane = ref*[direction, 1.] + center
            tree = cKDTree(plane[:2*n])
            for transform in _seeds(plane[:n], stars[:n], shape):
                i, j, d = pairs(tree, stars[:2*n], transform, radius)
                if len(i) < 7:
                    continue
                score = np.sum(1.-(d/radius)**2)
                if score > best:
                    best, seed = score, (stars[i], rd[j])
        if best >= 14:
            break
    if seed is None:
        raise ValueError('입력한 중심 좌표와 시야에서 별 패턴이 일치하지 않습니다.')
    return _optical_seed(*seed, shape, w, fov)


def solve_catalog(image, ra, dec, hint, sky=None, check=lambda: None) -> Solution:
    """Solve against a supplied brightness-ordered catalog and approximate pointing.

    Angles are degrees. The image need not have a known north direction or
    parity. The hint alone is never returned as a WCS.
    """
    _hint(hint)
    shape = image.shape[:2]
    catalog = _catalog(ra, dec)
    stars = _catalog_stars(image, sky, check)
    seed = _pattern_seed(stars, catalog, shape, hint, check)
    solved = _finish(seed, catalog, stars, shape, 'catalog triangles + tangent plane', check)
    if not _hint_matches(solved, hint):
        raise ValueError('검증한 별 좌표와 입력한 중심 또는 시야의 차이가 너무 큽니다.')
    return solved
