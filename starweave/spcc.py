"""Relative spectrophotometric RGB calibration from Gaia XP sampled spectra.

F_lambda is in W m^-2 nm^-1. Photon response is integrated with lambda*d_lambda,
omitting 1/(hc), which cancels in the ratios. The two fitted parameters are
log gains relative to green. A reference spectrum defines neutral RGB.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


_MIN = 12
_GRID = np.arange(336., 1021., 2.)
_BASIC = {'generic': '일반 RGB · 근사 응답', 'broadband': '광대역 RGB 필터 · 근사 응답'}


@dataclass(frozen=True)
class Result:
    gains: tuple[float, float, float]
    stars: np.ndarray
    info: dict


def _directories():
    for base in dict.fromkeys((Path.home()/'AppData/Local', Path(os.getenv('LOCALAPPDATA', Path.home())))):
        yield base/'siril-spcc-database/osc_sensors'
    yield Path.home()/'.local/share/siril-spcc-database/osc_sensors'


def _sensor(path):
    if path.stat().st_size > 2 << 20:
        raise ValueError
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    rows = {r['channel']: r for r in data if r['type'] == 'OSC_SENSOR'}
    if set(rows) != {'RED', 'GREEN', 'BLUE'} or len({r['model'] for r in rows.values()}) != 1:
        raise ValueError
    return rows


def _options():
    """Discover installed response files. Profile IDs are never treated as paths."""
    items = {}
    for directory in _directories():
        for path in sorted(directory.glob('*.json')):
            try:
                label = _sensor(path)['RED']['model']
                if isinstance(label, str) and label:
                    items.setdefault('osc:'+path.stem, (label+' · 센서 응답', path))
            except (OSError, ValueError, TypeError, KeyError, RecursionError):
                continue
    root = Path(os.getenv('STARWEAVE_PROFILE_DIR', Path.home()/'Documents/StarWeave/profiles'))
    for path in sorted(root.glob('*.csv')):
        items['csv:'+path.stem] = (path.stem+' · 사용자 CSV', path)
    return items


def profiles():
    return {**_BASIC, **{key: value[0] for key, value in _options().items()}}


def suggest_profile(camera):
    def normalize(name):
        return re.sub('[^a-z0-9]', '', str(name).lower())
    model = normalize(camera or '')
    if len(model) >= 3:
        for key, label in profiles().items():
            name = label.split(' · ')[0]
            if key.startswith('osc:') and model in (normalize(name), normalize(name.partition(' ')[2])):
                return key
    return 'generic'


def whites():
    return {'flat_fnu': '일정한 Fν (AB 기준)', 'solar': '태양 온도 흑체 · 5772 K',
            'daylight': '6500 K 흑체'}


def _curve(nm, throughput):
    x, y = np.asarray(nm, float), np.asarray(throughput, float)
    if (x.ndim != 1 or y.shape != x.shape or len(x) < 5 or not np.isfinite([x, y]).all()
            or np.any(np.diff(x) <= 0.) or y.min() < 0. or y.max() > 1.00001):
        raise ValueError
    return np.interp(_GRID, x, y, left=0., right=0.)


def _response(profile):
    """Dimensionless detected photons per incident photon on the XP grid."""
    if profile == 'generic':
        # Deliberately approximate overlapping Bayer channel sensitivities.
        qe = np.exp(-.5*((_GRID[:, None]-[606., 540., 458.])/[41., 37., 32.])**2)
        qe *= np.interp(_GRID, [375., 405., 675., 725.], [0., 1., 1., 0.])[:, None]
        return qe, dict(profile=_BASIC[profile], approximate=True)
    if profile == 'broadband':
        qe = np.column_stack([np.interp(_GRID, [a-10, a, b, b+10], [0., 1., 1., 0.])
                              for a, b in ((600, 690), (505, 580), (405, 490))])
        return qe, dict(profile=_BASIC[profile], approximate=True)
    try:
        label, path = _options()[profile]
        detail = dict(profile=label, approximate=False, response_file=path.name)
        if profile.startswith('csv:'):
            if path.stat().st_size > 2 << 20:
                raise ValueError
            with path.open(encoding='utf-8-sig') as f:
                if [s.strip().lower() for s in f.readline().split(',')] != ['wavelength_nm','r','g','b']:
                    raise ValueError
                x, r, g, b = np.loadtxt(f, delimiter=',', unpack=True)
            qe = np.column_stack([_curve(x, y) for y in (r, g, b)])
        else:
            rows = _sensor(path)
            detail['response_source'] = str(rows['RED'].get('dataSource', ''))
            curves = []
            for key in ('RED', 'GREEN', 'BLUE'):
                wave = rows[key]['wavelength']
                unit = {'nm': 1., 'angstrom': .1, 'micrometer': 1e3, 'm': 1e9}[wave['units']]
                values = rows[key]['values']
                # Digitized plots occasionally contain percent values with
                # range=1, or small excursions at the edges. Constant factors
                # cancel per band when the white reference is normalized.
                y = np.asarray(values['value'], float)/float(values['range'])
                if 2. < y.max() <= 101.:
                    y /= 100.
                if y.min() < -.01 or y.max() > 1.01:
                    raise ValueError
                curves.append(_curve(np.asarray(wave['value'])*unit, np.clip(y, 0., 1.)))
            qe = np.column_stack(curves)
        if np.any(qe.max(axis=0) <= 0) or np.linalg.matrix_rank(qe) < 3:
            raise ValueError
        return qe, detail
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise ValueError('RGB 감도 자료를 확인하세요. CSV는 wavelength_nm,R,G,B와 0~1 응답값이 필요합니다.') from exc


def _synthetic(catalog, profile, white, check):
    if white not in whites():
        raise ValueError('백색 기준을 다시 선택하세요.')
    response, info = _response(profile)
    try:
        wavelengths = np.asarray(catalog['wavelength'], dtype=float)
        flux = np.asarray(catalog['flux'])
        ra, dec = (np.asarray(catalog[k], float) for k in ('ra', 'dec'))
        ids = np.asarray(catalog['source_id'])
        if (ra.ndim != 1 or dec.shape != ra.shape or ids.shape != ra.shape or
                not np.array_equal(wavelengths, _GRID) or flux.shape != (len(ra), len(_GRID))
                or flux.dtype.kind not in 'fiu'):
            raise ValueError
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError('Gaia XP 표본 스펙트럼과 좌표, 336~1020 nm의 2 nm 간격을 확인하세요.') from exc
    # Trapezoid quadrature of detected photon counts in each passband.
    weights = response * (_GRID*2.)[:, None]
    weights[[0, -1]] *= .5
    lam = _GRID/550.
    if white == 'flat_fnu':
        reference = lam**-2
    else:
        temperature = 5772. if white == 'solar' else 6500.
        reference = lam**-5 / np.expm1(1.438776877e7/(_GRID*temperature))
    weights /= reference @ weights
    rgb = np.empty((len(ra), 3))
    for i in range(0, len(ra), 2048):
        check()
        block = flux[i:i+2048].astype(float)
        # Weak negative XP measurements are noise. Keep their sign unless
        # the total signal is itself dominated by negative or missing samples.
        with np.errstate(invalid='ignore', over='ignore'):
            counts = block @ weights
            negative = np.minimum(block, 0.) @ weights
            bad = (~np.isfinite(counts) | (counts <= 0.) | (negative < -.05*counts)).any(axis=1)
        counts[bad] = np.nan
        rgb[i:i+len(block)] = counts
    valid = np.isfinite(rgb).all(axis=1) & np.isfinite(ra) & (abs(dec) <= 90.)
    indices = np.flatnonzero(valid)
    uniq = np.unique(ids[indices], return_index=True)[1]
    use = indices[uniq]
    info.update(profile_id=profile, white=whites()[white], white_id=white, catalog_rows=len(ra),
                spectra=len(use), wavelength_nm=[336, 1020, 2])
    return np.column_stack((ra[use], dec[use])), rgb[use], info


def _positions(wcs, world, image, sky):
    try:
        positions = wcs.celestial.all_world2pix(world, 0, ra_dec_order=True, quiet=True)
        if positions.shape != world.shape:
            raise ValueError
    except (ValueError, TypeError, RuntimeError, AttributeError, IndexError) as exc:
        raise ValueError('별의 좌표를 사진에 투영할 수 없습니다. 천구 좌표 해를 확인하세요.') from exc
    h, w = image.shape[:2]
    x, y = positions.T
    ok = (x > 10) & (x < w-11) & (y > 10) & (y < h-11)
    if sky is not None:
        ok[ok] &= sky[np.rint(y[ok]).astype(int), np.rint(x[ok]).astype(int)]
    pos, indices = positions[ok], np.flatnonzero(ok)
    if len(pos) > 1:
        # Catalog pairs within a core cannot supply independent photometry.
        good = cKDTree(pos).query(pos, k=2)[0][:, 1] > 4.
        pos, indices = pos[good], indices[good]
    return pos, indices


def _aperture(image, sky, x0, y0):
    """Recenter on a joint peak and sum signed flux through one RGB aperture."""
    x, y = int(round(x0)), int(round(y0))
    h, w = image.shape[:2]
    margin = min(25, x, y, w-1-x, h-1-y)
    box = np.s_[y-margin:y+margin+1, x-margin:x+margin+1]
    patch = image[box].astype(np.float64)
    valid = np.isfinite(patch).all(axis=2)
    if sky is not None:
        valid &= sky[box]
    if not valid[margin-5:margin+6, margin-5:margin+6].all():
        return None
    lum = patch.mean(axis=-1)
    smooth = cv2.GaussianBlur(lum, (5, 5), .82)
    window = smooth[margin-5:margin+6, margin-5:margin+6]
    py, px = np.unravel_index(window.argmax(), window.shape)
    if min(px, py) == 0 or max(px, py) == 10:
        return None
    px, py = int(px-5), int(py-5)
    axis = np.arange(-margin, margin+1, dtype=float)
    yy, xx = axis[:, None], axis[None, :]
    distance = np.hypot(xx-px, yy-py)
    outer = (distance > 7.) & (distance <= 12.) & valid
    if outer.sum() < 70:
        return None
    local = lum[outer]
    base = np.median(local)
    noise = max(1e-35, 1.4826*np.median(abs(local-base)))
    peak = lum[py+margin, px+margin]-base
    if peak < 7.*noise:
        return None
    # The area above half-maximum gives a first sigma even with broad PSFs.
    area = np.count_nonzero((distance < 7.) & (lum > base+.5*peak))
    sigma = max(.85, np.sqrt(area/(2.*np.pi*np.log(2.))))
    core = distance < np.clip(2.7*sigma, 3., 12.)
    if not valid[core].all():
        return None
    weight = np.maximum(lum[core]-base-1.5*noise, 0.)
    if weight.sum() < 2.4*peak:
        return None
    weight /= weight.sum()
    coords = np.argwhere(core)[:, ::-1] - margin
    cx, cy = center = weight @ coords
    delta = coords-center
    eig = np.linalg.eigvalsh((delta.T * weight) @ delta)
    if eig[0] < .24 or eig[1] > 4.*eig[0] or np.hypot(cx-px, cy-py) > 1.85:
        return None
    size = np.sqrt(eig.mean())
    # With a noisy sky an oversized aperture mainly adds background and
    # neighboring stars. Expand only for high-SNR cores with useful wings.
    radius = np.clip((2.3+min(peak/(210.*noise), 1.2))*size, 2.45, 13.)
    r = np.hypot(xx-cx, yy-cy)
    aperture = r < radius+.5
    ring = (r > radius+max(2., size)) & (r <= min(max(9., radius*2.+2.), margin-1))
    if not valid[aperture].all() or ring.sum() < 55 or np.mean(valid[ring]) < .9:
        return None
    ring &= valid
    annulus = patch[ring]
    bg = np.median(annulus, axis=0)
    mad = np.maximum(1.4826*np.median(abs(annulus-bg), axis=0), peak*1e-7)
    clean = ((abs(annulus-bg) < 3.5*mad).all(axis=1))
    if np.mean(clean) < .7:
        return None
    bg = np.median(annulus[clean], axis=0)
    signal = patch[aperture]-bg
    peaks = signal.max(axis=0)
    flat = np.sum(signal >= peaks*.998, axis=0)
    if np.any((peaks < 4.*mad) | (flat > 3)):
        return None
    # Reject a secondary core or a companion contaminating the aperture.
    halo = (r > max(2.75*size, 3.)) & (r < radius+1.) & valid
    if np.any(lum[halo]-base > .31*peak+4.*noise):
        return None
    fraction = np.minimum(1., radius+.5-r[aperture])
    flux = fraction @ signal
    area = fraction.sum()
    err = np.sqrt(area*(1.+1.6*area/clean.sum()))*mad
    if not np.all(flux > 9.*err):
        return None
    return np.array([cx+x, cy+y]), flux


def _measure(image, sky, pos, check):
    centers, measured, indices, distances = [], [], [], []
    for i, (x, y) in enumerate(pos):
        if not i % 16:
            check()
        hit = _aperture(image, sky, x, y)
        if hit is not None:
            center, flux = hit
            centers.append(center)
            measured.append(flux)
            indices.append(i)
            distances.append(np.linalg.norm(center-pos[i]))
    if len(centers) < _MIN:
        raise ValueError(f'하늘에서 측광 가능한 별이 {len(centers)}개입니다. {_MIN}개 이상 필요합니다.')
    distances = np.asarray(distances)
    centers = np.asarray(centers)
    # Exclude accidental field-star alignments and multiple associations.
    cutoff = np.clip(3.*np.median(distances), 1.75, 4.5)
    good = (distances <= cutoff) & (cKDTree(centers).query(centers, k=2)[0][:, 1] > 3.)
    if good.sum() < _MIN or np.median(distances[good]) > 2.8:
        raise ValueError('별 위치의 일치도가 낮습니다. 좌표 해와 초점을 확인하세요.')
    return centers[good], np.asarray(measured)[good], np.asarray(indices)[good], distances[good]


def _input(image, sky):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('분광 색 보정에는 선형 RGB 사진이 필요합니다.')
    if sky is not None:
        sky = np.asarray(sky, bool)
        if sky.shape != image.shape[:2]:
            raise ValueError('하늘 마스크와 영상의 크기가 다릅니다.')
    return image, sky


def candidate_indices(image, wcs, ra, dec, sky=None, limit=160, check=lambda: None):
    """Indices of usable stars for a subsequent XP request. No color selection."""
    check()
    image, sky = _input(image, sky)
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    if ra.ndim != 1 or ra.shape != dec.shape or limit < _MIN:
        raise ValueError('별 위치 목록과 분광 조회 개수를 확인하세요.')
    pos, idx = _positions(wcs, np.column_stack((ra, dec)), image, sky)
    rng = np.random.default_rng(919)
    draw = rng.permutation(len(pos))[:8000]
    centers, counts, kept, dist = _measure(image, sky, pos[draw], check)
    indices = idx[draw[kept]]
    if len(indices) <= limit:
        return indices
    # Prefer moderate flux and accurate coordinates without concentrating
    # samples in one bright or particularly dense corner of the sky.
    rank = rankdata(counts[:, 1])/len(counts)
    poor = (rank < .12) | (rank > .89) | (dist > max(.8, np.median(dist)*2.5))
    x, y = np.floor(centers*6/image.shape[1::-1]).astype(int).T
    bins = y*6+x
    times = np.zeros(36, int)
    priority = np.empty(len(indices), int)
    for i in np.argsort(poor, kind='stable'):
        priority[i] = times[bins[i]]
        times[bins[i]] += 1
    order = np.lexsort((priority, poor))
    check()
    return indices[order[:limit]]


def _colors(rgb):
    return np.log(rgb[:, [0, 2]])-np.log(rgb[:, 1:2])


def _fit_colors(residual):
    """Joint clipping: the same stars must support both color gains."""
    good = np.ones(len(residual), bool)
    for _ in range(4):
        center = np.median(residual[good], axis=0)
        dev = residual-center
        sigma = 1.4826*np.median(abs(dev[good]), axis=0)
        mask = np.linalg.norm(dev/np.clip(sigma, .022, .18), axis=1) < 3.45
        if mask.sum() < max(7, .58*len(residual)):
            raise ValueError('측정된 별 색이 서로 일치하지 않습니다. 필터와 센서 감도를 확인하세요.')
        if np.array_equal(mask, good):
            break
        good = mask
    return np.median(residual[good], axis=0), good


def _rank(x, y):
    a, b = rankdata(x), rankdata(y)
    a -= a.mean()
    b -= b.mean()
    return float((a@b)/max(1e-30, np.linalg.norm(a)*np.linalg.norm(b)))


def fit(image, wcs, catalog, sky=None, profile='generic', white='flat_fnu', check=lambda: None):
    """Return relative gains and measured zero-based star coordinates, or reject."""
    check()
    image, sky = _input(image, sky)
    world, model, info = _synthetic(catalog, profile, white, check)
    if len(world) < _MIN:
        raise ValueError(f'유효한 Gaia XP 스펙트럼이 {_MIN}개 이상 필요합니다.')
    pos, idx = _positions(wcs, world, image, sky)
    bright = np.argsort(-model[idx, 1])[:8000]
    centers, measured, kept, dist = _measure(image, sky, pos[bright], check)
    expected = model[idx[bright[kept]]]
    check()
    predicted, observed = _colors(expected), _colors(measured)
    residual = predicted-observed
    # Hold back a deterministic fifth before fitting or clipping by color.
    ntest = max(3, len(centers)//5)
    test, train = np.split(np.random.default_rng(206).permutation(len(centers)), [ntest])
    correction, accepted = _fit_colors(residual[train])
    held = np.max(abs(residual[test]-correction), axis=1)
    validation = float(np.median(held))
    before = float(np.median(np.max(abs(residual[test]), axis=1)))
    if validation > .20 or np.mean(held < .32) < .60:
        raise ValueError('검증용 별의 색 차이가 큽니다. 하늘의 위치와 카메라 응답을 확인하세요.')
    color_rank = _rank(predicted[:, 0]-predicted[:, 1], observed[:, 0]-observed[:, 1])
    light_rank = _rank(expected[:, 1], measured[:, 1])
    span = np.ptp(np.percentile(predicted[:, 0]-predicted[:, 1], [10, 90]))
    if (span > .26 and color_rank < .35) or max(color_rank, light_rank) < .42:
        raise ValueError('사진과 XP 스펙트럼의 별 색 또는 밝기 순서가 일치하지 않습니다.')
    # Validation is complete. Refit on all clean data for the published gains.
    correction, good = _fit_colors(residual)
    if good.sum() < _MIN:
        raise ValueError(f'이상치를 제외하면 측광에 사용할 별이 {_MIN}개보다 적습니다.')
    width = 1.4826*np.median(abs(residual[good]-correction), axis=0)
    scatter = float(width.max())
    gains = float(np.exp(correction[0])), 1., float(np.exp(correction[1]))
    if scatter > .18 or min(gains) < .2 or max(gains) > 5.:
        raise ValueError('보정 배율 또는 별 색의 잔차가 지나치게 큽니다. 선형 RGB 원본을 확인하세요.')
    info.update(method='Gaia XP 광자 가중 분광 적분과 RGB 공통 구경 측광',
                matches=int(good.sum()), scatter=scatter, scatter_mag=float(2.5/np.log(10.)*scatter),
                scatter_ln_rg_bg=width.tolist(), held_out=ntest, held_out_median=validation,
                held_out_before=before,
                held_out_metric='median max absolute ln(R/G), ln(B/G) prediction error before refit',
                held_out_median_mag=float(2.5/np.log(10.)*validation),
                held_out_before_mag=float(2.5/np.log(10.)*before),
                training_inliers=int(accepted.sum()), measured=len(measured), projected=len(pos),
                rejected=int((~good).sum()), position_median_px=float(np.median(dist[good])),
                color_rank=color_rank, brightness_rank=light_rank, gains=list(gains))
    check()
    return Result(gains, centers[good], info)
