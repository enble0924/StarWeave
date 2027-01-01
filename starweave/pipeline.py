"""Cancellable, local processing for the desktop and Python applications."""
from __future__ import annotations

from dataclasses import dataclass, field
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Callable
import shutil
import tempfile
import time

import numpy as np

from . import __version__, formats, foreground, registration, quality, trails
from .integration import align_to_file, flux_gain, integrate, largest_rectangle, noise_estimate
from .products import write_products
from .terrain import horizon, sky_mask
from .ridge import refine, record_boundary, flag_shifted


class Cancelled(InterruptedError):
    pass


@dataclass
class Options:
    lights: list[Path]
    output: Path
    darks: list[Path] = field(default_factory=list)
    flats: list[Path] = field(default_factory=list)
    biases: list[Path] = field(default_factory=list)
    reference: Path | None = None
    mode: str = 'auto'
    method: str = 'auto'
    crop: bool = False
    preview_sink: Callable | None = field(default=None, repr=False)
    screen: bool = True
    trails: bool = True
    ridge_points: tuple = ()
    protect_objects: bool = True


@dataclass
class _Light:
    path: Path
    meta: dict
    stars: registration.StarField
    ridge: np.ndarray | None
    noise: float
    record: dict


def _inputs(opts):
    if opts.mode not in ('auto', 'sky', 'landscape') or opts.method not in ('auto', 'mean', 'median', 'clip'):
        raise ValueError('사진 유형과 합성 방식을 확인하세요.')
    lights = [Path(p).resolve() for p in opts.lights]
    if len(lights) < 2:
        raise ValueError('같은 하늘을 촬영한 라이트가 2장 이상 필요합니다.')
    if opts.method == 'clip' and len(lights) < 3:
        raise ValueError('시그마 클리핑은 라이트가 3장 이상 필요합니다.')
    seen = set()
    for path in lights + [Path(p).resolve() for group in (opts.darks, opts.flats, opts.biases) for p in group]:
        if path in seen:
            raise ValueError(f'같은 사진이 중복 지정되었습니다. {path.name}')
        if not path.is_file():
            raise ValueError(f'파일을 찾을 수 없습니다. {path}')
        seen.add(path)
    reference = Path(opts.reference).resolve() if opts.reference is not None else None
    if reference is not None and reference not in lights:
        raise ValueError('기준 사진을 라이트 목록에서 선택하세요.')
    if len(opts.ridge_points):
        if reference is None or opts.mode != 'landscape':
            raise ValueError('능선을 지정한 경우 기준 사진과 풍경 + 하늘을 선택하세요.')
        refine(None, (128, 128), opts.ridge_points)  # validate before decoding large RAWs
    return lights, reference


def _compatible(a, b):
    formats.validate_compatible(a, b)
    if a.get('orientation',0) != b.get('orientation',0):
        raise ValueError('카메라 촬영 방향이 다릅니다. 같은 방향으로 촬영한 사진을 선택하세요.')
    for key, label, tolerance in (('iso', 'ISO', .01), ('gain', '게인', .01),
                                  ('exposure', '노출 시간', .01), ('focal_length', '초점거리', .02),
                                  ('aperture', '조리개', .02)):
        u, v = a.get(key), b.get(key)
        if u is not None and v is not None and abs(u-v) > tolerance * max(u, v):
            raise ValueError(f'{label} 차이 ({u:g} / {v:g}) · 같은 촬영 조건끼리 합쳐 주세요.')
    for key, label in (('filter', '필터'), ('dtype', '픽셀 형식')):
        if a.get(key) and b.get(key) and a[key] != b[key]:
            raise ValueError(f'{label} 정보가 다릅니다. 같은 조건의 사진을 선택하세요.')


def _group(lights, requested):
    """Group independently of input order. Unknown tags must not bridge filters."""
    groups = []
    fields = ('iso', 'gain', 'exposure', 'focal_length', 'aperture', 'filter', 'camera')
    order = sorted(lights, key=lambda f: (f.path != requested, -sum(f.meta.get(k) is not None for k in fields)))
    for light in order:
        for meta, group in groups:
            try:
                _compatible(meta, light.meta)
            except ValueError:
                continue
            for key in fields:
                if meta.get(key) is None:
                    meta[key] = light.meta.get(key)
            group.append(light)
            break
        else:
            groups.append((light.meta.copy(), [light]))
    meta, group = groups[0] if requested else max(groups, key=lambda item: len(item[1]))
    selected = {f.path for f in group}
    for f in lights:
        if f.path not in selected:
            try:
                _compatible(meta, f.meta)
            except ValueError as exc:
                f.record.update(status='제외', reason=str(exc))
            else:
                f.record.update(status='제외', reason='다른 촬영 조건 묶음에 속한 사진입니다.')
    return [f for f in lights if f.path in selected]


def _load(path, calibration, first_meta=None):
    frame = formats.read(path)
    if first_meta is not None:
        _compatible(first_meta, frame.meta)
        if frame.meta.get('kind') == 'raw':
            frame.meta['white_balance'] = first_meta['white_balance']
    data = formats.calibrate(frame, calibration)
    frame.meta['output_shape'] = list(data.shape)
    return data, frame.meta


def _choose(lights, requested):
    if requested is not None:
        return next(light for light in lights if light.path == requested)
    widths = np.array([max(.5, f.stars.fwhm) for f in lights])
    counts = np.array([len(f.stars.xy) for f in lights], float)
    # Near-equivalent, sharp frames near the middle minimize the largest drift.
    central = np.abs(np.linspace(-1., 1., len(lights)))
    score = np.minimum(counts/np.median(counts), 1.5)**.55 / widths / (1+.25*central)
    score *= np.array([.5 + getattr(f, 'record', {}).get('quality', 90)/180 for f in lights])
    return lights[int(np.argmax(score))]


def _alignments(candidates, requested, notify):
    """If the sharpest frame is isolated, try different pointings before giving up."""
    ref = _choose(candidates, requested)
    best = None
    tried = set()
    for attempt in range(min(3, len(candidates))):
        tried.add(ref.path)
        results = {}
        missed = []
        for i, light in enumerate(candidates):
            if light is ref:
                continue
            notify(34 + attempt + i/len(candidates), f'기준 별 대조 중  ·  {light.path.name}')
            try:
                shape = ref.meta.get('output_shape',ref.meta['shape'])
                results[light.path] = registration.register(ref.stars, light.stars, tuple(shape[:2]))
            except ValueError as exc:
                results[light.path] = str(exc)
                if light.path not in tried:
                    missed.append(light)
        score = sum(not isinstance(a, str) for a in results.values())
        if best is None or score > best[0]:
            best = score, ref, results
        if requested or not missed or score + 1 > len(candidates) / 2:
            break
        ref = _choose(missed, None)
    return best[1:]


def stack(opts: Options, progress=None, cancelled=None):
    lights, requested = _inputs(opts)
    output = Path(opts.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cancelled = cancelled or (lambda: False)

    def check():
        if cancelled():
            raise Cancelled('스태킹을 취소했습니다.')

    def notify(percent, message, record=None):
        check()
        if progress:
            progress(int(percent), message, dict(record) if record is not None else None)

    notify(0, '원본과 보정 프레임 확인 중')
    # Nothing is published until all files have been written successfully.
    with tempfile.TemporaryDirectory(prefix='.starweave-', dir=output) as workdir:
        work = Path(workdir)
        try:
            calibration = formats.prepare_calibration(opts.darks, opts.flats, opts.biases, work,
                                                       lambda s: notify(2, s), cancelled)
        except InterruptedError as exc:
            raise Cancelled('스태킹을 취소했습니다.') from exc
        good, records = [], []
        stationary = foreground.Stationary()
        total = len(lights)
        for i, path in enumerate(lights):
            record = dict(path=str(path), status='분석 중')
            records.append(record)
            pct = 4+30*i/total
            notify(pct, f'별 찾는 중  {i+1}/{total}  ·  {path.name}', record)
            try:
                data, meta = _load(path, calibration)
                record.update(exposure=meta.get('exposure'), focal_length=meta.get('focal_length'),
                              iso=meta.get('iso'), filter=meta.get('filter'))
                check()
                ridge = horizon(data, opts.mode)
                if len(opts.ridge_points):
                    outline = refine(ridge, data.shape, opts.ridge_points)
                    # Edits use tripod coordinates, never the stellar transform.
                    # Other frames may lose sky to a shifted foreground. Exclude
                    # either silhouette there rather than warp ground onto stars.
                    ridge = (outline if path == requested or ridge is None
                             else np.minimum(ridge, outline))
                if opts.mode == 'landscape' and ridge is None:
                    raise ValueError('뚜렷한 지면 경계를 찾지 못했습니다. 사진 유형을 확인하세요.')
                stars = registration.detect(data, sky_mask(data.shape, ridge))
                if len(stars.xy) < 8:
                    raise ValueError('정렬할 별을 8개 이상 찾지 못했습니다.')
                noise = noise_estimate(data, ridge)
                record.update(quality.measure(data, stars, ridge))
                if opts.protect_objects and ridge is not None:
                    stationary.add(data, ridge)
                record.update(stars=len(stars.xy), fwhm=float(stars.fwhm), noise=noise,
                              terrain=ridge is not None, status='분석 완료')
                good.append(_Light(path, meta, stars, ridge, noise, record))
            except ValueError as exc:
                if path == requested or len(lights) == 2:
                    raise ValueError(f'{path.name} · {exc}') from exc
                record.update(status='제외', reason=str(exc))
            finally:
                data = None
            notify(4+30*(i+1)/total, f"{path.name}  ·  {record.get('reason', record['status'])}", record)
        if good:
            good = _group(good, requested)
            for r in records:
                if 'reason' in r:
                    notify(34, r['reason'], r)
        if len(good) < 2:
            reason = next((r['reason'] for r in records if 'reason' in r), '')
            raise ValueError(f'합칠 수 있는 라이트가 2장 미만입니다. {reason}')
        # A majority vote prevents a single false horizon from limiting an
        # entire deep-sky sequence. Respect an explicitly chosen reference.
        landscape = (sum(f.ridge is not None for f in good) > len(good)/2 if requested is None
                     else next(f for f in good if f.path == requested).ridge is not None)
        candidates = [f for f in good if (f.ridge is not None) == landscape]
        for f in good:
            if (f.ridge is not None) != landscape:
                f.record.update(status='제외', reason='다른 사진과 지면 감지 결과가 다릅니다. 사진 유형을 확인하세요.')
                notify(34, f.record['reason'], f.record)
        chosen = next((i for i, f in enumerate(candidates) if f.path == requested), None)
        decisions = quality.assess([f.record for f in candidates], reference=chosen)
        selected = []
        for light, decision in zip(candidates, decisions):
            rec = light.record
            rec.update(decision)
            rec['screened_out'] = bool(opts.screen and decision['reject'] and light.path != requested)
            if rec['screened_out']:
                rec.update(status='제외', reason=rec['warning'])
            else:
                selected.append(light)
            notify(34, f"{light.path.name}  ·  품질 {rec['quality']}  {rec['warning']}", rec)
        if len(selected) < 2:
            raise ValueError('하늘 영역과 품질이 맞는 사진이 부족합니다. 사진 유형과 품질 자동 선별을 확인하세요.')
        candidates = selected
        ref, alignments = _alignments(candidates, requested, notify)
        reference, _ = _load(ref.path, calibration, ref.meta)
        h, w = reference.shape[:2]
        if landscape:
            flag_shifted(candidates,h)
        protect = bool(landscape and opts.protect_objects)
        guide = fixed = None
        if protect:
            notify(36, '기준 사진에서 나무와 건물 윤곽 확인 중')
            guide = stationary.guide(reference, ref.ridge, check)
            fixed = foreground.detect(reference, ref.ridge, check, guide)
            ref.record['foreground_pixels'] = int(np.count_nonzero(fixed))
        del stationary
        cache = work/'registered.bin'
        mask = work/'weights.bin'
        feather = opts.method == 'auto'
        # A change in the sky/ground boundary must not crop off the entire
        # foreground. Track camera footprints separately from sample counts.
        overlap = np.ones((h, w), bool) if landscape and opts.crop else None
        needed = sum(not isinstance(a, str) for a in alignments.values()) * (reference.nbytes + h*w*int(feather))
        needed += 3*reference.nbytes + (16 << 20)
        if shutil.disk_usage(work).free < needed:
            raise OSError(f'정렬과 저장에 약 {needed/1e9:.1f} GB가 필요합니다. 저장 폴더를 변경하거나 장수를 줄여 주세요.')
        matched = [ref]
        ref.record.update(status='기준', matches=len(ref.stars.xy), rms=0., gain=1.,
                          matrix=np.eye(3).tolist(), offset=[0.]* (reference.shape[2] if reference.ndim == 3 else 1))
        notify(37, f'기준 사진  ·  {ref.path.name}', ref.record)
        with cache.open('wb') as stream, (mask.open('wb') if feather else nullcontext()) as alpha:
            for i, light in enumerate(candidates):
                if light is ref:
                    continue
                rec = light.record
                pct = 37+32*i/len(candidates)
                notify(pct, f'별 정렬 중  ·  {light.path.name}', rec)
                try:
                    alignment = alignments[light.path]
                    if isinstance(alignment, str):
                        raise ValueError(alignment)
                    correction = registration.fit_residual(alignment, (h, w))
                    gain = flux_gain(ref.stars, light.stars, alignment)
                    check()
                    if shutil.disk_usage(work).free < 4*reference.nbytes + 16*1024**2:
                        raise OSError('저장 공간이 부족합니다. 출력 폴더를 다른 드라이브로 변경하세요.')
                    data, _ = _load(light.path, calibration, ref.meta)
                    objects = foreground.detect(data, light.ridge, check, guide) if protect else None
                    rec['foreground_pixels'] = int(np.count_nonzero(objects))
                    footprint = np.empty_like(overlap) if overlap is not None else None
                    offset, differential = align_to_file(data, reference, alignment.matrix, correction,
                                                          light.ridge if landscape else None, ref.ridge,
                                                          gain, stream, alpha, check, footprint, objects, fixed)
                    if overlap is not None:
                        overlap &= footprint
                    rec.update(status='정렬 완료', matches=int(alignment.matches), rms=float(alignment.rms),
                               matrix=alignment.matrix.tolist(), gain=gain, offset=offset,
                               differential_sky=differential,
                               residual=correction.report if correction is not None else None)
                    matched.append(light)
                except ValueError as exc:
                    stream.seek((len(matched)-1)*reference.nbytes)
                    stream.truncate()
                    if alpha is not None:
                        alpha.seek((len(matched)-1)*h*w)
                        alpha.truncate()
                    rec.update(status='제외', reason=str(exc))
                finally:
                    data = objects = None
                notify(pct, f"{light.path.name}  ·  {rec.get('reason', rec['status'])}", rec)
        n = len(matched)
        if n < 2:
            raise ValueError('기준 사진과 정렬되는 라이트가 없습니다. 같은 대상을 촬영한 연속 사진을 선택하세요.')
        if opts.method == 'clip' and n < 3:
            raise ValueError('정렬 후 시그마 클리핑에 필요한 3장이 남지 않았습니다. 평균이나 자동 선택을 사용하세요.')
        method = opts.method if opts.method != 'auto' else ('clip' if n >= 5 else 'mean')
        noise = np.array([f.noise*f.record['gain'] for f in matched])
        weights = np.ones(n)
        if opts.method == 'auto':
            widths = np.maximum(.5, [f.stars.fwhm for f in matched])
            weights = np.clip((np.median(noise)/noise)**2 * np.median(widths)/widths, .2, 3.)
        weights /= weights.sum()
        for light, weight in zip(matched, weights):
            light.record.update(weight=float(weight), status='기준' if light is ref else '합산')
            notify(69, f'사진 {n}장 합산 준비', light.record)
        active = opts.trails and n >= 3
        tracks = None
        trail_map = None
        trail_counts = np.zeros(n, np.int64)
        if active:
            def scan(fraction):
                notify(70+5*fraction, f'하늘의 일시적인 궤적 찾는 중  ·  {fraction:.0%}')
            tracks = trails.detect(cache, reference, ref.ridge, n, scan)
            if not any(tracks):
                tracks = None
            else:
                trail_map = np.zeros((h,w), np.int32)
        def tick(fraction):
            start = 75 if active else 70
            notify(start+(92-start)*fraction, f'정렬된 사진 {n}장 합산 중  ·  {fraction:.0%}')
        with (mask.open('rb') if feather else nullcontext()) as alpha:
            final, coverage, rejected = integrate(cache, reference, ref.ridge, weights, np.median(noise),
                                                 method, tick, alpha, tracks, trail_counts, trail_map, fixed)
        cache.unlink()
        for i, light in enumerate(matched):
            light.record.update(trail_pixels=int(trail_counts[i]), trail_segments=tracks[i] if tracks else [])
            if trail_counts[i]:
                notify(92, f'{light.path.name}  ·  궤적 {trail_counts[i]:,}픽셀 제외', light.record)
        bounds = (0, 0, w, h)
        if opts.crop:
            notify(93, '공통 영역 계산 중')
            if overlap is None:
                overlap = coverage == n
            else:
                land = np.arange(h)[:, None] >= ref.ridge[None, :] - max(4., h*.005)
                overlap |= land
                if fixed is not None:
                    overlap |= fixed
                overlap &= coverage > 0
            bounds = largest_rectangle(overlap)
        x0, y0, x1, y1 = bounds
        crop = np.s_[y0:y1, x0:x1]
        cropped_trails = trail_map[crop] if trail_map is not None else None
        notify(95, '선형 FITS · 16비트 TIFF · 미리보기 저장 중')
        exposures = [f.meta.get('exposure') for f in matched]
        info = dict(version=__version__, total=total, used=n, reference=str(ref.path),
                    reference_meta=ref.meta, landscape=landscape, method=method, requested_method=opts.method,
                    total_exposure_s=sum(exposures) if all(exposures) else None, bounds=bounds,
                    frames=records, calibration={k:[str(Path(p).resolve()) for p in getattr(opts, k)]
                                                for k in ('darks', 'flats', 'biases')},
                    feather=feather, protect_objects=protect,
                    screening=opts.screen, screened_out=sum(r.get('screened_out', False) for r in records),
                    trails=opts.trails, trail_detection=active, trail_frames=int(np.count_nonzero(trail_counts)),
                    trail_samples=int(trail_counts.sum()),
                    trail_samples_in_output=int(cropped_trails.sum()) if cropped_trails is not None else 0,
                    trail_coordinates='x0,y0,x1,y1,radius in uncropped reference pixels. Counts before crop.',
                    normalisation='Single star-flux gain and per-channel sky offsets. Optional validated smooth differential sky for landscapes.',
                    processing_seconds=round(time.perf_counter()-started, 2))
        if landscape:
            record_boundary(info, ref.ridge, opts.ridge_points)
        result = work/'complete'
        result.mkdir()
        write_products(result, final[crop], reference[crop], coverage[crop], rejected[crop], info, check,
                       cropped_trails, fixed[crop] if fixed is not None else None)
        if opts.preview_sink:
            from .display import full_preview
            notify(98, '원본 크기 비교용 화면 준비 중')
            levels = info['preview']['black'], info['preview']['white']
            for idx, image in enumerate((reference[crop], final[crop]), 1):
                try:
                    opts.preview_sink(idx, full_preview(image, levels, check))
                except MemoryError:
                    break  # Saved previews still work on memory-constrained systems.
            if cropped_trails is not None and info['trail_samples_in_output']:
                try:
                    opts.preview_sink(3, (cropped_trails > 0).astype(np.uint8))
                except MemoryError:
                    pass
        check()
        dest = output/datetime.now().strftime('StarWeave_%Y%m%d_%H%M%S_%f')
        result.rename(dest)
    if progress:
        progress(100, f'스태킹 완료  ·  {total}장 중 {n}장 사용', None)
    return dict(directory=str(dest), preview=str(dest/'stack.png'), before=str(dest/'reference.png'),
                tiff=str(dest/'stack_16bit.tif'), fits=str(dest/'stack.fits'), report=str(dest/'report.json'),
                used=n, total=total, reference=str(ref.path))
