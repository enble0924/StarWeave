"""Linear frame I/O, sensor-domain master calibration and Bayer interpolation.

Raw mosaics remain in visible sensor coordinates, regardless of EXIF orientation.
RAW color is camera RGB multiplied by the as-shot white balance, with no
gamma, auto brightness, gamut conversion or stretch. FITS/TIFF retain their
native numeric units. Invalid samples are represented by NaN.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import warnings

import cv2
import numpy as np
import tifffile


_RAW = {".nef", ".nrw", ".arw", ".cr2", ".cr3", ".dng", ".raf", ".orf",
        ".rw2", ".pef", ".srw"}
_FITS = {".fit", ".fits", ".fts"}
SUPPORTED = _RAW | _FITS | {".tif", ".tiff"}
_BAYER = {"RGGB", "GBRG", "GRBG", "BGGR"}


@dataclass
class Frame:
    data: np.ndarray
    meta: dict


@dataclass
class Calibration:
    meta: dict
    dark: np.ndarray | None
    flat: np.ndarray | None
    bias: np.ndarray | None


def _positive(v, *, allow_zero=False):
    try:
        x = float(v[0]) / float(v[1]) if isinstance(v, tuple) else float(v)
        return x if (x > 0 or allow_zero and x == 0) and np.isfinite(x) else None
    except (TypeError, ValueError, IndexError, ZeroDivisionError):
        return None


def _metadata(kind, **values):
    return dict({"kind": kind, "exposure": None, "camera": None, "iso": None,
                 "cfa": None, "white_balance": None}, **values)


def _raw(path):
    import rawpy

    with rawpy.imread(str(path)) as raw:
        if (raw.raw_type != rawpy.RawType.Flat or raw.raw_pattern is None
                or raw.raw_pattern.shape != (2, 2) or raw.num_colors != 3):
            raise ValueError("현재 카메라 RAW는 2×2 RGB 베이어 센서만 지원합니다.")
        sizes = raw.sizes
        phase = [raw.raw_color(sizes.top_margin + y, sizes.left_margin + x)
                 for y in range(2) for x in range(2)]
        desc = raw.color_desc.decode("ascii")
        pattern = "".join(desc[i] for i in phase)
        if pattern not in _BAYER:
            raise ValueError("지원하지 않는 RAW 색상 필터 배열입니다.")
        black = [float(raw.black_level_per_channel[i]) for i in phase]
        white = raw.camera_white_level_per_channel
        saturation = [_positive(white[i]) if white else None for i in phase]
        saturation = [v or float(raw.white_level) for v in saturation]
        wb = [1., 1., 1.]
        wb_source = "unity"
        for name, gains in (("as-shot", raw.camera_whitebalance),
                            ("daylight", raw.daylight_whitebalance)):
            candidate = [_positive(gains[desc.index(c)]) for c in "RGB"]
            if all(candidate):
                wb = [g / candidate[1] for g in candidate]
                wb_source = name
                break
        shot = raw.other
        data = np.array(raw.raw_image_visible, dtype=np.float32, order="C", copy=True)
        meta = _metadata("raw", exposure=_positive(shot.shutter_speed),
                         iso=_positive(shot.iso_speed), cfa=pattern,
                         aperture=_positive(shot.aperture), focal_length=_positive(shot.focal_length),
                         black=black, white=saturation, white_balance=wb,
                         wb_source=wb_source, orientation=int(sizes.flip),
                         origin=[int(sizes.left_margin), int(sizes.top_margin)],
                         color="linear camera RGB after white balance")
    # The camera model is available as a TIFF tag on e.g. NEF/DNG, but not
    # on every RAW container. Read only that tag, never EXIF GPS or identity.
    try:
        with tifffile.TiffFile(path) as tf:
            model = tf.pages[0].tags.get(272)
            if model:
                meta["camera"] = str(model.value).strip()
    except (ValueError, OSError, IndexError, KeyError):
        pass
    return data, meta


def _history(meta, text):
    # Only flag actual processing history. Merely mentioning a display stretch
    # or an arbitrary filename must not reject a valid linear stack.
    steps = re.findall(r'(?im)^\s*(?:HISTORY\s+)?((?:histogram\s*transf\w*|asinh\s*stretch|'
                       r'generalized\s+hyperbolic\s+stretch|curves\s*transformation)\b)', text)
    if steps:
        meta['nonlinear_history'] = list(dict.fromkeys(steps))


def _stack_camera(path, header, shape, meta):
    """Pre-0.5 stacked files kept the reference camera only in report.json."""
    if (path.name.lower() != 'stack.fits' or meta.get('camera')
            or not str(header.get('CREATOR','')).startswith('StarWeave ')):
        return
    sibling = path.with_name('report.json')
    if sibling.is_symlink() or not sibling.is_file():
        return
    try:
        with sibling.open('rb') as f:
            data = f.read((8 << 20) + 1)
        if len(data) > 8 << 20:
            return
        report = json.loads(data.decode('utf-8-sig'))
        if (report['shape'] != list(shape) or 'StarWeave ' + report['version'] != header['CREATOR']
                or report['used'] != header['NCOMBINE'] or report['landscape'] != header['TERRAIN']):
            return
        ref = report['reference_meta']
        camera = ref.get('camera')
        if isinstance(camera, str) and 0 < len(camera) <= 128 and camera.isprintable():
            meta['camera'] = camera
            meta['camera_source'] = 'stack report'
            for k in ('focal_length', 'pixel_um'):
                if not meta.get(k):
                    meta[k] = _positive(ref.get(k))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError, RecursionError):
        return


def _fits(path):
    from astropy.io import fits

    # BLANK names a stored integer, including zero. Compare before BSCALE/BZERO
    # so a signed BLANK sentinel in a pseudo-unsigned FITS is never lost.
    with fits.open(path, memmap=False, do_not_scale_image_data=True) as hdus:
        images = [h for h in hdus if isinstance(h, (fits.PrimaryHDU, fits.ImageHDU,
                  fits.CompImageHDU)) and h.header.get("NAXIS", 0) >= 2]
        if not images:
            raise ValueError("FITS에 읽을 수 있는 영상이 없습니다.")
        hdu = images[0]
        header = hdus[0].header.copy()
        header.update(hdu.header)
        arr = hdu.data
        if arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = arr[0] if arr.shape[0] == 1 else np.moveaxis(arr, 0, -1)
        elif arr.ndim != 2 and not (arr.ndim == 3 and arr.shape[-1] == 3):
            raise ValueError("FITS는 흑백 한 장 또는 RGB 3채널 영상이어야 합니다.")
        scale = float(hdu.header.get("BSCALE", 1.))
        zero = float(hdu.header.get("BZERO", 0.))
        blank = hdu.header.get("BLANK") if arr.dtype.kind in "ui" else None
        data = np.empty(arr.shape, dtype=np.float32)
        for top in range(0, len(arr), 128):
            raw = arr[top:top+128]
            target = data[top:top+128]
            if scale == 1. and zero == 0.:
                target[:] = raw
            else:
                target[:] = raw.astype(np.float64)*scale+zero
            if blank is not None:
                target[raw == blank] = np.nan
        pattern = None
        if data.ndim == 2 and header.get("BAYERPAT"):
            tag = str(header["BAYERPAT"]).replace(" ", "").upper()
            if tag not in _BAYER:
                raise ValueError("지원하지 않는 FITS 베이어 패턴입니다.")
            dx, dy = int(header.get("XBAYROFF", 0)), int(header.get("YBAYROFF", 0))
            pattern = "".join(tag[2*((y+dy) % 2)+(x+dx) % 2]
                              for y in range(2) for x in range(2))
        exposure = _positive(header.get("EXPTIME", header.get("EXPOSURE")))
        meta = _metadata("fits", exposure=exposure, cfa=pattern,
                         camera=str(header.get("INSTRUME", "")).strip() or None,
                         filter=str(header.get("FILTER", "")).strip() or None,
                         focal_length=_positive(header.get("FOCALLEN")),
                         iso=_positive(header.get("ISOSPEED", header.get("ISO"))),
                         gain=_positive(header.get("GAIN"), allow_zero=True),
                         binning=[int(header.get(k, 1)) for k in ("XBINNING", "YBINNING")],
                         color="native FITS samples", image_hdu=hdus.index_of(hdu))
        meta['pixel_um'] = _positive(header.get('XPIXSZ'))
        _stack_camera(path, header, data.shape, meta)
        _history(meta,str(header.get('HISTORY','')))
        if header.get('SWSTRCH') is True:
            meta['nonlinear_history'] = ['이전 단계의 밝기 변환']
    return data, meta


def _tiff(path):
    with tifffile.TiffFile(path) as tf:
        if len(tf.pages) != 1:
            raise ValueError("여러 페이지가 있는 TIFF는 각각 한 장씩 저장해 주세요.")
        page = tf.pages[0]
        if page.photometric not in (tifffile.PHOTOMETRIC.MINISBLACK, tifffile.PHOTOMETRIC.RGB):
            raise ValueError("TIFF는 일반 흑백 또는 RGB 영상만 지원합니다.")
        if ((page.photometric == tifffile.PHOTOMETRIC.MINISBLACK and page.samplesperpixel != 1)
                or (page.photometric == tifffile.PHOTOMETRIC.RGB and page.samplesperpixel not in (3, 4))):
            raise ValueError("TIFF 채널 구성을 확인해 주세요.")
        try:
            data = page.asarray()
            if page.planarconfig == tifffile.PLANARCONFIG.SEPARATE:
                data = np.moveaxis(data, 0, -1)
        except (ValueError, KeyError) as exc:
            # LZW-compressed TIFF may need a codec not installed with tifffile.
            # OpenCV is a fallback only if precision and geometry are unchanged.
            if page.dtype not in (np.dtype("uint16"), np.dtype("uint8")):
                raise ValueError("TIFF 압축을 해제한 뒤 다시 열어 주세요.") from exc
            data = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            expected = (page.imagelength, page.imagewidth)
            if (data is None or data.dtype != page.dtype or data.shape[:2] != expected
                    or (1 if data.ndim == 2 else data.shape[-1]) != page.samplesperpixel):
                raise ValueError("TIFF를 원래 정밀도로 읽을 수 없습니다. 무압축으로 저장하세요.") from exc
            if data.ndim == 3:
                data = data[..., [2, 1, 0, 3] if data.shape[-1] == 4 else [2, 1, 0]]
        if data.dtype.kind not in "uif":
            raise ValueError("실수형 또는 정수형 TIFF만 지원합니다.")
        if data.ndim == 3 and data.shape[-1] == 4:
            if not page.extrasamples or int(page.extrasamples[0]) not in (1, 2):
                raise ValueError("RGB 이외의 TIFF 추가 채널이 알파 채널인지 확인하세요.")
            opaque = np.iinfo(data.dtype).max if data.dtype.kind in "ui" else 1.
            valid = data[..., 3] == opaque
            data = np.ascontiguousarray(data[..., :3], dtype=np.float32)
            data[~valid] = np.nan
        elif data.ndim == 3 and data.shape[-1] == 1:
            data = data[..., 0]
        camera = page.tags.get(272)
        exposure = page.tags.get(33434)
        iso = page.tags.get(34855)
        exif = page.tags.get(34665)
        values = exif.value if exif and isinstance(exif.value, dict) else {}
        meta = _metadata("tiff", camera=str(camera.value).strip() if camera else None,
                         exposure=_positive(exposure.value if exposure else values.get("ExposureTime")),
                         focal_length=_positive(values.get("FocalLength")),
                         aperture=_positive(values.get("FNumber")),
                         iso=_positive(iso.value if iso else values.get("ISOSpeedRatings")),
                         color="native TIFF samples", dtype=page.dtype.name)
        description = (page.description or '')[:250000]
        if description.lstrip().startswith('SIMPLE'):
            for key,tag in [('camera','INSTRUME'),('pixel_um','XPIXSZ'),('focal_length','FOCALLEN')]:
                match = re.search(r'\b'+tag+r"\s*=\s*(?:'([^']*)'|([0-9.]+))",description)
                if match and not meta.get(key):
                    value = (match.group(1) or match.group(2) or '').strip()
                    meta[key] = (value or None) if key=='camera' else _positive(value)
            _history(meta,description.replace('HISTORY ', '\nHISTORY '))
    return data, meta


def read(path: Path) -> Frame:
    """Read a single frame. No per-frame autoscaling or loss of signed samples."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"지원하지 않는 확장자입니다. {path.name}")
    try:
        data, meta = (_raw if suffix in _RAW else _fits if suffix in _FITS else _tiff)(path)
    except (FileNotFoundError, PermissionError, MemoryError):
        raise
    except Exception as exc:
        raise ValueError(f"{path.name} 파일을 열 수 없습니다. {exc}") from exc
    if data.ndim not in (2, 3) or (data.ndim == 3 and data.shape[-1] != 3):
        raise ValueError(f"{path.name} 영상의 채널 구성을 확인하세요.")
    data = np.ascontiguousarray(data, dtype=np.float32)
    valid = np.isfinite(data)
    if data.ndim == 3:
        valid = valid.all(axis=2)
    count = int(valid.sum())
    if not count:
        raise ValueError(f"{path.name} 파일에 유효한 픽셀이 없습니다.")
    if count != valid.size:
        data[~valid] = np.nan
    meta.update(shape=list(data.shape), valid_pixels=count, invalid_pixels=int(valid.size)-count)
    return Frame(data, meta)


def validate_compatible(reference_meta, moving_meta):
    """Require a consistent sensor/readout and color sampling across a stack."""
    for key, label in (("shape", "해상도 또는 채널 수"), ("kind", "파일 형식"),
                       ("cfa", "베이어 배열"), ("origin", "센서 시작 위치"),
                       ("binning", "비닝"), ("camera", "카메라 모델")):
        first, second = reference_meta.get(key), moving_meta.get(key)
        if key == "camera" and (not first or not second):
            continue
        if first != second:
            raise ValueError(f"프레임의 {label} 정보가 다릅니다. 같은 조건의 파일을 선택해 주세요.")


def _validate_calibration(master, other, dark=False):
    validate_compatible(master, other)
    for key, label in (("iso", "ISO"), ("gain", "게인"), ("dtype", "픽셀 형식")):
        v1, v2 = master.get(key), other.get(key)
        if v1 is not None and v2 is not None and v1 != v2:
            raise ValueError(f"보정 프레임의 {label} 값이 일치하지 않습니다.")
    if dark:
        t1, t2 = master.get("exposure"), other.get("exposure")
        if t1 and t2 and not np.isclose(t1, t2, rtol=.005):
            raise ValueError("다크의 노출 시간이 일치하지 않습니다. 라이트와 같은 노출의 다크를 사용하세요.")


def _remove_black(data, meta):
    if meta.get("black"):
        for i, level in enumerate(meta["black"]):
            data[i//2::2, i%2::2] -= level


def _normalize_flat(data, meta):
    if meta.get("cfa"):
        planes = [data[i//2::2, i%2::2] for i in range(4)]
    elif data.ndim == 3:
        planes = [data[..., i] for i in range(3)]
    else:
        planes = [data]
    for plane in planes:
        # Normalize each photosite type independently so calibration corrects
        # vignetting and dust without deriving color balance from the flat.
        finite = np.isfinite(plane)
        if not finite.any():
            raise ValueError("플랫 프레임에 유효한 기준값이 없습니다.")
        level = float(np.median(plane[finite], overwrite_input=True))
        if not level > 0:
            raise ValueError("플랫 신호가 부족합니다. 노출과 바이어스를 확인해 주세요.")
        plane /= level
        plane[plane <= .01] = np.nan


def _master(paths, name, work, notify, cancelled, reference, bias=None):
    """Disk-backed median, bounded row buffers even on 24MP color frames."""
    with TemporaryDirectory(dir=work, prefix="master-") as tmp:
        cache = Path(tmp) / "sensor.bin"
        first = None
        with cache.open("wb") as output:
            for i, path in enumerate(paths):
                if cancelled():
                    raise InterruptedError
                notify(f"{name} {i+1}/{len(paths)}장 읽는 중")
                frame = read(path)
                if first is None:
                    first = frame.meta
                _validate_calibration(first, frame.meta, dark=name == "다크")
                if reference:
                    _validate_calibration(reference, frame.meta)
                if name == "플랫":
                    for j, threshold in enumerate(frame.meta.get("white", [])):
                        channel = frame.data[j//2::2, j%2::2]
                        channel[channel >= threshold] = np.nan
                    if bias is not None:
                        frame.data -= bias
                    else:
                        _remove_black(frame.data, frame.meta)
                    _normalize_flat(frame.data, frame.meta)
                frame.data.tofile(output)
                del frame
        shape = tuple(first["shape"])
        height = shape[0]
        rows = max(1, min(128, (32 << 20) // (4*len(paths)*int(np.prod(shape[1:])))))
        result = np.empty(shape, np.float32)
        notify(f"{name} 마스터 중앙값 계산 중")
        raw = np.memmap(cache, dtype=np.float32, mode="r", shape=(len(paths), *shape))
        try:
            for top in range(0, height, rows):
                if cancelled():
                    raise InterruptedError
                block = np.array(raw[:, top:top+rows], dtype=np.float32, copy=True)
                if np.isfinite(block).all():
                    median = np.median(block, axis=0, overwrite_input=True)
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
                        median = np.nanmedian(block, axis=0, overwrite_input=True)
                result[top:top+rows] = median
        finally:
            del raw
        if name == "플랫":
            _normalize_flat(result, first)
        return result, first


def prepare_calibration(darks, flats, biases, work: Path, notify, cancelled):
    """Build optional masters. A matched, unscaled dark includes its own bias."""
    if not (darks or flats or biases):
        return None
    all_paths = [Path(p).resolve() for group in (darks, flats, biases) for p in group]
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("같은 보정 프레임이 여러 번 지정되어 있습니다.")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    meta = dark = bias = flat = None
    if darks:
        dark, meta = _master(darks, "다크", work, notify, cancelled, meta)
    if biases:
        bias, sensor = _master(biases, "바이어스", work, notify, cancelled, meta)
        meta = meta or sensor
    if flats:
        flat, sensor = _master(flats, "플랫", work, notify, cancelled, meta, bias)
        meta = meta or sensor
    return Calibration(meta, dark, flat, bias)


def _demosaic(data, cfa, wb):
    """Float Malvar–He–Cutler interpolation. Preserve all measured samples."""
    if min(data.shape) < 3:
        raise ValueError("베이어 영상을 보간하기에는 이미지가 너무 작습니다.")
    out = np.empty((*data.shape, 3), dtype=np.float32)
    index = ["RGB".index(c) for c in cfa]
    sites = [np.s_[i//2::2, i%2::2] for i in range(4)]
    for sl, color in zip(sites, index):
        data[sl] *= wb[color]
        out[sl + (color,)] = data[sl]
    # Leave missing sites invalid. A normalized same-color interpolation near
    # masked neighbors prevents a bad pixel from erasing the whole 5×5 kernel.
    missing = ~np.isfinite(data)
    if missing.any():
        for sl in sites:
            plane = data[sl]
            valid = np.isfinite(plane)
            if not valid.all():
                weight = cv2.blur(valid.astype(np.float32), (3, 3))
                total = cv2.blur(np.where(valid, plane, 0.), (3, 3))
                plane[~valid] = total[~valid] / np.maximum(weight[~valid], 1e-6)
    green = np.array([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],
                      [0,0,2,0,0],[0,0,-1,0,0]], np.float32)/8
    cross = np.array([[0,0,-1.5,0,0],[0,2,0,2,0],[-1.5,0,6,0,-1.5],
                      [0,2,0,2,0],[0,0,-1.5,0,0]], np.float32)/8
    horizontal = np.array([[0,0,.5,0,0],[0,-1,0,-1,0],[-1,4,5,4,-1],
                           [0,-1,0,-1,0],[0,0,.5,0,0]], np.float32)/8
    for pattern, kernel in enumerate((green, cross, horizontal, horizontal.T)):
        filtered = cv2.filter2D(data, -1, kernel, borderType=cv2.BORDER_REFLECT_101)
        for i, (sl, color) in enumerate(zip(sites, index)):
            if color != 1 and pattern < 2:
                target = 1 if pattern == 0 else 2-color
            elif color == 1 and pattern >= 2:
                target = index[i ^ (1 if pattern == 2 else 2)]
            else:
                continue
            out[sl + (target,)] = filtered[sl]
        del filtered
    out[missing] = np.nan
    return out


def calibrate(frame: Frame, calibration: Calibration | None) -> np.ndarray:
    """Subtract dark OR bias/RAW black once, divide by flat, then demosaic."""
    data = frame.data.copy()
    if calibration is not None:
        _validate_calibration(calibration.meta, frame.meta, dark=calibration.dark is not None)
    if calibration is not None and calibration.dark is not None:
        data -= calibration.dark
    elif calibration is not None and calibration.bias is not None:
        data -= calibration.bias
    else:
        _remove_black(data, frame.meta)
    if calibration is not None and calibration.flat is not None:
        data /= calibration.flat
    cfa = frame.meta.get("cfa")
    if cfa:
        rgb = _demosaic(data, cfa, frame.meta.get("white_balance") or [1., 1., 1.])
        # LibRaw orientation is a sensor-to-display rotation code. Rotate
        # after calibration and demosaicing, never rotate the master mosaics.
        if frame.meta.get('kind') == 'raw':
            turns = {3:2,5:1,6:-1}.get(frame.meta.get('orientation'),0)
            if turns:
                rgb = np.ascontiguousarray(np.rot90(rgb,turns))
        return rgb
    if data.ndim == 3 and calibration is not None:
        data[~np.isfinite(data).all(2)] = np.nan
    return data
