"""Linear background extraction input and atomic, full-resolution export."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, ImageCms

from . import __version__, background, display, formats


_SOFTWARE = 'StarWeave ' + __version__
_ROWS = 128
_MAPS = {'COVERAGE', 'REJECTED', 'REJECTION', 'TRAILS', 'MASK', 'DQ', 'QUALITY',
         'NEXP', 'WEIGHT', 'WHT', 'EXPOSURE', 'ERR', 'VAR', 'VARIANCE'}


def _bands(array, check):
    for y in range(0, len(array), _ROWS):
        check()
        yield array[y:y+_ROWS]


def _stamp(path):
    stat = path.stat()
    return dict(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def _foreground_index(hdus, shape):
    """Only a StarWeave landscape can assign our meaning to FOREGROUND."""
    hdr = hdus[0].header
    if hdr.get('TERRAIN') is not True or not str(hdr.get('CREATOR', '')).startswith('StarWeave '):
        return None
    indices = [i for i, hdu in enumerate(hdus) if i and hdu.name.upper() == 'FOREGROUND']
    if len(indices) == 1:
        hdu = hdus[indices[0]]
        if (isinstance(hdu, fits.ImageHDU) and hdu.shape == tuple(shape[:2])
                and hdu.header.get('BITPIX') == 8 and not any(
                    k in hdu.header for k in ('BSCALE', 'BZERO', 'BLANK'))):
            return indices[0]
    return None


def load_foreground(meta, check=lambda: None):
    """Load the native binary mask separately so reports stay JSON-sized.

    A verified TIFF companion (develop_io._sidecar) may also carry the mask.
    Never obtain a filename from report.json.
    """
    source = meta.get('fits_peer', meta)
    if source.get('kind') != 'fits' or (source is meta and 'foreground_hdu' not in source):
        return None
    path = Path(source['path'])

    def verify():
        check()
        if any(source[k] != v for k, v in _stamp(path).items()):
            raise ValueError('원본 파일이 변경되었습니다. 다시 열고 보정해 주세요.')

    verify()
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
        index = _foreground_index(hdus, meta['shape'])
        if index is None or index != source.get('foreground_hdu', index):
            return None
        data = hdus[index].data
        if data.max() != 1 or data.all():
            return None
        mask = data.astype(bool)
    verify()
    return mask


def _fits_meta(path, frame, check):
    meta = frame.meta
    with fits.open(path, memmap=False) as hdus:
        header = hdus[meta['image_hdu']].header
        bitpix = int(header['BITPIX'])
        if bitpix < 0:
            dtype = f'float{-bitpix}'
        elif bitpix == 8 or (header.get('BSCALE', 1) == 1 and
                             header.get('BZERO', 0) == 2**(bitpix-1)):
            dtype = f'uint{bitpix}'
        else:
            dtype = f'int{bitpix}'
        meta.update(dtype=dtype, unit=header.get('BUNIT', hdus[0].header.get('BUNIT')),
                    fits_shape=list(hdus[meta['image_hdu']].shape))
        if meta['image_hdu'] == 0:
            index = _foreground_index(hdus, frame.data.shape)
            if index is not None:
                meta['foreground_hdu'] = index
        # A stack's original reference silhouette travels with its native pixel grid.
        if (path.name.lower()=='stack.fits' and header.get('TERRAIN') is True
                and str(header.get('CREATOR','')).startswith('StarWeave ')
                and 'SKYLINE' in hdus and hdus['SKYLINE'].shape==(frame.data.shape[1],)
                and hdus['SKYLINE'].header.get('SWORIGIN')==0):
            y = hdus['SKYLINE'].data
            if np.isfinite(y).all() and y.min()>=0 and y.max()<frame.data.shape[0]:
                meta['stack_ridge'] = y.tolist()
        # COVERAGE counts contributing frames. Generic DQ or MASK bits are
        # instrument-specific so copy them at export without guessing a policy.
        for i, hdu in enumerate(hdus):
            if (i != meta['image_hdu'] and hdu.name.upper() == 'COVERAGE'
                    and isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU))
                    and hdu.shape == frame.data.shape[:2]):
                for y in range(0, len(frame.data), _ROWS):
                    check()
                    coverage = hdu.section[y:y+_ROWS, :]
                    frame.data[y:y+_ROWS][~np.isfinite(coverage) | (coverage <= 0)] = np.nan
                meta['coverage_hdu'] = i
                break


def load_image(path, check=lambda: None):
    """Read native sample values, making uncovered pixels invalid before fitting."""
    check()
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() not in {'.fit', '.fits', '.fts', '.tif', '.tiff'}:
        raise ValueError('배경 추출용 선형 FITS 또는 TIFF 파일을 선택하세요.')
    stamp = _stamp(path)
    frame = formats.read(path)
    check()
    meta = frame.meta
    if meta['kind'] == 'fits':
        _fits_meta(path, frame, check)
    elif meta['dtype'] not in {'uint16', 'float32', 'float64'}:
        raise ValueError('TIFF는 16비트 정수 또는 32·64비트 실수 영상을 사용하세요.')
    if stamp != _stamp(path):
        raise ValueError('읽는 중 원본이 변경되었습니다. 파일을 다시 열어 주세요.')
    data = formats.calibrate(frame, None) if meta.get('cfa') else frame.data
    check()
    valid = sum(int(np.isfinite(b if data.ndim == 2 else b[..., 0]).sum())
                for b in _bands(data, check))
    if not valid:
        raise ValueError('유효한 픽셀이 없습니다. FITS의 유효 영역을 확인하세요.')
    meta.update(stamp, path=str(path), shape=list(data.shape), demosaiced=bool(meta.get('cfa')),
                valid_pixels=valid, invalid_pixels=data.shape[0]*data.shape[1]-valid)
    return data, meta


def _primary_header(meta, shape, rgb, history):
    hdr = fits.Header()
    if meta['kind'] == 'fits':
        with fits.open(meta['path'], do_not_scale_image_data=True) as source:
            hdr = source[0].header.copy()
            if meta['image_hdu']:
                hdr.update(source[meta['image_hdu']].header)
        # No change in pixel geometry. Preserve the original WCS, including
        # distortion coefficients, without reconstructing it from a simple WCS.
        for key in ('BSCALE', 'BZERO', 'BLANK', 'CHECKSUM', 'DATASUM', 'DATAMIN', 'DATAMAX',
                    'BAYERPAT', 'XBAYROFF', 'YBAYROFF', 'BAYEROFF', 'COLORTYP',
                    'EXTNAME', 'EXTVER', 'EXTLEVEL', 'NEXTEND'):
            hdr.remove(key, ignore_missing=True, remove_all=True)
    elif meta.get('exposure'):
        hdr['EXPTIME'] = meta['exposure']
    # Generate a standard primary header without allocating a second RGB cube.
    hdr = fits.PrimaryHDU(np.empty((1,)*len(shape), np.float32), header=hdr).header
    for i, n in enumerate(reversed(shape), 1):
        hdr[f'NAXIS{i}'] = n
    if rgb:
        hdr['COLORTYP'] = 'RGB'
    hdr.set('EXTEND', True, after=f'NAXIS{len(shape)}')
    hdr['CREATOR'] = _SOFTWARE
    if meta['demosaiced']:
        hdr.add_history('Interpolated Bayer mosaic ' + meta['cfa'] + ' to RGB.')
    for message in history:
        hdr.add_history(message)
    return hdr


def _solved_header(header, solution):
    """Replace the primary spatial solution, including old distortion terms."""
    stale = re.compile(r'WCSAXES|WCSNAME|RADESYS|RADECSYS|EQUINOX|LONPOLE|LATPOLE|'
                       r'(?:CRPIX|CRVAL|CDELT|CUNIT|CTYPE|CNAME|CROTA|CRDER|CSYER)\d+|'
                       r'(?:PC|CD|PV|PS)\d+_\d+|(?:A|B|AP|BP)_(?:ORDER|DMAX|\d+_\d+)|'
                       r'(?:CPDIS|CQDIS|D2IMDIS|CPERR|CQERR|D2IMERR)\d+|(?:DP|DQ|D2IM)\d+\..*')
    for k in list(header):
        if stale.fullmatch(k):
            header.remove(k,ignore_missing=True,remove_all=True)
    header.update(solution.wcs.to_header(relax=True))
    header['SWMATCH'] = (int(solution.info['matches']),'Matched image stars')
    header['SWRMS'] = (float(solution.info['rms_px']),'Astrometric RMS in pixels')
    header.add_history('StarWeave astrometric solution. Spatial axes 1 and 2.')


def _write_fits(path, data, meta, check, *, history=None, maps=_MAPS, solution=None,
                foreground=None):
    # RGB normally uses NAXIS3 for color. Keep a pre-existing color-first
    # FITS axis (NumPy H,W,3) or singleton plane to avoid moving the WCS axes.
    original = tuple(meta.get('fits_shape', ()))
    if data.ndim == 3 and (original != data.shape or solution is not None):
        planes = np.moveaxis(data, -1, 0)
        shape = planes.shape
    else:
        planes = (data,)
        shape = original or data.shape
    history = history or ['Linear background correction in original units. See report.json.']
    header = _primary_header(meta, shape, data.ndim == 3, history)
    if foreground is not None:
        if foreground.shape != data.shape[:2] or foreground.dtype != bool:
            raise ValueError('전경 보호 마스크와 사진의 크기 또는 형식이 맞지 않습니다.')
        header['TERRAIN'] = True
    if solution is not None:
        _solved_header(header,solution)
    if meta.get('camera') and 'INSTRUME' not in header:
        camera = str(meta['camera'])
        if camera.isascii() and camera.isprintable():
            header['INSTRUME'] = camera[:66]
    if meta.get('nonlinear_history'):
        header['SWSTRCH'] = (True,'Previous nonlinear stretch detected in input history')
    with fits.StreamingHDU(str(path), header) as stream:
        for plane in planes:
            for block in _bands(plane, check):
                stream.write(np.ascontiguousarray(block, dtype='>f4'))
    kept, skipped = [], []
    if meta['kind'] == 'fits':
        with (fits.open(meta['path'], do_not_scale_image_data=True) as source,
              fits.open(path, mode='append') as output):
            for i, hdu in enumerate(source):
                if i == 0 or i == meta['image_hdu']:
                    continue
                check()
                name = hdu.name.upper()
                if name == 'FOREGROUND':
                    # Use only the active model's mask, including manual edits.
                    if foreground is None:
                        skipped.append(name)
                    continue
                if (isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU))
                        and ((name in maps and hdu.shape in (data.shape[:2], shape))
                             or (solution is None and name in {'WCSDVARR', 'D2IMARR'}))):
                    output.append(hdu)
                    kept.append(name)
                else:
                    skipped.append(name or str(i))
    if foreground is not None:
        check()
        header = fits.Header({'EXTNAME': 'FOREGROUND'})
        fits.append(path, foreground.view(np.uint8), header=header, verify=False)
        kept.append('FOREGROUND')
    return dict(copied_hdus=kept, skipped_hdus=skipped)


def _mapping(data, meta, check):
    lo, hi = np.inf, -np.inf
    for block in _bands(data, check):
        if np.isinf(block).any():
            raise ValueError('보정값이 표현 범위를 벗어났습니다.')
        if np.isfinite(block).any():
            lo, hi = min(lo, float(np.nanmin(block))), max(hi, float(np.nanmax(block)))
    if lo > hi:
        raise ValueError('보정 결과에 유효한 픽셀이 없습니다.')
    direct = meta['dtype'] == 'uint16' and 0 <= lo and hi <= 65535
    offset = min(0., lo)
    scale = 1. if direct or lo == hi == 0. else (max(0., hi)-offset)/65535.
    return dict(scale=scale, offset=offset, native_uint16=direct, minimum=lo, maximum=hi,
                decode='value = uint16 * scale + offset', invalid='code 0, see corrected.fits for NaN')


def _write_linear(path, data, meta, check, *, fits_name='corrected.fits'):
    mapping = _mapping(data, meta, check)
    mapping['invalid'] = f'code 0, see {fits_name} for NaN'
    profile = None
    if meta['kind'] == 'tiff':
        with tifffile.TiffFile(meta['path']) as source:
            tag = source.pages[0].tags.get(34675)
            if tag is not None:
                profile = tag.value
    mapping['profile'] = 'source ICC' if profile else 'untagged'

    def linear():
        for block in _bands(data, check):
            x = block.astype(np.float64)
            x -= mapping['offset']
            x /= mapping['scale']
            np.nan_to_num(x, copy=False)
            yield np.rint(np.clip(x, 0, 65535)).astype(np.uint16)

    # Uncompressed strips keep peak memory bounded and work without TIFF codecs.
    opts = dict(dtype=np.uint16, software=_SOFTWARE, rowsperstrip=_ROWS, metadata=None)
    tifffile.imwrite(path, linear(), shape=data.shape,
                     photometric='rgb' if data.ndim == 3 else 'minisblack',
                     iccprofile=profile, **opts)
    return mapping


def _write_tiffs(folder, data, meta, model, lv, exposure, srgb, check):
    mapping = _write_linear(folder/'corrected_16bit.tif', data, meta, check)
    view = (background.presentation(b, model, lv, exposure=exposure, bits=16,
                                    top=i*_ROWS, shape=data.shape)
            for i, b in enumerate(_bands(data, check)))
    tifffile.imwrite(folder/'view_16bit.tif', view, shape=(*data.shape[:2], 3),
                     photometric='rgb', iccprofile=srgb, dtype=np.uint16, software=_SOFTWARE,
                     rowsperstrip=_ROWS, metadata=None)
    return mapping


def _previews(folder, image, model, settings, lv, before_lv, exposure, srgb, check):
    def write(name, small, levels):
        check()
        rgb = background.presentation(small, model, levels, exposure=exposure, bits=8)
        Image.fromarray(rgb).save(folder/name, icc_profile=srgb)

    # Match the editor's preview path, including edge blending at preview size.
    small = display.downsample(image, 1500)
    before = lv if before_lv is None else before_lv
    write('before.png', small, before)
    write('corrected.png', background.render(small, model, settings, check=check), lv)
    sky = background.render(small, model, settings, check=check, kind='model')
    model_lv = display.limits(sky)
    check()
    rgb = background.stretch(sky, model_lv, exposure=0., bits=8)
    Image.fromarray(rgb).save(folder/'model.png', icc_profile=srgb)
    return dict(black=float(lv[0]), white=float(lv[1]), exposure_ev=float(exposure),
                before_levels=list(before), same_levels=bool(np.array_equal(before, lv)),
                model_levels=list(model_lv), model_exposure_ev=0.,
                view='view_16bit.tif uses corrected display settings, tagged sRGB')


def _json_value(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save_result(output_dir, image, meta, model, settings, lv, exposure=0., check=lambda: None,
                *, before_lv=None):
    """Commit a complete new result directory, or remove all partial products."""
    check()
    source = Path(meta['path'])

    def check_source():
        if any(meta[k] != v for k, v in _stamp(source).items()):
            raise ValueError('원본 파일이 변경되었습니다. 다시 열고 보정해 주세요.')

    check_source()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix='.starweave-bg-') as tmp:
        folder = Path(tmp)/'complete'
        folder.mkdir()
        corrected = background.render(image, model, settings, check=check)
        check()
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        fits_info = _write_fits(folder/'corrected.fits', corrected, meta, check,
                                foreground=getattr(model, 'foreground', None))
        tiff = _write_tiffs(folder, corrected, meta, model, lv, exposure, srgb, check)
        shape = list(corrected.shape)
        del corrected
        preview = _previews(folder, image, model, settings, lv, before_lv, exposure, srgb, check)
        now = datetime.now()
        report = dict(version=__version__, created=now.astimezone().isoformat(), source=meta,
                      shape=shape, settings=asdict(settings), model=model.info,
                      ridge_y=getattr(model, 'ridge', None),
                      samples=model.samples, sample_coordinates='normalized x,y from top left',
                      fits=fits_info, tiff=tiff, preview=preview)
        (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                                     indent=2, default=_json_value), encoding='utf-8')
        check_source()
        check()
        name = now.strftime('StarWeave_BG_%Y%m%d_%H%M%S_%f')
        dest = output/name
        serial = 1
        while dest.exists():
            serial += 1
            dest = output/f'{name}_{serial}'
        folder.rename(dest)
    return dest
