"""Write lossless integration and a shared-scale 16-bit interchange copy."""
from pathlib import Path
import json

import numpy as np
from astropy.io import fits
from PIL import Image
import tifffile

from . import __version__
from .display import downsample, limits, preview8


def write_products(folder, image, reference, coverage, rejection, info, check, trail_map=None, foreground=None):
    check()
    levels = limits(downsample(reference))
    Image.fromarray(preview8(reference, levels)).save(folder/'reference.png')
    Image.fromarray(preview8(image, levels)).save(folder/'stack.png')
    header = fits.Header()
    header['CREATOR'] = 'StarWeave ' + __version__
    header['NCOMBINE'] = info['used']
    header['COMBMETH'] = info['method']
    header['TERRAIN'] = info['landscape']
    header['NTRAIL'] = (info.get('trail_samples_in_output', 0), 'Samples rejected by track masks in saved area')
    if info['total_exposure_s'] is not None:
        header['EXPTIME'] = (info['total_exposure_s'], 'Sum of accepted sky exposures (seconds)')
    # The output grid has the reference's sampling, including after cropping.
    # Never infer a pixel pitch from the camera name or assume square pixels.
    meta = info['reference_meta']
    camera = (meta.get('camera') or '').strip()
    if camera and camera.isascii() and camera.isprintable():
        header['INSTRUME'] = camera
    for key, card, units in [('focal_length', 'FOCALLEN', 'mm'), ('pixel_um', 'XPIXSZ', 'um')]:
        value = meta.get(key)
        if value is not None and np.isfinite(value) and value > 0:
            header[card] = (float(value), f'[{units}] Reference image')
    header.add_history('Linear integration in reference units. See report.json for scale and per-frame results.')
    # Use the reference WCS only when actually supplied by the FITS image.
    if meta['kind'] == 'fits':
        try:
            from astropy.wcs import WCS
            hdr = fits.getheader(info['reference'], ext=meta['image_hdu'])
            y_pitch = hdr.get('YPIXSZ')
            if isinstance(y_pitch, (float, int)) and np.isfinite(y_pitch) and y_pitch > 0:
                header['YPIXSZ'] = (float(y_pitch), '[um] Reference image')
            wcs = WCS(hdr, naxis=2)
            if wcs.has_celestial:
                wcs.wcs.crpix -= np.array(info['bounds'][:2])
                header.update(wcs.to_header(relax=True))
                info['wcs'] = 'reference'
        except Exception as error:
            info['wcs_warning'] = str(error)
    check()
    mono = image.ndim == 2
    signal = np.ascontiguousarray(image if mono else np.moveaxis(image, -1, 0))
    hdus = [fits.PrimaryHDU(signal, header=header),
            fits.ImageHDU(coverage.astype(np.int32, copy=False), name='COVERAGE'),
            fits.ImageHDU(rejection.astype(np.int32, copy=False), name='REJECTED')]
    if info.get('ridge_y') is not None:
        ridge = np.asarray(info['ridge_y'], dtype=np.float64)
        if ridge.shape != (image.shape[1],) or not np.isfinite(ridge).all():
            raise ValueError('저장할 능선과 스택의 가로 크기가 다릅니다.')
        boundary = fits.ImageHDU(ridge, name='SKYLINE')
        boundary.header['BUNIT'] = 'pixel'
        boundary.header['SWORIGIN'] = (0, 'Per-column y in saved pixels, measured from top')
        hdus.append(boundary)
        if info.get('foreground_repair'):
            header = hdus[0].header
            header.add_history('Reference foreground restored from the original exposure without resampling.')
    info['foreground_pixels'] = int(np.count_nonzero(foreground))
    if info['foreground_pixels']:
        if (not info['landscape'] or 'ridge_y' not in info
                or foreground.shape != image.shape[:2] or foreground.dtype != np.bool_):
            raise ValueError('전경 고정 지도와 스택이 일치하지 않습니다.')
        objects = fits.ImageHDU(foreground.astype(np.uint8), name='FOREGROUND')
        objects.header['BUNIT'] = 'mask'
        objects.header.add_comment('1 = fixed reference silhouette above SKYLINE, in saved pixel coordinates.')
        hdus.append(objects)
    if trail_map is not None and np.any(trail_map):
        hdus.append(fits.ImageHDU(trail_map, name='TRAILS'))
        marked = preview8(image, levels)
        import cv2
        hits = cv2.resize((trail_map > 0).astype(np.float32), marked.shape[1::-1], interpolation=cv2.INTER_AREA)
        marked[hits > 0] = [255,93,59]
        Image.fromarray(marked).save(folder/'trails.png')
    fits.HDUList(hdus).writeto(folder/'stack.fits')
    del hdus, signal
    check()
    low = min(0., float(np.nanmin(image)))
    high = max(0., float(np.nanmax(image)))
    if not np.isfinite([low, high]).all() or high <= low:
        raise ValueError('합산한 사진에 유효한 밝기 범위가 없습니다.')
    scale = (high-low)/65535.
    encoded = np.empty(image.shape, np.uint16)
    for top in range(0, len(image), 128):
        check()
        sl = slice(top, top+128)
        block = np.nan_to_num(image[sl].astype(np.float64), nan=low)
        encoded[sl] = np.rint(np.clip((block-low)/scale, 0, 65535)).astype(np.uint16)
    tifffile.imwrite(folder/'stack_16bit.tif', encoded, photometric='minisblack' if mono else 'rgb',
                     metadata=None, software='StarWeave ' + __version__)
    info['tiff'] = dict(scale=scale, offset=low, decode='value = uint16 * scale + offset',
                        profile='untagged, no assumed sRGB conversion', invalid='code 0; use FITS coverage')
    info['preview'] = dict(black=levels[0], white=levels[1], stretch='linked asinh 12, display only')
    info['shape'] = list(image.shape)
    info['invalid_pixels'] = int((coverage == 0).sum())
    info['rejected_samples'] = int(rejection.sum())
    info['coverage'] = 'Valid samples before clipping. Reference-only foreground counts as one.'
    (folder/'report.json').write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), 'utf-8')
