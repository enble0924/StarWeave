"""Color editor input, recipe round trips and full-resolution publication."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from astropy.io import fits
from PIL import Image, ImageCms

from . import __version__, background, background_io as bio, bg_mask, develop as dev


def _read_json(path):
    with Path(path).open('rb') as f:
        raw = f.read((8 << 20)+1)
    if len(raw) > 8 << 20:
        raise ValueError('설정 파일이 너무 큽니다.')
    return json.loads(raw.decode('utf-8-sig'))


def read_settings(path):
    """A recipe contains numeric controls only. Never open paths in a report."""
    try:
        values = _read_json(path)
        if isinstance(values, dict) and 'settings' in values:
            values = values['settings']
        return dev.settings_from_dict(values)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('색 보정 설정 또는 결과 보고서 JSON 파일을 선택하세요.') from exc


def _ground_levels(origin, info):
    if isinstance(info, dict):
        levels = info.get('ground_levels')
        if (isinstance(levels, (list, tuple)) and len(levels) == 2
                and all(type(v) in (int, float) and np.isfinite(v) for v in levels)
                and levels[0] < levels[1]):
            origin['ground_levels'] = tuple(levels)
        # Display-only illumination field. Never use paths or a native mask
        # from JSON; the latter must come from the verified FITS product.
        if 'foreground_gain' in info:
            try:
                field = np.asarray(info['foreground_gain'], dtype=float)
            except (TypeError, ValueError, OverflowError):
                return
            if field.shape == (32,32) and np.all((field >= .2) & (field <= 4.)):
                origin['foreground_gain'] = field.tolist()


def from_background(image, meta, model, settings, check=lambda: None):
    """Relay the full linear buffer and exact horizon, without a display curve."""
    check()
    corrected = background.render(image, model, settings, check=check)
    check()
    origin = dict(stage='background', settings=asdict(settings), model=model.info,
                  ridge_source='background editor', samples=model.samples)
    _ground_levels(origin, model.info)
    return dev.Document(corrected, meta, model.ridge, model.inverted, origin,
                        foreground=model.foreground if model.ridge is not None else None)


def _fits_pixels(hdu, shape):
    """Accept the three FITS axis layouts supported by the loader."""
    if hdu.header.get('BITPIX') != -32 or any(k in hdu.header for k in ('BSCALE', 'BZERO')):
        raise ValueError
    data = hdu.data
    if data.shape == shape:
        return data
    if data.shape == (1, *shape):
        return data[0]
    if len(shape) == 3 and data.shape == (3, *shape[:2]):
        return np.moveaxis(data, 0, -1)
    raise ValueError


def _verify_pair(image, report, source, check):
    """Require the exact original mapping and every code before using a sidecar.

    Old 0.3 reports have neither a content ID nor a digest. A similarly named
    file or a coincidental image size is insufficient evidence of shared units.
    """
    ref = _fits_pixels(source, image.shape)
    mapping = report['tiff']
    native = mapping['native_uint16']
    if type(native) is not bool:
        raise ValueError
    expected = bio._mapping(ref, {'dtype': 'uint16' if native else 'float32'}, check)
    if any(mapping[k] != v for k, v in expected.items() if k != 'invalid'):
        raise ValueError
    scale, offset = expected['scale'], expected['offset']
    for y in range(0, len(image), bio._ROWS):
        check()
        sl = slice(y, y+bio._ROWS)
        x = (ref[sl].astype(np.float64) - offset)/scale
        np.nan_to_num(x, copy=False)
        if not np.array_equal(image[sl], np.rint(x)):
            raise ValueError
    return ref, scale, offset


def _sidecar(path, image, meta, software, check):
    """Only consult *fixed sibling names* in the opened product directory."""
    name = path.name.lower()
    if name in ('corrected.fits', 'corrected_16bit.tif'):
        stage = 'corrected'
    elif name in ('calibrated.fits', 'calibrated_16bit.tif'):
        stage = 'calibrated'
    elif name == 'solved.fits':
        stage = 'solved'
    else:
        return None
    tiff = meta['kind'] == 'tiff'
    fits_path = path.with_name(stage+'.fits') if tiff else path
    report_path = path.with_name('report.json')
    if report_path.is_symlink() or (tiff and fits_path.is_symlink()):
        return None
    try:
        report = _read_json(report_path)
        version = report['version']
        creator = 'StarWeave ' + version
        if (report['shape'] != list(image.shape) or not isinstance(report.get('settings',{}), dict)
                or not isinstance(report['source'], dict) or not version
                or (tiff and (software != creator or meta['dtype'] != 'uint16'))):
            return None
        if stage == 'solved':
            if report.get('stage') != 'wcs' or 'ridge_y' not in report:
                return None
            report['settings'] = {}
        elif 'settings' not in report:
            return None
        elif stage == 'corrected':
            model = report['model']
            if not isinstance(model['landscape'], bool) or not isinstance(model['inverted'], bool):
                return None
        elif report.get('stage') != 'develop':
            return None
        stamp = bio._stamp(fits_path)
        with fits.open(fits_path, memmap=True, do_not_scale_image_data=True) as hdus:
            if hdus[0].header.get('CREATOR') != creator:
                return None
            if tiff:
                ref, scale, offset = _verify_pair(image, report, hdus[0], check)
                peer = dict(path=str(fits_path), **stamp, kind='fits', image_hdu=0,
                            fits_shape=list(hdus[0].shape), demosaiced=False)
            else:
                _fits_pixels(hdus[0], image.shape)
                if stage == 'solved':
                    if hdus[0].header['SWMATCH'] != report['solution']['matches']:
                        return None
                    return report
                bounds = bio._mapping(image, meta, check)
                if any(bounds[k] != report['tiff'][k] for k in ('minimum', 'maximum')):
                    return None
    except InterruptedError:
        raise
    except (OSError, KeyError, ValueError, TypeError, IndexError, OverflowError, RecursionError):
        return None
    if tiff:
        # Decode the selected TIFF itself. The verified companion supplies
        # only the missing-pixel mask, WCS and auxiliary maps.
        invalid = 0
        for y in range(0, len(image), bio._ROWS):
            check()
            sl = slice(y, y+bio._ROWS)
            block = image[sl]
            block[:] = block.astype(np.float64)*scale + offset
            missing = ~np.isfinite(ref[sl])
            if block.ndim == 3:
                missing = missing.any(axis=-1)
            block[missing] = np.nan
            invalid += int(missing.sum())
        meta.update(fits_peer=peer, decoded_scale=scale, decoded_offset=offset,
                    invalid_pixels=invalid, valid_pixels=image.shape[0]*image.shape[1]-invalid)
    return report


def _boundary(image, report, origin):
    if report:
        if report.get('stage') in ('develop','wcs'):
            landscape = report.get('ridge_y') is not None
            inverted = report.get('inverted') is True
        else:
            landscape = report['model']['landscape']
            inverted = report['model']['inverted']
        if not landscape:
            origin['ridge_source'] = 'reported sky only'
            return None, False
        mode = 'inverted' if inverted else 'landscape'
        try:
            ridge = np.asarray(report.get('ridge_y'), dtype=float)
            if (ridge.shape == (image.shape[1],) and np.isfinite(ridge).all()
                    and 0 <= ridge.min() <= ridge.max() < image.shape[0]):
                origin['ridge_source'] = 'saved boundary'
                return ridge, inverted
            points = report['settings'].get('ridge')
            if points:
                ridge, inverted = bg_mask.find_boundary(image, mode, points)
                origin['ridge_source'] = 'saved points'
                return ridge, inverted
        except (TypeError, ValueError, OverflowError):
            pass
        # Old automatic masks were not persisted. Never follow a report's
        # arbitrary source path or guess the boundary from a generic template.
        try:
            result = bg_mask.find_boundary(image, mode)
            origin['ridge_source'] = 're-detected on corrected image'
            origin['ridge_warning'] = ('저장된 능선이 없어 보정본에서 다시 찾았습니다. 원래 경계를 '
                                       '사용하려면 원본을 배경 추출 → 색 보정 순서로 여세요.')
            return result
        except ValueError:
            origin['ridge_warning'] = ('저장된 능선이 없고 보정본에서 지면을 찾지 못했습니다. '
                                       '지면 보호가 필요하면 배경 추출 화면에서 능선을 지정해 주세요.')
            origin['ridge_source'] = 'not recovered'
            return None, False
    origin['ridge_source'] = 'automatic'
    return bg_mask.find_boundary(image)


def load_file(path, check=lambda: None):
    """Load a standalone linear image or a verified linear StarWeave product."""
    check()
    path = Path(path).expanduser().resolve()
    software = ''
    if path.suffix.lower() in ('.tif', '.tiff'):
        with tifffile.TiffFile(path) as tif:
            software = tif.pages[0].software or ''
        if (software.startswith('StarWeave ') and
                path.name.lower() in ('view_16bit.tif', 'final_16bit.tif','stars_16bit.tif','starless_16bit.tif')):
            raise ValueError('보기용으로 밝기를 변환한 사진입니다. 같은 폴더의 corrected.fits 또는 '
                             'calibrated.fits 등 선형 파일을 선택하세요.')
    image, meta = bio.load_image(path, check)
    report = _sidecar(path, image, meta, software, check)
    origin = dict(stage='standalone')
    if report:
        for key in ('camera','pixel_um','focal_length','nonlinear_history'):
            value = report['source'].get(key)
            if not meta.get(key) and isinstance(value,(float,int,str,list)):
                meta[key] = value
        stage = {'develop':'calibrated', 'wcs':'solved'}.get(report.get('stage'),'background')
        origin.update(stage=stage,
                      version=report['version'], settings=report['settings'], model=report.get('model'),
                      report='report.json')
        levels = {'calibrated':'plan', 'solved':'provenance'}.get(stage, 'model')
        _ground_levels(origin, report.get(levels))
        if stage=='calibrated':
            try:
                prior = dev.settings_from_dict(report['settings'])
                lo,hi = report['plan']['bounds']
                if (all(type(x) in (float,int) and abs(x)<=np.finfo('f').max for x in (lo,hi))
                        and lo <= 0. <= hi and hi-lo>=np.finfo('f').tiny):
                    origin.update(display_bounds=[float(lo),float(hi)])
                if prior.use_spcc:
                    origin.update(camera_profile=prior.spcc_profile,camera_white=prior.spcc_white)
                else:
                    previous = report.get('provenance',{})
                    p,w = previous.get('camera_profile'),previous.get('camera_white')
                    if all(isinstance(x,str) and 0<len(x)<=180 for x in (p,w)):
                        origin.update(camera_profile=p,camera_white=w)
            except (KeyError,TypeError,ValueError,AttributeError,OverflowError):
                pass
        if meta.get('decoded_scale', 1.) != 1. or meta.get('decoded_offset', 0.) != 0.:
            origin['restored_scale'] = True
    check()
    if 'stack_ridge' in meta and report is None:
        ridge, inverted = np.asarray(meta['stack_ridge'],dtype=float), False
        origin['ridge_source'] = 'stack'
    else:
        ridge, inverted = _boundary(image, report, origin)
    check()
    trees = bio.load_foreground(meta, check) if ridge is not None else None
    return dev.Document(image, meta, ridge, inverted, origin, foreground=trees)


def _check_sources(meta):
    for source in (meta, meta.get('fits_peer')):
        if source and any(source[k] != v for k, v in bio._stamp(Path(source['path'])).items()):
            raise ValueError('입력 파일이 변경되었습니다. 다시 열고 보정해 주세요.')


def _json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                               default=bio._json_value), encoding='utf-8')


def _solution_files(folder, solution):
    """WCS sidecar and pixel centers for readers without FITS cube support."""
    solution.wcs.to_header(relax=True).totextfile(folder/'solution.wcs', endcard=True)
    pixels = solution.stars
    world = solution.wcs.all_pix2world(pixels, 0)
    np.savetxt(folder/'matched_stars.csv', np.column_stack((pixels, world)), delimiter=',',
               fmt=['%.4f', '%.4f', '%.9f', '%.9f'], comments='',
               header='x_zero_based,y_zero_based,wcs_ra_deg,wcs_dec_deg')


def _publish_wcs(folder, doc, plan, check):
    solution = plan.solution
    if solution is None:
        raise ValueError('먼저 사진의 좌표를 풀어 주세요.')
    history = ['Input pixels unchanged. No color or histogram edits applied.']
    if doc.provenance.get('ridge_source') == 'background editor':
        history.insert(0, 'Input from StarWeave linear background correction.')
    source = doc.meta.get('fits_peer', doc.meta)
    if source is not doc.meta:
        source = dict(source, camera=doc.meta.get('camera'),
                      nonlinear_history=doc.meta.get('nonlinear_history'))
    info = bio._write_fits(folder/'solved.fits', doc.image, source,
                           check, history=history, solution=solution, foreground=doc.foreground)
    check()
    _solution_files(folder, solution)
    now = datetime.now()
    report = dict(version=__version__, stage='wcs', created=now.astimezone().isoformat(),
                  source=doc.meta, provenance=doc.provenance, shape=list(doc.image.shape),
                    solution=solution.info, fits=info, ridge_y=doc.ridge, inverted=bool(doc.inverted),
                  pixels='Input buffer unchanged. No color or histogram edits applied.',
                  **{k:v for k,v in plan.info.items() if k.startswith('wcs_')})
    _json(folder/'report.json', report)
    return now


def _publish_finish(folder,doc,plan,settings,linear,srgb,maps,check):
    from . import finishing
    ctx = finishing.prepare(doc,plan,settings,check)
    base = None
    if ctx.starless is not None:
        base = dev.calibrate(ctx.starless,plan,settings,check)
        src = doc.meta.get('fits_peer',doc.meta)
        bio._write_fits(folder/'starless.fits',base,src,check,history=[
            'Linear estimate without detected stars, before display finishing.'],
            maps=maps,solution=plan.solution,foreground=doc.foreground)
        residual = np.empty_like(linear)
        for i,block in enumerate(bio._bands(linear,check)):
            sl = slice(i*bio._ROWS,(i+1)*bio._ROWS)
            np.subtract(block,base[sl],out=residual[sl])
        bio._write_fits(folder/'stars.fits',residual,src,check,history=[
            'Signed linear stellar residual. Add to starless.fits to recover calibrated.fits.'],
            maps=maps,solution=plan.solution,foreground=doc.foreground)
        del residual
    names = ['final'] if base is None else ['final','starless','stars']
    paths = [folder/(name+'_16bit.tif') for name in names]
    # Tiled processing and disk-backed planes avoid three full RGB allocations.
    products = []
    try:
        for path in paths:
            products.append(tifffile.memmap(path,shape=(*linear.shape[:2],3),dtype=np.uint16,
                              photometric='rgb',software=bio._SOFTWARE,iccprofile=srgb,
                              rowsperstrip=bio._ROWS,metadata=None))
        for i,block in enumerate(bio._bands(linear,check)):
            y = i*bio._ROWS
            sl = slice(y,y+len(block))
            values,sky = finishing.render(block,None if base is None else base[sl],plan,
                                         settings,ctx,y,linear.shape,16)
            final = dev._encode(values,16)
            products[0][sl] = final
            if sky is not None:
                layer = dev._encode(sky,16)
                products[1][sl] = layer
                products[2][sl] = final-layer
    finally:
        for mmap in products:
            mmap._mmap.close()
    return ctx.info


def _publish(folder, doc, plan, settings, check):
    gains = dev.effective_gains(plan, settings)
    restored = dev.restored(doc,plan,settings,check)
    linear = dev.calibrate(restored, plan, settings, check=check)
    check()
    shape = linear.shape
    if shape != doc.image.shape or linear.dtype != np.float32:
        raise ValueError('선형 보정 결과의 크기 또는 픽셀 형식이 올바르지 않습니다.')
    history = ['Linear color calibration. No histogram stretch. See report.json.',
               'Effective RGB gains: ' + ', '.join(f'{g:.8g}' for g in gains)]
    if doc.provenance.get('ridge_source') == 'background editor':
        history.insert(0, 'Linear background correction before color calibration.')
    if settings.restoration is not None:
        detail = plan.restore['result'].info
        history.insert(0,'Pre-stretch restoration. See report.json for settings.')
        if 'rounding' in detail:
            history.append('Stellar shape correction, %d stars. Original recommended for photometry.'
                           % detail['rounding']['count'])
        if detail.get('coma'):
            history.append('Asymmetric PSF correction, %d stars. Use original for photometry.'
                           % detail['coma']['count'])
        if detail['deconvolved']:
            history.append('Damped Richardson-Lucy, FWHM %.4f px, %d iterations.' %
                           (detail['fwhm'],detail['iterations']))
            if detail.get('spatial'):
                history.append('Spatial PSF, 7x5 elliptical kernels. Shape grid in report.json.')
        if settings.restoration.luma or (settings.restoration.chroma and linear.ndim==3):
            history.append('Undecimated B3-spline multiscale noise reduction.')
    if settings.use_spcc:
        history.append('Spectrophotometric calibration with sampled spectra. See report.json.')
    if plan.solution is not None:
        _solution_files(folder, plan.solution)
    # Variance/weight planes would need propagation through the channel gains
    # and the foreground blend. Do not present old errors as calibrated errors.
    maps = bio._MAPS - {'VAR', 'VARIANCE', 'ERR', 'WHT', 'WEIGHT'}
    fits_info = bio._write_fits(folder/'calibrated.fits', linear, doc.meta.get('fits_peer', doc.meta),
                                check, history=history, maps=maps,solution=plan.solution,
                                foreground=doc.foreground)
    # Decoded TIFF values may actually span 0..1 or a tiny signed interval.
    meta = dict(doc.meta, dtype='float32') if 'fits_peer' in doc.meta else doc.meta
    mapping = bio._write_linear(folder/'calibrated_16bit.tif', linear, meta, check,
                                fits_name='calibrated.fits')
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    if settings.polish:
        finish_info = _publish_finish(folder,doc,plan,settings,linear,srgb,maps,check)
    else:
        strips = (dev.finish(b, plan, settings, top=i*bio._ROWS, shape=shape, bits=16)
                  for i, b in enumerate(bio._bands(linear, check)))
        tifffile.imwrite(folder/'final_16bit.tif', strips, shape=(*shape[:2], 3), dtype=np.uint16,
                         photometric='rgb', software=bio._SOFTWARE, iccprofile=srgb,
                         rowsperstrip=bio._ROWS, metadata=None)
        del strips
    del linear
    check()
    preview = dev.preview(doc, plan, settings, check=check, screen=False)
    for name, rgb in [('before.png', preview.before), ('final.png', preview.after),
                      ('before_restoration.png',preview.restoration_before),
                      ('before_finish.png',preview.unfinished),('stars.png',preview.stars),
                      ('starless.png',preview.starless)]:
        if rgb is None:
            continue
        check()
        Image.fromarray(rgb).save(folder/name, icc_profile=srgb)
    now = datetime.now()
    recipe = asdict(settings)
    analysis = dict(plan.info)
    if settings.polish:
        analysis['finishing'] = finish_info
        analysis['finishing_scope'] = ('Display controls do not affect calibrated.fits. Separation strengths affect both layer pairs. '
                                       'Linear layers are signed and pre-stretch. TIFF layers add in RGB code values.')
    if settings.restoration is not None:
        analysis['restoration'] = detail
        analysis['operation'] = 'native restoration before affine color calibration and display curves'
    if settings.use_spcc:
        analysis['method']='Spectrophotometric balance from sampled stellar spectra and RGB responses'
        analysis['spcc_applied']=True
    elif plan.spcc is not None:
        analysis['spcc_applied']=False
    report = dict(version=__version__, stage='develop', created=now.astimezone().isoformat(),
                  source=doc.meta, provenance=doc.provenance, shape=list(shape),
                  ridge_y=doc.ridge, inverted=bool(doc.inverted), settings=recipe,
                  plan=analysis, effective_gains=gains, fits=fits_info, tiff=mapping,
                  linear='calibrated.fits and calibrated_16bit.tif, no histogram curve',
                  final='final_16bit.tif, RGB uint16 with sRGB profile, screen preview disabled')
    _json(folder/'settings.json', recipe)
    _json(folder/'report.json', report)
    return now


def _save(output_dir, doc, product, publish, check):
    """Commit a complete folder only if the original input is still current."""
    check()
    _check_sources(doc.meta)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix='.starweave-develop-') as work:
        folder = Path(work)/'complete'
        folder.mkdir()
        now = publish(folder)
        _check_sources(doc.meta)
        check()
        name = now.strftime(f'StarWeave_{product}_%Y%m%d_%H%M%S_%f')
        dest = output/name
        suffix = 1
        while dest.exists():
            suffix += 1
            dest = output/f'{name}_{suffix}'
        folder.rename(dest)
    return dest


def save_result(output_dir, doc, plan, settings, check=lambda: None):
    """Publish only a complete, new set of linear and Photoshop files."""
    dev.settings_from_dict(asdict(settings))
    return _save(output_dir, doc, 'Color', lambda folder: _publish(folder, doc, plan, settings, check), check)


def save_wcs(output_dir, doc, plan, check=lambda: None):
    """Publish astrometry only, independently of every color and display control."""
    return _save(output_dir, doc, 'WCS', lambda folder: _publish_wcs(folder, doc, plan, check), check)
