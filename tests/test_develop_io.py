"""Full color editor round trips, including legacy linear TIFF reconstruction."""
from dataclasses import asdict
import json

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from PIL import Image

from starweave import background, background_io, develop as dev, develop_io as io


def _read(folder):
    return json.loads((folder/'report.json').read_text(encoding='utf-8'))


def _edit(folder, report):
    (folder/'report.json').write_text(json.dumps(report, ensure_ascii=False), encoding='utf-8')


def _field():
    noise = np.random.default_rng(0).normal(size=(289, 241, 3)).astype('f')
    image = noise * .00075 + np.array([.17, .13, .11], dtype='f')
    image += np.linspace(0., .08, 289, dtype='f')[:, None, None]
    image[220:] *= .25
    image[:1] = np.nan
    image[10, 11] = [-.025, .02, .04]
    image[50, 60] = [1., .7, .4]
    return image


def _background(tmp_path):
    src = tmp_path/'원본.fits'
    raw = _field()
    base = fits.PrimaryHDU(np.moveaxis(raw, -1, 0))
    base.header.update(CRPIX1=28.5, CRPIX2=14., EXPTIME=19., BUNIT='ADU')
    coverage = np.full(raw.shape[:2], 35678, np.uint16)
    coverage[0] = 0
    fits.HDUList([base, fits.ImageHDU(coverage, name='COVERAGE'),
                  fits.ImageHDU(coverage, name='VAR')]).writeto(src)
    image, meta = background_io.load_image(src)
    settings = background.Settings(ridge=((0., .76), (.5, .74), (1., .78)))
    model = background.fit(image, settings)
    folder = background_io.save_result(tmp_path, image, meta, model, settings, (0., 1.))
    return folder, image, meta, model, settings


def test_relay_and_linear_fits_tiff_recovery(tmp_path):
    folder, image, meta, model, settings = _background(tmp_path)
    relayed = io.from_background(image, meta, model, settings)
    original = io.load_file(folder/'corrected.fits')
    tiff = io.load_file(folder/'corrected_16bit.tif')
    np.testing.assert_array_equal(original.image, relayed.image)
    for doc in (relayed, original, tiff):
        np.testing.assert_array_equal(doc.ridge, model.ridge)
        assert doc.provenance['ground_levels'] == tuple(model.info['ground_levels'])
    assert tiff.meta['path'] == str(folder/'corrected_16bit.tif')
    assert tiff.provenance['restored_scale'] and tiff.meta['decoded_offset'] < 0
    assert tiff.meta['invalid_pixels'] == image.shape[1]
    np.testing.assert_allclose(tiff.image, relayed.image, rtol=0., atol=tiff.meta['decoded_scale']*.51)
    assert tiff.image[10, 11, 0] < 0
    # A 0.3 report has no dense ridge. Recover its normalized user points.
    report = _read(folder)
    report.pop('ridge_y')
    _edit(folder, report)
    old = io.load_file(folder/'corrected_16bit.tif')
    np.testing.assert_allclose(old.ridge, model.ridge, atol=.0001)
    assert old.provenance['ridge_source'] == 'saved points'
    with pytest.raises(ValueError, match='선형'):
        io.load_file(folder/'view_16bit.tif')


@pytest.mark.parametrize('damage', ['version', 'offset', 'pixel', 'no_fits', 'other_shape'])
def test_unrelated_or_modified_sidecar_keeps_native_tiff_codes(tmp_path, damage):
    folder, *_ = _background(tmp_path)
    report = _read(folder)
    path = folder/'corrected_16bit.tif'
    if damage == 'version':
        report['version'] = '9.9'
    elif damage == 'offset':
        report['tiff']['offset'] -= 20
    elif damage == 'pixel':
        codes = tifffile.memmap(path, mode='r+')
        codes[-1, -1, -1] ^= 1
        codes.flush()
        del codes
    elif damage == 'no_fits':
        (folder/'corrected.fits').rename(folder/'elsewhere.fits')
    else:
        report['shape'] = [3, 3, 3]
    _edit(folder, report)
    doc = io.load_file(path)
    assert doc.provenance['stage'] == 'standalone' and 'fits_peer' not in doc.meta
    np.testing.assert_array_equal(doc.image, tifffile.imread(path))


def test_old_landscape_missing_boundary_has_warning(tmp_path, monkeypatch):
    folder, *_ = _background(tmp_path)
    report = _read(folder)
    report.pop('ridge_y')
    report['settings']['ridge'] = []
    report['source']['path'] = 'Z:/unrelated-user-file.fits'
    _edit(folder, report)

    def missing(*args):
        raise ValueError

    monkeypatch.setattr(io.bg_mask, 'find_boundary', missing)
    doc = io.load_file(folder/'corrected.fits')
    assert doc.ridge is None and doc.provenance['ridge_warning']


def test_develop_full_pipeline_and_reopen(tmp_path):
    folder, *_ = _background(tmp_path)
    path = folder/'corrected_16bit.tif'
    doc = io.load_file(path)
    untouched = doc.image.copy()
    settings = dev.Settings(auto_color=False, gains=(1.03, .94, 1.06), preserve=True,
                            curves=((.05, .15, .95), (.02, .49, .99), (0., .5, 1.), (0., .5, 1.)),
                            roi=(.1, .1, .8, .45))
    plan = dev.prepare(doc, roi=settings.roi)
    calibrated = dev.calibrate(doc.image, plan, settings)
    final = dev.finish(calibrated, plan, settings)
    pixels = dev.preview(doc, plan, settings, screen=False)
    destination = io.save_result(tmp_path/'새 결과', doc, plan, settings)
    assert io.read_settings(destination/'settings.json') == settings
    assert io.read_settings(destination/'report.json') == settings
    report = _read(destination)
    assert report['effective_gains'] == list(settings.gains)
    assert report['plan']['bounds'] == list(plan.bounds)
    assert report['source']['path'] == str(path)
    np.testing.assert_array_equal(doc.image, untouched)
    np.testing.assert_array_equal(calibrated[230:], doc.image[230:])
    with fits.open(destination/'calibrated.fits') as hdus:
        hdus.verify('exception')
        assert hdus[0].header['CRPIX1'] == 28.5
        assert hdus[0].header['BUNIT'] == 'ADU'
        assert 'Linear color calibration' in str(hdus[0].header['HISTORY'])
        assert 'VAR' not in hdus and 'COVERAGE' in hdus
        assert hdus['COVERAGE'].data[-1, -1] == 35678
        np.testing.assert_array_equal(hdus[0].data, np.moveaxis(calibrated, -1, 0))
    with tifffile.TiffFile(destination/'final_16bit.tif') as tif:
        assert tif.pages[0].dtype == np.uint16 and 34675 in tif.pages[0].tags
        np.testing.assert_array_equal(tif.asarray(), final)
    for name, expected in [('before.png', pixels.before), ('final.png', pixels.after)]:
        with Image.open(destination/name) as rendered:
            np.testing.assert_array_equal(np.asarray(rendered), expected)
    with pytest.raises(ValueError, match='선형'):
        io.load_file(destination/'final_16bit.tif')
    reopened = io.load_file(destination/'calibrated_16bit.tif')
    np.testing.assert_allclose(reopened.image, calibrated, rtol=0, atol=report['tiff']['scale']*.51)
    np.testing.assert_array_equal(reopened.ridge, doc.ridge)
    repeat = io.save_result(destination.parent, doc, plan, io.read_settings(destination/'settings.json'))
    assert repeat != destination
    np.testing.assert_array_equal(tifffile.imread(repeat/'final_16bit.tif'), final)


def test_monochrome_and_standalone_uint16(tmp_path):
    path = tmp_path/'별.tif'
    raw = np.arange(192*130, dtype=np.uint16).reshape(192, 130)
    tifffile.imwrite(path, raw)
    doc = io.load_file(path)
    settings = dev.Settings()
    plan = dev.prepare(doc)
    dest = io.save_result(tmp_path, doc, plan, settings)
    assert _read(dest)['tiff']['native_uint16']
    np.testing.assert_array_equal(fits.getdata(dest/'calibrated.fits'), raw)
    np.testing.assert_array_equal(tifffile.imread(dest/'calibrated_16bit.tif'), raw)
    assert tifffile.imread(dest/'final_16bit.tif').shape == (*raw.shape, 3)


def test_cancel_during_output_and_changed_peer(tmp_path):
    folder, *_ = _background(tmp_path)
    doc = io.load_file(folder/'corrected_16bit.tif')
    plan = dev.prepare(doc)
    root = tmp_path/'output'
    root.mkdir()
    old = root/'existing.txt'
    old.write_text('preserve')

    def cancel():
        if any(root.rglob('final_16bit.tif')):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        io.save_result(root, doc, plan, dev.Settings(), cancel)
    (folder/'corrected.fits').write_bytes(b'changed')
    with pytest.raises(ValueError, match='변경'):
        io.save_result(root, doc, plan, dev.Settings())
    assert list(root.iterdir()) == [old] and old.read_text() == 'preserve'


def test_reject_invalid_recipe(tmp_path):
    settings = asdict(dev.Settings())
    settings['gains'] = [.5, 1., -1.]
    path = tmp_path/'settings.json'
    for payload in (settings, {'settings': settings}, {'settings': {'path': 'evil'}}):
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            io.read_settings(path)
    path.write_text('not json')
    with pytest.raises(ValueError):
        io.read_settings(path)


@pytest.mark.parametrize('mono', [False, True])
def test_coordinate_export_preserves_input_and_metadata(tmp_path,mono):
    from astropy.wcs import WCS
    from starweave.platesolve import Solution

    pixels = _field()
    data = pixels[...,0] if mono else np.moveaxis(pixels,2,0)
    src = tmp_path/'입력.fits'
    base = fits.PrimaryHDU(data)
    base.header.update(BUNIT='ADU', EXPTIME=34., CRVAL1=8., CRVAL2=-9.)
    variance = np.full(data.shape[-2:],7.,dtype='f')
    fits.HDUList([base,fits.ImageHDU(variance,name='VAR')]).writeto(src)
    doc = io.load_file(src)
    plan = dev.prepare(doc)
    out = tmp_path/'saved'
    with pytest.raises(ValueError,match='좌표'):
        io.save_wcs(out,doc,plan)
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [122.,144.]
    wcs.wcs.crval = [95.,-13.]
    wcs.wcs.cdelt = [-.03,.03]
    wcs.wcs.ctype = ['RA---TAN','DEC--TAN']
    stars = np.arange(32,dtype=float).reshape(-1,2)+40.
    plan.solution = Solution(wcs,dict(matches=len(stars),rms_px=.12),stars)
    doc.ridge = np.linspace(12., 45., pixels.shape[1])
    doc.inverted = True
    plan.info['wcs_warning'] = '로컬 대조'
    def cancel():
        if any(out.rglob('solved.fits')):
            raise InterruptedError
    with pytest.raises(InterruptedError):
        io.save_wcs(out,doc,plan,check=cancel)
    assert not list(out.iterdir())
    folder = io.save_wcs(out,doc,plan)
    assert _read(folder)['wcs_warning']=='로컬 대조'
    reopened = io.load_file(folder/'solved.fits')
    assert reopened.inverted and reopened.provenance['ridge_source']=='saved boundary'
    np.testing.assert_array_equal(reopened.ridge,doc.ridge)
    with fits.open(folder/'solved.fits') as hdus:
        hdus.verify('exception')
        np.testing.assert_array_equal(hdus[0].data,data)
        np.testing.assert_array_equal(hdus['VAR'].data,variance)
        header=hdus[0].header
        assert header['SWMATCH']==len(stars) and header['SWRMS']==.12
        assert header['EXPTIME']==34. and header['BUNIT']=='ADU'
        solved=WCS(header,naxis=2)
    matched=np.loadtxt(folder/'matched_stars.csv',delimiter=',',skiprows=1)
    np.testing.assert_allclose(stars,matched[:,:2])
    np.testing.assert_allclose(solved.all_pix2world(stars,0),matched[:,2:])
    np.testing.assert_allclose(solved.all_pix2world(stars,0),wcs.all_pix2world(stars,0))
    assert fits.Header.fromtextfile(folder/'solution.wcs')['CRVAL1']==95.
