"""Round-trip checks independent of the background fitter and its tuning."""
from dataclasses import dataclass
from datetime import datetime
import json
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from PIL import Image

from starweave import background_io as io


@dataclass
class Settings:
    strength: float = 0.75
    ridge: tuple = ((0., 0.8), (1., 0.9))


def _render(image, model, settings, check, kind='corrected'):
    check()
    if kind == 'model':
        return np.ones_like(image) * model.delta
    return image - model.delta


def _stretch(data, lv, exposure=0., bits=8):
    rgb = np.repeat(data[..., None], 3, -1) if data.ndim == 2 else data
    x = np.clip((np.nan_to_num(rgb, nan=lv[0])-lv[0]) * 2**exposure / (lv[1]-lv[0]), 0., 1.)
    return np.rint(x * (2**bits-1)).astype(f'uint{bits}')


def _presentation(data, model, lv, exposure=0., bits=8, *, top=0, shape=None):
    # The bottom of the test image crosses a strip boundary in the TIFF.
    # Separate rendering there must use absolute rows, including the last strip.
    rgb = _stretch(data, lv, exposure, bits)
    h = (shape or data.shape)[0]
    rgb[top + np.arange(len(data)) >= h*.73] //= 2
    return rgb


@pytest.fixture
def export(monkeypatch, tmp_path):
    monkeypatch.setattr(io.background, 'render', _render)
    monkeypatch.setattr(io.background, 'stretch', _stretch)
    monkeypatch.setattr(io.background, 'presentation', _presentation)

    def save(image, meta, delta=0., check=lambda: None, before_lv=None):
        model = SimpleNamespace(delta=delta, info={'sky': True}, ridge=None,
                                samples=np.array([[.5, .5]], np.float32))
        return io.save_result(tmp_path/'결과', image, meta, model, Settings(),
                              (0., 65535.), exposure=.25, check=check, before_lv=before_lv)
    return save


def _report(folder):
    return json.loads((folder/'report.json').read_text(encoding='utf-8'))


def test_uint16_exact_codes_view_and_collision(export, tmp_path, monkeypatch):
    class SameTime(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr(io, 'datetime', SameTime)
    path = tmp_path/'별과 산.TIF'
    source = np.random.default_rng(2).integers(1000, 65000, (275, 136, 3), dtype=np.uint16)
    tifffile.imwrite(path, source, photometric='rgb')
    image, meta = io.load_image(path)
    assert image.dtype == np.float32 and image.flags.c_contiguous
    assert meta['path'] == str(path.resolve())
    folder = export(image, meta, delta=123.)
    other = export(image, meta, delta=1., before_lv=(500., 50000.))
    assert folder != other and folder.parent == other.parent
    assert {p.name for p in folder.iterdir()} == {
        'corrected.fits', 'corrected_16bit.tif', 'view_16bit.tif', 'before.png',
        'corrected.png', 'model.png', 'report.json'}
    corrected = image - 123.
    np.testing.assert_array_equal(tifffile.imread(folder/'corrected_16bit.tif'), source-123)
    np.testing.assert_array_equal(fits.getdata(folder/'corrected.fits'), np.moveaxis(corrected, -1, 0))
    with tifffile.TiffFile(folder/'view_16bit.tif') as tf:
        assert tf.pages[0].dtype == np.uint16 and 34675 in tf.pages[0].tags
        np.testing.assert_array_equal(tf.asarray(), _presentation(corrected, None, (0., 65535.), .25, 16))
    for name, pixels in [('before.png', image), ('corrected.png', corrected)]:
        with Image.open(folder/name) as preview:
            np.testing.assert_array_equal(np.asarray(preview), _presentation(pixels, None, (0., 65535.), .25))
    info = _report(folder)
    assert info['preview']['same_levels'] and not _report(other)['preview']['same_levels']
    with Image.open(other/'before.png') as before:
        np.testing.assert_array_equal(np.asarray(before), _presentation(image, None, (500., 50000.), .25))
    assert info['tiff']['scale'] == 1. and info['tiff']['offset'] == 0.
    assert info['settings']['ridge'] == [[0, .8], [1., .9]]
    assert info['samples'] == [[.5, .5]] and info['model']['sky']
    np.testing.assert_array_equal(image, source)
    np.testing.assert_array_equal(tifffile.imread(path), source)


@pytest.mark.parametrize('dtype', ['uint16', 'float32'])
def test_shared_signed_tiff_scale(export, tmp_path, dtype):
    path = tmp_path/'sky.tiff'
    source = np.arange(13*32*3, dtype=dtype).reshape(13, 32, 3)
    if dtype == 'float32':
        source[0] = np.nan
    tifffile.imwrite(path, source, photometric='rgb')
    image, meta = io.load_image(path)
    folder = export(image, meta, delta=523.5)
    corrected = image - 523.5
    info = _report(folder)['tiff']
    assert info['offset'] == np.nanmin(corrected) < 0 and info['scale'] > 0
    codes = tifffile.imread(folder/'corrected_16bit.tif')
    decoded = codes.astype(float) * info['scale'] + info['offset']
    finite = np.isfinite(corrected)
    np.testing.assert_allclose(decoded[finite], corrected[finite], atol=info['scale']*.5001, rtol=0)
    assert np.all(codes[~finite] == 0)
    restored, _ = io.load_image(folder/'corrected.fits')
    np.testing.assert_array_equal(restored, corrected)


def test_fits_wcs_unsigned_ancillary_coverage_and_invalid_pixels(tmp_path, export):
    path = tmp_path/'은하.fit'
    image = np.arange(18*17, dtype=np.uint16).reshape(18, 17) + 30000
    signal = fits.PrimaryHDU(image)
    signal.header.update(CRPIX1=32.3, CTYPE1='RA---TAN', EXPTIME=12., BUNIT='ADU', DATAMIN=30000)
    coverage = np.full_like(image, 44000)
    coverage[:, :2] = 0
    hdus = [signal, fits.ImageHDU(coverage, name='COVERAGE'),
            fits.ImageHDU(image, name='REJECTED'), fits.ImageHDU(image, name='TRAILS'),
            fits.ImageHDU(image, name='SCI'), fits.ImageHDU(image[:-2], name='MASK')]
    fits.HDUList(hdus).writeto(path, checksum=True)
    original = path.read_bytes()
    data, meta = io.load_image(path)
    assert meta['dtype'] == 'uint16' and meta['invalid_pixels'] == 36
    assert np.isnan(data[:, :2]).all()
    np.testing.assert_array_equal(data[:, 2:], image[:, 2:])
    folder = export(data, meta, delta=5.)
    with fits.open(folder/'corrected.fits') as result:
        result.verify('exception')
        hdr = result[0].header
        assert hdr['CRPIX1'] == 32.3 and hdr['EXPTIME'] == 12 and hdr['BUNIT'] == 'ADU'
        assert not any(k in hdr for k in ('BSCALE', 'BZERO', 'CHECKSUM', 'DATAMIN', 'BLANK'))
        np.testing.assert_array_equal(result[0].data, data - 5.)
        np.testing.assert_array_equal(result['COVERAGE'].data, coverage)
        np.testing.assert_array_equal(result['REJECTED'].data, image)
        assert 'TRAILS' in result and 'SCI' not in result and 'MASK' not in result
    assert _report(folder)['fits']['skipped_hdus'] == ['SCI', 'MASK']
    assert path.read_bytes() == original


def test_fits_bayer_extension_and_blank(tmp_path, export):
    src = tmp_path/'raw.fts'
    bayer = np.tile(np.array([[360, 200], [200, 90]], np.int16), (18, 21))
    bayer[:2] = -100
    hdu = fits.ImageHDU(bayer, name='SCI')
    hdu.header.update(BAYERPAT='RGGB', BLANK=-100, CRPIX2=23.1)
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({'EXPTIME': 45.})), hdu]).writeto(src)
    image, meta = io.load_image(src)
    assert meta['demosaiced'] and meta['shape'] == [36, 42, 3]
    assert np.isnan(image[:2]).all()
    np.testing.assert_array_equal(image[10, 10], [360, 200, 90])
    output = export(image, meta)/'corrected.fits'
    hdr = fits.getheader(output)
    assert 'BAYERPAT' not in hdr and 'BLANK' not in hdr
    assert hdr['CRPIX2'] == 23.1 and hdr['EXPTIME'] == 45.
    np.testing.assert_array_equal(io.load_image(output)[0], image)


@pytest.mark.parametrize('shape', [(1, 20, 17), (3, 20, 17), (20, 17, 3)])
def test_preserve_fits_axis_order_and_compressed_aux(tmp_path, export, shape):
    path = tmp_path/'rgb.fits'
    source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    signal = fits.CompImageHDU(source, name='SCI')
    signal.header.update(CRPIX2=9.5, CRPIX3=13.5)
    weights = np.ones((20, 17), np.uint16)
    aux = fits.CompImageHDU(weights, name='COVERAGE')
    fits.HDUList([fits.PrimaryHDU(), signal, aux]).writeto(path)
    pixels, meta = io.load_image(path)
    dest = export(pixels, meta)/'corrected.fits'
    with fits.open(dest) as products:
        products.verify('exception')
        np.testing.assert_array_equal(products[0].data, source)
        np.testing.assert_array_equal(products[1].data, weights)
        assert products[0].header['CRPIX3'] == 13.5
    np.testing.assert_array_equal(io.load_image(dest)[0], pixels)


def test_cancel_after_partial_write_and_changed_source(tmp_path, export):
    path = tmp_path/'mono.tiff'
    tifffile.imwrite(path, np.ones((225, 50), np.float32))
    data, meta = io.load_image(path)
    root = tmp_path/'결과'
    root.mkdir()
    sentinel = root/'existing'
    sentinel.write_text('keep')

    def stop():
        if any(root.rglob('corrected_16bit.tif')):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        export(data, meta, check=stop)
    assert list(root.iterdir()) == [sentinel]
    tifffile.imwrite(path, np.ones((10, 10), np.float32))
    with pytest.raises(ValueError, match='변경'):
        export(data, meta)
    assert list(root.iterdir()) == [sentinel]


def test_input_format_validation(tmp_path):
    path = tmp_path/'display.tif'
    tifffile.imwrite(path, np.ones((8, 8), np.uint8))
    with pytest.raises(ValueError, match='16비트'):
        io.load_image(path)
    with pytest.raises(ValueError, match='선형'):
        io.load_image(tmp_path/'test.jpg')
