import json
import numpy as np
import pytest
import tifffile
from astropy.io import fits

from starweave.formats import Frame, calibrate, prepare_calibration, read, validate_compatible


@pytest.mark.parametrize('code,turns', [(5,1), (6,-1), (3,2)])
def test_raw_rotation_after_sensor_calibration(code,turns):
    frame = Frame(np.arange(352,dtype='f').reshape(16,22),
                  dict(kind='raw', cfa='RGGB', white_balance=[1.4,1.,1.1],black=[1,2,3,4]))
    native = calibrate(frame,None)
    frame.meta['orientation']=code
    np.testing.assert_equal(calibrate(frame,None),np.rot90(native,turns))


def write_fit(path, data, **metadata):
    header = fits.Header(metadata)
    fits.writeto(path, data, header)
    return path


def test_restore_camera_only_from_matching_old_stack_report(tmp_path):
    data = np.ones((3, 70, 80), dtype='f')
    path = write_fit(tmp_path/'stack.fits', data, CREATOR='StarWeave 0.2.0', NCOMBINE=5, TERRAIN=True)
    report = dict(shape=[70,80,3],version='0.2.0',used=5,landscape=True,
                  reference_meta=dict(camera='NIKON D750',focal_length=20))
    (tmp_path/'report.json').write_text(json.dumps(report))
    meta = read(path).meta
    assert meta['camera']=='NIKON D750' and meta['focal_length']==20
    (tmp_path/'report.json').write_text(json.dumps(dict(report,used=4)))
    assert not read(path).meta['camera']


def prepare(root, *, dark=(), flat=(), bias=(), cancelled=lambda: False):
    return prepare_calibration(dark, flat, bias, root, lambda text: None, cancelled)


def test_tiff_native_units_channel_layout_and_mask(tmp_path):
    pixels = np.arange(21*31*3, dtype=np.uint16).reshape(21, 31, 3)*31
    for planar in ("separate", "contig"):
        path = tmp_path / f"원본 {planar}.TIFF"
        arr = np.moveaxis(pixels, -1, 0) if planar == "separate" else pixels
        tifffile.imwrite(path, arr, photometric="rgb", planarconfig=planar)
        frame = read(path)
        assert frame.data.dtype == np.float32 and frame.data.flags.c_contiguous
        np.testing.assert_array_equal(frame.data, pixels)
        np.testing.assert_array_equal(calibrate(frame, None), pixels)
        json.dumps(frame.meta, allow_nan=False)
    alpha = np.full((*pixels.shape[:2], 1), 65535, np.uint16)
    alpha[8, 2] = 0
    path = tmp_path / "alpha.tif"
    tifffile.imwrite(path, np.concatenate([pixels, alpha], -1), photometric="rgb",
                     extrasamples="unassalpha")
    f = read(path)
    assert f.meta["invalid_pixels"] == 1 and np.isnan(f.data[8, 2]).all()
    np.testing.assert_array_equal(f.data[1], pixels[1])


def test_fits_unsigned_primary_and_rgb_extension(tmp_path):
    pixels = np.array([[0, 1, 32000], [40000, 50000, 65535]], np.uint16)
    p = write_fit(tmp_path / "a.fit", pixels, EXPTIME=15, INSTRUME="MyCam")
    frame = read(p)
    np.testing.assert_array_equal(frame.data, pixels)
    assert frame.meta["exposure"] == 15 and frame.meta["camera"] == "MyCam"
    rgb = np.arange(3*12*17, dtype=np.float32).reshape(3, 12, 17)-256
    rgb[1, 5, 3] = np.nan
    p = tmp_path / "rgb.fts"
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({"EXPTIME": 25})),
                  fits.ImageHDU(rgb)]).writeto(p)
    frame = read(p)
    assert frame.meta["image_hdu"] == 1 and frame.meta["exposure"] == 25
    assert frame.meta["valid_pixels"] == 12*17-1 and frame.data.flags.c_contiguous
    np.testing.assert_array_equal(frame.data[0], rgb[:, 0, :].T)
    assert np.isnan(frame.data[5, 3]).all()
    json.dumps(frame.meta, allow_nan=False)


@pytest.mark.parametrize("dtype,blank", [("int16", 0), ("uint16", -32768)])
def test_fits_blank_is_a_stored_integer_before_scaling(tmp_path, dtype, blank):
    values = np.arange(24, dtype=dtype).reshape(4, 6)
    hdu = fits.PrimaryHDU(values)
    hdu.header["BLANK"] = blank
    p = tmp_path / "masked.fit"
    hdu.writeto(p)
    frame = read(p)
    assert np.isnan(frame.data[0, 0]) and frame.meta["invalid_pixels"] == 1
    np.testing.assert_array_equal(frame.data.ravel()[1:], values.ravel()[1:])


@pytest.mark.parametrize("pattern", ["RGGB", "BGGR", "GRBG", "GBRG"])
def test_bayer_visible_offsets_black_balance_and_measured_sites(tmp_path, pattern):
    row, col = np.indices((15, 21))
    letters = np.array(list(pattern))[(row%2)*2+col%2]
    color = np.select([letters == "R", letters == "G"], [400., 200.], 100.)
    raw = np.roll(color[:14, :20], (1, 1), (0, 1)).astype("uint16")
    p = write_fit(tmp_path / "cfa.fits", raw, BAYERPAT=pattern, XBAYROFF=1, YBAYROFF=1)
    frame = read(p)
    before = frame.data.copy()
    rgb = calibrate(frame, None)
    np.testing.assert_allclose(rgb, np.broadcast_to([400, 200, 100], rgb.shape))
    frame.meta.update(black=[600.]*4, white_balance=[2., 1., 1.5])
    output = calibrate(frame, None)
    np.testing.assert_allclose(output, np.broadcast_to([-400, -400, -750], rgb.shape))
    np.testing.assert_array_equal(frame.data, before)
    frame.data[8, 12] = np.nan
    frame.data[5, 5] += 200
    out = calibrate(frame, None)
    assert np.isnan(out[8, 12]).all()
    assert np.isfinite(out).all(2).sum() == raw.size-1
    for i, ch in enumerate(frame.meta["cfa"]):
        sy, sx = i//2, i%2
        color_index = "RGB".index(ch)
        expected = (frame.data[sy::2, sx::2]-600)*frame.meta["white_balance"][color_index]
        np.testing.assert_allclose(out[sy::2, sx::2, color_index], expected)


def test_matched_dark_no_double_bias_flat_and_dead_pixels(tmp_path):
    y, x = np.indices((52, 76))
    sensitivity = (1.+(x-37.5)*.008).astype("float32")
    signal = (350+50*np.cos(x/8)+30*np.sin(y/7)).astype("float32")
    dark = (106+(x+y)%5).astype("float32")
    bias = np.full_like(dark, 100.)
    def make(name, image, exp):
        return write_fit(tmp_path / (name+".fit"), image, EXPTIME=exp, ISO=1600)
    darks = [make(f"d{i}", dark+offset, 30.) for i, offset in enumerate((-1., 0., 1.))]
    # An outlier in one calibration frame is rejected by the pixelwise median.
    with fits.open(darks[2], mode="update") as hdus:
        hdus[0].data[12, 21] += 5000
    biases = [make("b", bias, .001)]
    flat1 = make("f1", 7000*sensitivity+bias, 2)
    flat2 = make("f2", 4400*sensitivity+bias, 1)
    light = read(make("l", dark+signal*sensitivity, 30))
    before = light.data.copy()
    work = tmp_path / "scratch"
    masters = prepare(work, dark=darks, bias=biases, flat=[flat1, flat2])
    np.testing.assert_allclose(calibrate(light, masters), signal, atol=.0002)
    np.testing.assert_array_equal(light.data, before)
    assert not list(work.iterdir())
    masters.flat[1, 1] = np.nan
    assert np.isnan(calibrate(light, masters)[1, 1])
    with pytest.raises(ValueError, match="노출"):
        calibrate(read(make("bad", before, 10)), masters)


def test_raw_black_subtracted_once_without_dark_and_color_flat(tmp_path):
    y, x = np.indices((10, 20))
    bias = np.where(x%2, 500, 600).astype("float32")
    raw = bias+100
    f = Frame(raw, {"kind": "raw", "cfa": "RGGB", "black": [600, 500, 600, 500]})
    np.testing.assert_allclose(calibrate(f, None), 100)
    rgb = np.broadcast_to(np.array([1300, 700, 840], np.float32), (10, 20, 3)).copy()
    flat = tmp_path / "bright.tif"
    tifffile.imwrite(flat, rgb, photometric="rgb")
    c = prepare(tmp_path / "scratch", flat=[flat])
    np.testing.assert_allclose(c.flat, 1)
    with pytest.raises(ValueError):
        calibrate(f, c)


def test_skip_invalid_calibration_and_cancel(tmp_path):
    data = np.full((12, 14), 100, np.float32)
    p = write_fit(tmp_path / "dark1.fit", data, EXPTIME=10, ISO=800)
    q = write_fit(tmp_path / "dark2.fit", data, EXPTIME=20, ISO=800)
    r = write_fit(tmp_path / "bias.fit", data, ISO=1600)
    work = tmp_path / "temp"
    with pytest.raises(ValueError, match="노출"):
        prepare(work, dark=[p, q])
    with pytest.raises(ValueError, match="ISO"):
        prepare(work, dark=[p], bias=[r])
    with pytest.raises(ValueError, match="여러 번"):
        prepare(work, dark=[p], flat=[p])
    with pytest.raises(InterruptedError):
        prepare(work, dark=[p], cancelled=lambda: True)
    assert not list(work.iterdir())
    for different in ({"cfa": "GRBG"}, {"shape": [10, 20]}, {"camera": "Nikon"}):
        first = {"kind": "raw", "shape": [8, 8], "cfa": "RGGB", "camera": "Canon"}
        with pytest.raises(ValueError):
            validate_compatible(first, dict(first, **different))


def test_unusable_and_multiframe_inputs_fail_without_guessing(tmp_path):
    p = tmp_path / "blank.tif"
    tifffile.imwrite(p, np.full((17, 17), np.nan, np.float32))
    with pytest.raises(ValueError, match="유효"):
        read(p)
    p = tmp_path / "multi.tif"
    tifffile.imwrite(p, np.full((2, 17, 17), 120, np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="페이지"):
        read(p)
    with pytest.raises(ValueError, match="확장자"):
        read(tmp_path / "invalid.jpg")
