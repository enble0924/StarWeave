"""Black-box checks of measured scene fidelity, products and safe publication."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
import tifffile

from starweave import formats, products, spcc
from starweave.pipeline import Cancelled, Options, stack


def _digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


@pytest.fixture
def sequence(tmp_path):
    # Evaluate a translated analytic PSF independently for every exposure so
    # this test cannot accidentally undo the integrator's interpolation errors.
    rng = np.random.default_rng(33714)
    h, w = 240, 320
    shifts = [(4.20, 1.80), (-3.60, 3.20), (0., 0.),
              (1.65, -4.35), (-2.40, -2.70), (.65, .30)]
    stars = [(55.35, 54.72, 1250.)]
    while len(stars) < 80:
        x, y = rng.uniform([16, 17], [w-16, h-17])
        if 115 < x < 212 and 115 < y < 199:
            continue
        if all((x-xx)**2+(y-yy)**2 > 14**2 for xx, yy, _ in stars):
            stars.append((x, y, rng.uniform(200, 950)))
    directory = tmp_path / "라이트 프레임"
    directory.mkdir()
    images = []
    for i, (dx, dy) in enumerate(shifts):
        image = 790. + rng.normal(0., 4., (h, w))
        for x, y, amplitude in stars:
            cx, cy = round(x+dx), round(y+dy)
            yy, xx = np.mgrid[cy-7:cy+8, cx-7:cx+8]
            image[yy, xx] += amplitude*np.exp(-((xx-x-dx)**2+(yy-y-dy)**2)/(2*1.30**2))
        if i == 2:
            # The requested reference itself contains a bright one-frame event.
            image[157, 160] += 22000.
            reference_psf = image[48:62, 49:63].copy()
        wcs = WCS(naxis=2)
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        wcs.wcs.crval = [125.07, -19.342]
        wcs.wcs.crpix = [w*.5+.6+dx, h*.5+1.1+dy]
        wcs.wcs.cd = [[-.00025, .00003], [.00003, .00025]]
        hdr = wcs.to_header()
        hdr["EXPTIME"] = 12.5
        hdr["INSTRUME"] = "Nikon D750"
        hdr["FOCALLEN"] = 50. if i == 2 else 49.
        hdr["XPIXSZ"] = 5.97
        hdr["YPIXSZ"] = 5.96
        path = directory / f"별 {i}.fits"
        fits.writeto(path, image.astype("float32"), hdr)
        images.append(path)
    opts = Options(lights=images, reference=images[2], output=tmp_path/"스태킹 결과")
    return opts, reference_psf


def _check_world_coordinates(reference, stacked, bounds):
    x0, y0, x1, y1 = bounds
    test_xy = np.array([[0., 0.], [x1-x0-1., y1-y0-1.], [61.3, 133.7]])
    input_wcs = WCS(fits.getheader(reference))
    output_wcs = WCS(fits.getheader(stacked))
    assert output_wcs.has_celestial
    np.testing.assert_allclose(output_wcs.all_pix2world(test_xy, 0),
                               input_wcs.all_pix2world(test_xy+[x0, y0], 0),
                               rtol=0, atol=1e-9)


def _check_products(result):
    report = json.loads(Path(result["report"]).read_text(encoding="utf-8"))
    meta = formats.read(result["fits"]).meta
    assert meta['camera'] == 'Nikon D750'
    assert meta['focal_length'] == 50. and meta['pixel_um'] == 5.97
    if 'osc:Nikon_D750' in spcc.profiles():
        assert spcc.suggest_profile(meta['camera']) == 'osc:Nikon_D750'
    with fits.open(result["fits"]) as frames:
        header = frames[0].header
        assert header['YPIXSZ'] == 5.96
        assert header["NCOMBINE"] == 6 and header["EXPTIME"] == 75.
        assert header["BITPIX"] == -32 and not header["TERRAIN"]
        signal = frames[0].data.copy()
        coverage = frames["COVERAGE"].data.copy()
        rejected = frames["REJECTED"].data.copy()
    assert signal.ndim == 2 and signal.shape == coverage.shape == rejected.shape
    assert np.isfinite(signal).all()
    assert (rejected >= 0).all() and (rejected < coverage).all()
    assert int(rejected.sum()) == report["rejected_samples"]
    encoded = tifffile.imread(result["tiff"])
    assert encoded.dtype == np.uint16 and encoded.shape == signal.shape
    t = report["tiff"]
    decoded = encoded.astype(float) * t["scale"] + t["offset"]
    np.testing.assert_allclose(decoded, signal, rtol=0, atol=.501*t["scale"])
    for key in ("preview", "before"):
        with Image.open(result[key]) as png:
            assert png.size == signal.shape[::-1]
            png.verify()
    _check_world_coordinates(result["reference"], result["fits"], report["bounds"])
    return signal, coverage, rejected, report


def test_raw_camera_without_pixel_pitch_does_not_guess_sensor_size(tmp_path):
    meta = dict(kind='raw', camera='D750', focal_length=20.)
    info = dict(reference_meta=meta, used=3, method='average', landscape=False, total_exposure_s=30.)
    signal = np.arange(16*20*3, dtype=np.float32).reshape(16, 20, 3)
    count = np.full(signal.shape[:2], 3, dtype=np.int32)
    products.write_products(tmp_path, signal, signal, count, np.zeros_like(count), info, lambda: None)
    path = tmp_path/'stack.fits'
    header = fits.getheader(path)
    assert 'XPIXSZ' not in header and 'YPIXSZ' not in header
    restored = formats.read(path)
    assert restored.meta['camera'] == 'D750' and restored.meta['focal_length'] == 20.
    np.testing.assert_array_equal(restored.data, signal)


def test_measured_star_quality_transient_wcs_crop_and_no_overwrite(sequence):
    opts, reference_psf = sequence
    original_hashes = {path: _digest(path) for path in opts.lights}
    events = []
    result = stack(opts, progress=lambda n, text, frame: events.append(n))
    assert events[0] == 0 and events[-1] == 100 and np.all(np.diff(events) >= 0)
    assert Path(result["reference"]) == opts.reference
    assert result["used"] == result["total"] == len(opts.lights)
    signal, coverage, rejected, report = _check_products(result)
    assert report["requested_method"] == "auto" and report["method"] == "clip"
    assert signal.shape == (240, 320) and report["bounds"] == [0, 0, 320, 240]
    assert coverage.min() == 1 and coverage.max() == 6
    assert coverage[157, 160] == 6 and rejected[157, 160] >= 1
    assert abs(signal[157, 160]-790) < 10
    blank = signal[125:187, 125:201]
    assert np.std(blank) < 2.2
    # Check astrometry and aperture flux in scientific units, independently
    # of per-frame fit scores, quality estimates and stretch parameters.
    patch = signal[48:62, 49:63].astype(float)-790
    yy, xx = np.mgrid[48:62, 49:63]
    aperture = (xx-55.35)**2+(yy-54.72)**2 < 5.5**2
    np.testing.assert_allclose([np.average(xx[aperture], weights=patch[aperture]),
                                np.average(yy[aperture], weights=patch[aperture])],
                               [55.35, 54.72], rtol=0, atol=.08)
    np.testing.assert_allclose(patch[aperture].sum(), (reference_psf-790)[aperture].sum(), rtol=.02)
    previous = {p: _digest(p) for p in Path(result["directory"]).iterdir() if p.is_file()}

    cropped = stack(replace(opts, crop=True))
    assert cropped["directory"] != result["directory"]
    smaller, count, clipped, cropped_report = _check_products(cropped)
    x0, y0, x1, y1 = cropped_report["bounds"]
    assert 0 < x0 < 15 and 0 < y0 < 15 and 305 < x1 < 320 and 225 < y1 < 240
    np.testing.assert_array_equal(count, 6)
    np.testing.assert_allclose(smaller, signal[y0:y1, x0:x1], atol=.005, rtol=0)
    np.testing.assert_array_equal(clipped, rejected[y0:y1, x0:x1])
    assert not list(opts.output.glob(".starweave-*"))
    for path, digest in {**original_hashes, **previous}.items():
        assert _digest(path) == digest


@pytest.mark.parametrize("phase", [70, 95])
def test_cancel_mid_stack_or_during_export_leaves_no_partial_products(sequence, phase):
    opts, _ = sequence
    opts.output.mkdir()
    sentinel = opts.output / "기존 작업.tif"
    sentinel.write_bytes(b"previous session")
    before = {p: _digest(p) for p in [sentinel, *opts.lights]}
    state = {"percent": 0}

    def observe(n, text, frame):
        state["percent"] = n

    with pytest.raises(Cancelled):
        stack(opts, progress=observe, cancelled=lambda: state["percent"] >= phase)
    assert state["percent"] >= phase
    assert list(opts.output.iterdir()) == [sentinel]
    assert all(_digest(path) == digest for path, digest in before.items())
