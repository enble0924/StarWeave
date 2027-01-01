"""Quality judgments must generalize over image scale, orientation and seeing."""
import json

import numpy as np
import pytest

from starweave.quality import assess, measure
from starweave.registration import StarField


def _scene(axis_ratio=1., angle=0., width=3., rgb=False):
    rng = np.random.default_rng(119)
    h, w = 390, 500
    ridge = (310 + 9*np.sin(np.arange(w)/50)).astype(int)
    yy, xx = np.indices((h, w))
    sky = yy < ridge[None, :]
    data = rng.normal(480, 1.8, (h, w))
    centers = []
    ca, sa = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    for cy in range(40, 300, 56):
        for cx in range(40, 475, 56):
            x, y = cx+rng.uniform(-.4, .4), cy+rng.uniform(-.4, .4)
            dx, dy = np.mgrid[-26:27, -26:27][::-1]
            dx, dy = dx+cx-x, dy+cy-y
            major = ca*dx + sa*dy
            minor = ca*dy - sa*dx
            sigma = width/(2.35482*np.sqrt(axis_ratio))
            signal = 220*np.exp(-.5*((major/(sigma*axis_ratio))**2+(minor/sigma)**2))
            data[cy-26:cy+27, cx-26:cx+27] += signal
            centers.append([x, y])
    data[~sky] = 42000
    # One cosmic-ray hit and a missing region should not drive shape estimates.
    data[40, 40] = 150000.
    data[120:195, 22:85] = np.nan
    if rgb:
        data = data[..., None]*[.9, 1., 1.1]
    star = StarField(np.asarray(centers), np.ones(len(centers)), width)
    return data.astype(np.float32), star, ridge


@pytest.mark.parametrize("width", [3., 10.5])
@pytest.mark.parametrize("angle", [0., 43., 91., 145.])
def test_native_axis_ratio_at_narrow_and_broad_scales(width, angle):
    data, stars, ridge = _scene(axis_ratio=2.1, width=width, angle=angle)
    original = data.copy()
    result = measure(data, stars, ridge)
    assert abs(result["background"]-480.) < 1.
    assert result["shape_stars"] >= 20
    assert result["elongation"] == pytest.approx(2.1, abs=.18)
    assert result["trail_coherence"] > .9
    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(data, original)


def test_photometric_scaling_and_transparency_do_not_change_axis_ratio():
    data, stars, ridge = _scene(width=7., rgb=True)
    meta = measure(data, stars, ridge)
    scaled = measure(data/65535, stars, ridge)
    assert 1. <= meta["elongation"] < 1.08
    assert scaled["elongation"] == pytest.approx(meta["elongation"], rel=1e-4)
    assert scaled["background"] == pytest.approx(meta["background"]/65535, rel=1e-5)
    assert scaled["stellar_snr"] == pytest.approx(meta["stellar_snr"], rel=1e-4)


def test_relative_quality_rejects_only_clear_outliers():
    data, stars, ridge = _scene()
    baseline = measure(data, stars, ridge)
    baseline.update(stars=len(stars.xy), noise=1.8, fwhm=stars.fwhm)
    trailed, star2, ridge2 = _scene(axis_ratio=2., angle=37.)
    tracking = {**baseline, **measure(trailed, star2, ridge2)}
    same = [baseline.copy() for _ in range(8)]
    other = [tracking, dict(baseline, fwhm=6.5),
             dict(baseline, stars=13, background=1700., noise=5.),
             dict(baseline, stars=13), dict(baseline, background=2800.)]
    decisions = assess(same + other)
    assert all(not item["reject"] and item["warning"] == "" for item in decisions[:8])
    assert [item["reject"] for item in decisions[8:]] == [True, True, True, False, False]
    assert "늘어짐" in decisions[8]["warning"]
    assert "크기" in decisions[9]["warning"]
    assert "구름" in decisions[10]["warning"]
    assert decisions[11]["warning"] and decisions[12]["warning"] == ""
    assert all(0 <= item["quality"] <= 100 for item in decisions)
    assert max(i["quality"] for i in decisions[8:11]) < min(i["quality"] for i in decisions[:8])
    forced = assess(same + other, reference=8)
    assert not forced[8]["reject"] and "기준" in forced[8]["warning"]
    assert forced[:8] == decisions[:8] and forced[9:] == decisions[9:]
    json.dumps(decisions, allow_nan=False)


def test_short_sequences_and_uniform_broad_stars_are_kept():
    a = dict(stars=180, fwhm=3.0, noise=.0001, background=.01, elongation=1.1)
    b = dict(a, fwhm=10.5, elongation=2.3, noise=.0004)
    assert assess([]) == []
    for frames in [[b], [a, b], [a, a, b], [b]*8, [a, b]*4]:
        assert not any(item["reject"] for item in assess(frames))
    assert all(item["warning"] == "" for item in assess([b]*8))
    assert assess([a, a, b])[-1]["warning"]


def test_missing_measurements_have_no_spurious_quality_penalty():
    image = np.full((90, 90), np.nan, np.float32)
    field = StarField(np.array([[42., 50.], [36., 50.]]), np.ones(2), 2.2)
    meta = measure(image, field, None)
    assert meta["elongation"] is None and meta["background"] is None
    result = assess([meta]*6)
    assert not any(r["reject"] or r["warning"] for r in result)
    json.dumps([meta, result], allow_nan=False)


def test_neither_weak_shapes_nor_twilight_is_enough_to_exclude():
    base = dict(stars=210, fwhm=4.5, noise=18, background=480, elongation=1.2)
    items = [base]*7 + [dict(base, shape_stars=5, elongation=2.5),
                        dict(base, noise=65, background=3200)]
    results = assess(items)
    assert all(not decision["reject"] for decision in results)
    assert not results[-2]["warning"]
    assert "노이즈" in results[-1]["warning"]
