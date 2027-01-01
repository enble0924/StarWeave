"""Tests of the oriented stellar refinement independent of the halo stage."""
import json

import numpy as np
import pytest

from starweave import elongated


def _field(angle, ratio, rgb=False, coma=False):
    y, x = np.mgrid[:256, :320].astype('f')
    dx, dy = x - 166.3, y - 127.4
    u = np.cos(angle)*dx + np.sin(angle)*dy
    v = np.cos(angle)*dy - np.sin(angle)*dx
    if coma:
        spread = 1.2 + .15*np.maximum(u, 0.)
        wing = np.exp(-.5*((u/np.where(u>0., ratio, 2.))**2+(v/spread)**2))
        signal = .12*wing + .33*np.exp(-.5*((u/1.8)**2+(v/1.3)**2))
    else:
        signal = .45*np.exp(-.5*((u/(ratio*1.4))**2+(v/1.4)**2))
    sky = -.05 + x*.00008 + y*.00003
    if rgb:
        signal = signal[..., None]*[.5, .82, 1.]
        sky = sky[..., None]*[.8, 1., .75]
    sky += np.random.default_rng(339).normal(0., .0004, sky.shape)
    return (sky+signal).astype('f'), sky.astype('f')


@pytest.mark.parametrize('angle,ratio,rgb,coma', [
    (0., 5., False, False), (.47, 15., True, False),
    (1.54, 10., False, False), (-.77, 16., True, True)])
def test_oriented_wings(angle, ratio, rgb, coma):
    image, sky = _field(angle, ratio, rgb, coma)
    image.setflags(write=False)
    result = image.copy()
    active = np.ones(result.shape[:2], bool)
    info = elongated.refine(image, result, active, .00012, 1.)
    assert info['count'] >= 1
    assert np.linalg.norm(np.array(info['example']) - [166, 127]) < 4
    json.dumps(info, allow_nan=False)
    mask = abs(image-sky) > .004
    assert np.abs(result-sky)[mask].sum() < .12*np.abs(image-sky)[mask].sum()
    np.testing.assert_array_equal(result[:10], image[:10])


def test_ground_and_invalid_data_cannot_drive_corrections():
    image, _ = _field(.36, 14., True)
    active = np.ones(image.shape[:2], bool)
    active[189:] = False
    active[:, :20] = False
    outputs = []
    for ground in (800., -560.):
        image[189:] = ground
        image[:, :20, 1] = np.nan
        base = image.copy()
        info = elongated.refine(image, base, active, .00012, 1.)
        assert info['count']
        np.testing.assert_array_equal(base[~active], image[~active])
        outputs.append(base[active])
    np.testing.assert_array_equal(*outputs)


def test_dust_lane_broad_emission_and_round_stars_remain_unchanged():
    y, x = np.mgrid[:340, :430].astype('f')
    nebula = .08 + .03*np.exp(-.5*(((x-170)/82)**2+((y-74)/40)**2))
    nebula += .018*np.exp(-.5*((y-225-12*np.sin(.04*x))/5.)**2)
    nebula += .22*np.exp(-.5*(((x-230)/1.6)**2+((y-124)/1.6)**2))
    base = nebula.copy()
    info = elongated.refine(nebula, base, np.ones_like(base, bool), .0002, 1.)
    assert info == {'count': 0}
    np.testing.assert_array_equal(base, nebula)


def test_strength_and_cancellation():
    image, _ = _field(.35, 11.)
    active = np.ones(image.shape, bool)
    results = []
    for strength in (0., .5, 1.):
        result = image.copy()
        elongated.refine(image, result, active, .00012, strength)
        results.append(result)
    np.testing.assert_array_equal(results[0], image)
    np.testing.assert_allclose(results[1], .5*(image + results[2]), atol=1.e-7)
    events = []

    def stop():
        if events:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        elongated.refine(image, image.copy(), active, .00012, 1., stop, events.append)
