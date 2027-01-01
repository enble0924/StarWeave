"""Asymmetric, multi-lobed point sources distinct from tracking elongation."""
from dataclasses import asdict, replace
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from astropy.io import fits
from PySide6.QtWidgets import QApplication

import numpy as np
from starweave import coma as c, restoration as rst

def scene(kind='coma', color=True):
    y,x=np.mgrid[:320,:480].astype('f')
    base=.032+.000018*x+.000045*y
    centers=[(64.3,64.55), (180.17,59.83), (293.6,55.17), (404.5,71.38),
             (68.91,217.5), (174.4,216.2), (306.9,232.8), (400.2,214.78)]
    image = base.copy()
    for i,(cx,cy) in enumerate(centers):
        theta=i*.674
        u=(x-cx)*np.cos(theta)+(y-cy)*np.sin(theta)
        v=(y-cy)*np.cos(theta)-(x-cx)*np.sin(theta)
        s=1.+.09*i
        head=np.exp(-.5*((u/s)**2+(v/s)**2))
        wing=np.exp(-.5*(((u-3.5)/2.3)**2+(v/2.2)**2))
        if kind=='trefoil':
            wing=sum(np.exp(-.5*(((u-4.*np.cos(t))/1.7)**2+((v-4.*np.sin(t))/1.7)**2))
                     for t in [0,2*np.pi/3,4*np.pi/3])
        if kind=='pair':
            wing=3.*np.exp(-.5*(((u-5.5)/s)**2+(v/s)**2))
        if kind=='round':
            wing=0.
        if kind=='ellipse':
            wing=0.
            head=np.exp(-.5*(((u/s)/1.8)**2+(v/s)**2))
        star=.38*head+.067*wing
        if kind=='flat':
            star=np.minimum(star,.09)
        image += star
    rng=np.random.default_rng(981)
    if color:
        image = image[...,None]*np.array([1.15,1.,.8],'f')
    image += rng.normal(0,.0005,image.shape)
    return image,centers


def _shape(z, x, y):
    # Independent test of third central moment and axis ratio. In particular,
    # trefoil can have an almost perfect axis ratio even before correction.
    s = np.maximum(z-.0015,0.)
    s[(x-x[28,28])**2+(y-y[28,28])**2>12**2] = 0
    s /= s.sum()
    u,v = (s*x).sum(),(s*y).sum()
    d = (x-u)+1j*(y-v)
    odd = abs((s*d**3).sum())/(s*abs(d)**3).sum()
    trace = (s*abs(d)**2).sum()
    q = abs((s*d**2).sum())
    return odd,np.sqrt((trace+q)/(trace-q))


@pytest.mark.parametrize('kind',['coma','trefoil'])
@pytest.mark.parametrize('color',[False,True])
def test_asymmetric_wings_round_with_conserved_signal(kind,color):
    a,centers = scene(kind,color)
    orig = a.copy()
    out = c.restore(a)
    np.testing.assert_array_equal(a,orig)
    assert out.info['count'] >= 6
    assert out.info['after'] < .2*out.info['before']
    json.dumps(out.info,allow_nan=False)
    assert out.image.min() > .02
    changed = 0
    for cx,cy in centers:
        xx,yy = round(cx),round(cy)
        # Include the entire correction radius, up to 25 px, for photometry.
        y,x = np.mgrid[yy-28:yy+29,xx-28:xx+29]
        delta = out.image[y,x]-a[y,x]
        if not delta.any():
            continue
        changed += 1
        # No cross-channel transfer and no appreciable astrometric shift.
        np.testing.assert_allclose(delta.sum(axis=(0,1),dtype='d'),0.,atol=4.e-6)
        if color:
            delta = delta.mean(2)
        assert abs((delta*(x-cx)).sum()) < .12
        assert abs((delta*(y-cy)).sum()) < .12
        bg = .032+.000018*x+.000045*y
        old = a[y,x].mean(2)-bg*(2.95/3) if color else a[y,x]-bg
        before,_ = _shape(old,x,y)
        after,ratio = _shape(old+delta,x,y)
        assert after<.35*before and ratio<1.10
    assert changed>=6


@pytest.mark.parametrize('kind',['round','ellipse','pair','flat'])
def test_symmetric_close_pairs_and_clipped_cores_are_untouched(kind):
    a,_ = scene(kind)
    result = c.restore(a)
    assert result.info['count']==0
    np.testing.assert_array_equal(result.image,a)


def test_blank_ground_nan_and_strength():
    a,_ = scene('trefoil')
    a[55,180] = np.nan
    sky = np.ones(a.shape[:2],bool)
    sky[160:] = False
    sky[59,65] = False
    full = c.restore(a,sky=sky)
    assert full.info['count'] == 2
    np.testing.assert_array_equal(full.image[160:],a[160:])
    np.testing.assert_array_equal(full.image[:120,:220],a[:120,:220])
    np.testing.assert_array_equal(a,c.restore(a,strength=0.).image)
    mid = c.restore(a,sky=sky,strength=.55).image
    np.testing.assert_allclose(mid,a+.55*(full.image-a),atol=1.e-7,equal_nan=True)
    assert c.restore(np.ones((120,130),'f')).info['count']==0


def test_recipe_safety_and_interruption():
    old = asdict(rst.Settings(roundness=.75))
    del old['coma']
    assert rst.settings_from_dict(old).coma == 0.
    for value in (False,1.01,-.01,np.inf,np.nan):
        with pytest.raises(ValueError):
            rst.settings_from_dict(dict(old,coma=value))
    a,_ = scene()
    old = a.copy()
    messages = []
    def check():
        if len(messages)>=2:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        c.restore(a,check=check,progress=messages.append)
    np.testing.assert_array_equal(a,old)


def test_standalone_combined_and_fits_export(tmp_path):
    from starweave import develop as dev,develop_io as io
    a,_ = scene('trefoil')
    p = tmp_path/'별.fits'
    fits.writeto(p,np.moveaxis(a,-1,0))
    doc = io.load_file(p)
    plan = dev.prepare(doc)
    alone = rst.Settings(luma=0.,chroma=0.,strength=0.,coma=1.)
    s = dev.Settings(neutral=False,auto_color=False,restoration=alone)
    expected = c.restore(a).image
    np.testing.assert_array_equal(dev.restored(doc,plan,s),expected)
    out = io.save_result(tmp_path,doc,plan,s)
    assert io.read_settings(out/'settings.json') == s
    report = json.loads((out/'report.json').read_text(encoding='utf-8'))
    assert report['plan']['restoration']['coma']['count'] == 8
    np.testing.assert_array_equal(fits.getdata(out/'calibrated.fits'),np.moveaxis(expected,-1,0))
    mixed = replace(alone,fwhm=2.5,roundness=.5,luma=.3,strength=.2,iterations=2)
    base = rst.apply(a,replace(mixed,coma=0.)).image
    np.testing.assert_allclose(rst.apply(a,mixed).image,c.restore(base).image,atol=1.e-7)
    np.testing.assert_array_equal(a,doc.image)


def test_coma_panel_is_independent_and_inspectable():
    from starweave import develop_gui
    from starweave.restoration_gui import RestorationPanel
    app = QApplication.instance() or QApplication([])
    panel = RestorationPanel(develop_gui.Parameter)
    panel.state(True,True,False,False)
    panel.sync(rst.Settings(roundness=.75))
    panel.coma.spin.setValue(88)
    assert panel.values()==rst.Settings(roundness=.75,coma=.88)
    calls,examples = [],[]
    panel.requested.connect(calls.append)
    panel.inspect.connect(examples.append)
    panel.coma_only.click()
    assert calls==[rst.Settings(luma=0.,chroma=0.,strength=0.,coma=1.)]
    stats=dict(count=12,before=.32,after=.08,example=[69,81])
    panel.sync(calls[0],dict(coma=stats))
    panel.show_before(False)
    assert '코마 보정' in panel.metrics.text()
    assert '0.32 → 0.08' in panel.coma_report.text()
    panel.example.click()
    assert examples==[[69,81]]
    panel.state(True,True,True,False)
    assert not panel.coma.isEnabled() and not panel.coma_only.isEnabled()
    panel.deleteLater()
    app.processEvents()
