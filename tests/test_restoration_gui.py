"""Full-resolution restoration through the non-destructive Qt editor."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from threading import Event
import time

import numpy as np
from astropy.io import fits
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from starweave import develop_gui as gui


def wait(condition, seconds=40):
    end = time.monotonic()+seconds
    while not condition():
        assert time.monotonic()<end
        loop = QEventLoop()
        QTimer.singleShot(15,loop.quit)
        loop.exec()


def done(w):
    wait(lambda:not w.busy)
    assert w.valid,w.status.text()


@pytest.fixture
def editor(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=gui.DevelopWindow(restoration=True)
    w.resize(980,650)
    w.destination.setText(str(tmp_path))
    w.show()
    app.processEvents()
    rng=np.random.default_rng(34)
    image=rng.normal(.13,.002,(3,236,316)).astype('f')
    yy,xx=np.mgrid[:236,:316]
    for x,y in rng.uniform([10,10],[306,226],(42,2)):
        image+=.09*np.exp(-((xx-x)**2+(yy-y)**2)/4.)
    path=tmp_path/'선형.fits'
    fits.writeto(path,image)
    w.load_file(path)
    done(w)
    assert w.tabs.currentIndex()==3 and w.restore.details.isVisible()
    yield w
    w.close()
    wait(lambda:not w.busy and not w.isVisible())
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    app.processEvents()


def test_native_comparison_undo_and_save(editor):
    w=editor
    r=w.restore
    original=w.doc.image.copy()
    assert not r.compare.isEnabled() and not w.settings.restoration
    r.native.click()
    done(w)
    assert w.detail_pair and w.canvas.transform().m11()==1.
    r.recommended.click()
    done(w)
    assert w.settings.restoration and r.compare.isEnabled(),w.status.text()
    after=w.detail_pair
    assert after and w.preview.restoration_before is not None
    w.canvas.zoom(2)
    r.compare.click()
    assert w.view==0 and not w.busy and w.canvas.transform().m11()==2.
    assert w.detail_pair is after and w.restore.compare.isChecked()
    r.compare.click()
    assert w.view==1
    r.native.click()
    assert w.detail_pair is None
    QTest.mouseDClick(w.canvas.viewport(),Qt.MouseButton.LeftButton,pos=w.canvas.viewport().rect().center())
    done(w)
    assert w.detail_pair is not None
    r.native.click()
    applied=w.settings
    w.undo_button.click()
    done(w)
    assert w.settings.restoration is None and not r.compare.isEnabled()
    w.redo_button.click()
    done(w)
    assert w.settings==applied
    w.tabs.setCurrentIndex(0)
    cached=w.plan.restore['result']
    w.gains[0].spin.setValue(1.08)
    done(w)
    assert w.settings.restoration==applied.restoration and w.plan.restore['result'] is cached
    w.save_button.click()
    done(w)
    assert w.saved and gui.io.read_settings(w.saved/'settings.json')==w.settings,w.status.text()
    assert (w.saved/'before_restoration.png').is_file()
    expected=gui.dev.calibrate(cached.image,w.plan,w.settings)
    np.testing.assert_array_equal(fits.getdata(w.saved/'calibrated.fits'),np.moveaxis(expected,2,0))
    np.testing.assert_array_equal(w.doc.image,original)
    w.tabs.setCurrentIndex(3)
    r.remove.click()
    done(w)
    assert w.settings.restoration is None and w.settings.gains[0]==1.08


def test_manual_restore_and_cancel(editor,monkeypatch):
    w=editor
    r=w.restore
    r.luma.spin.setValue(72)
    r.chroma.spin.setValue(42)
    r.auto_psf.click()
    r.fwhm.spin.setValue(2.9)
    r.detail.spin.setValue(53)
    r.iterations.spin.setValue(3)
    assert not w.busy and w.settings.restoration is None and r.dirty
    w.save_button.click()
    assert not w.busy and not w.saved
    r.apply.click()
    done(w)
    active=w.settings.restoration
    assert active and (active.luma,active.chroma,active.strength,active.fwhm,active.iterations)==(.72,.42,.53,2.9,3)
    assert not r.dirty
    entered=Event()
    def slow(*args,check,**kwargs):
        entered.set()
        end=time.monotonic()+6
        while time.monotonic()<end:
            check()
            time.sleep(.005)
        raise AssertionError('cancel ignored')
    monkeypatch.setattr(gui.dev,'preview',slow)
    previous=w.preview
    r.recommended.click()
    wait(entered.is_set)
    assert not r.apply.isEnabled() and not w.save_button.isEnabled()
    w.cancel_button.click()
    done(w)
    assert w.settings.restoration==active and w.preview is previous and '취소' in w.status.text()
    entered.clear()
    w.doc.ridge=np.full(w.doc.image.shape[1],110.)
    w._state()
    w.protect.click()
    wait(entered.is_set)
    w.cancel_button.click()
    done(w)
    assert w.settings.protect and w.protect.isChecked() and w.preview is previous
    steps=len(w.history)
    entered.clear()
    w.undo_button.click()
    wait(entered.is_set)
    w.cancel_button.click()
    done(w)
    assert len(w.history)==steps and w.settings.restoration==active and not w.future


def test_nonlinear_history_and_monochrome(editor,tmp_path):
    w=editor
    mono=w.doc.image[...,0]
    header=fits.Header()
    header.add_history('Histogram Transformation')
    path=tmp_path/'히스토그램.fits'
    fits.writeto(path,mono,header)
    w.load_file(path)
    done(w)
    assert not w.restore.recommended.isEnabled() and '선형' in w.restore.status.text()
    path=tmp_path/'흑백.fits'
    fits.writeto(path,mono)
    w.load_file(path)
    done(w)
    assert w.tabs.currentIndex()==3
    assert w.restore.apply.isEnabled() and not w.restore.chroma.isEnabled()


def test_spatial_controls_and_fallback(editor):
    w=editor
    r=w.restore
    assert r.spatial.isChecked() and r.spatial.isEnabled() and not r.field.isVisible()
    r.spatial.click()
    assert r.dirty and not r.values().spatial and not w.busy
    r.detail.spin.setValue(0)
    assert not r.spatial.isEnabled()
    r.detail.spin.setValue(45)
    r.auto_psf.click()
    assert not r.spatial.isEnabled() and r.fwhm.isEnabled()
    r.revert.click()
    assert r.spatial.isChecked() and r.auto_psf.isChecked() and not r.dirty
    r.spatial.click()
    r.apply.click()
    done(w)
    assert not r.active.spatial and not r.field.isVisible()
    r.sync(r.active,dict(deconvolved=True,spatial=False,warning='표본 부족 · 단일 PSF 사용'))
    assert '표본 부족' in r.status.text() and not r.field.isVisible()


def test_spatial_diagram_navigation_and_history(editor,monkeypatch):
    w=editor
    r=w.restore
    rst=gui.dev.rst
    # Fixed geometry isolates the widget from the estimator's confidence cutoff.
    field=dict(rows=3,cols=4,nodes=[
        dict(x=x,y=y,major=3.+x,minor=2.1,angle=45.+60.*x,confidence=.2 if y>.8 else .9)
        for y in (.05,.5,.95) for x in (.05,.35,.65,.95)])
    def apply(a,s,**kw):
        return rst.Result(a.copy(),dict(deconvolved=True,spatial=s.spatial,
                                        field=field if s.spatial else None,fwhm=3.1,stars=85,warning=''))
    monkeypatch.setattr(rst,'apply',apply)
    r.recommended.click()
    done(w)
    assert r.active.spatial and r.field.isVisible() and len(r.field.cells)==12
    assert r.field.legend.isVisible() and '위치별' in r.metrics.text()
    assert not r.field.cells[0].icon().isNull()
    assert '전체 PSF' in r.field.cells[-1].toolTip()
    r.field.cells[0].click()
    done(w)
    assert w.detail_center==(.05,.05) and r.field.cells[0].isChecked()
    r.compare.click()
    r.field.cells[-1].click()
    done(w)
    assert w.detail_center==(.95,.95) and r.field.cells[-1].isChecked()
    assert w.view==0 and not r.field.cells[0].isChecked() and w.canvas.transform().m11()==1.
    r.native.click()
    assert w.detail_center is None and not any(cell.isChecked() for cell in r.field.cells)
    r.spatial.click()
    assert r.field.isVisible() and r.dirty and w.settings.restoration.spatial
    r.apply.click()
    done(w)
    assert not r.active.spatial and not r.field.isVisible()
    w.undo_button.click()
    done(w)
    assert r.spatial.isChecked() and r.field.isVisible()
    r.remove.click()
    done(w)
    assert not r.field.isVisible() and not r.field.cells
