"""Offscreen workflow checks for linked previews, manual editing and publication."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from threading import Event
import time
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
from PIL import Image
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from starweave import bg_gui as gui
from starweave.gui import Window


def until(predicate):
    deadline = time.monotonic() + 8
    while not predicate():
        assert time.monotonic() < deadline, 'Background worker did not settle'
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()


def dispose(window, app):
    window.close()
    until(lambda: not window.busy and not window.isVisible())
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(app, tmp_path):
    window = gui.BackgroundWindow()
    window.resize(1100, 700)
    window.destination.setText(str(tmp_path))
    window.show()
    app.processEvents()
    yield window
    dispose(window, app)


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    path = tmp_path / '별 사진.TIF'
    path.touch()
    pixels = np.linspace(0, 1, 1600*240, dtype=np.float32).reshape(240, 1600)
    calls = SimpleNamespace(fits=[], renders=[], saved=[], exposure=[], path=path, pixels=pixels)

    def fit(image, settings, check):
        assert image is pixels
        calls.fits.append(settings)
        return SimpleNamespace(samples=np.array([[.2,.55],[.65,.2]]),
                               ridge=np.full(1600, 180) if settings.ridge else None,
                               inverted=settings.mode == 'inverted')

    def render(image, model, settings, check, kind='corrected'):
        assert image.shape[1] <= 1500
        calls.renders.append(kind)
        return image*.8 if kind == 'corrected' else image*.2

    def stretch(image, levels, exposure, bits):
        assert bits == 8
        calls.exposure.append((levels, exposure))
        return np.repeat(np.clip(image*220*2**exposure,0,255).astype(np.uint8)[...,None],3,axis=2)

    def save(destination, image, meta, model, settings, lv, exposure, check, before_lv=None):
        assert image is pixels and meta['name'] == 'source'
        calls.saved.append((destination, settings, lv, exposure, before_lv))
        return tmp_path

    monkeypatch.setattr(gui.io, 'load_image', lambda p, check: (pixels, {'name':'source'}))
    monkeypatch.setattr(gui.io, 'save_result', save)
    monkeypatch.setattr(gui.bg, 'fit', fit)
    monkeypatch.setattr(gui.bg, 'render', render)
    monkeypatch.setattr(gui.bg, 'levels', lambda data, model: (0., float(data.max())))
    monkeypatch.setattr(gui.bg, 'stretch', stretch)
    monkeypatch.setattr(gui.bg, 'presentation', lambda image, model, lv, exposure, bits:
                        stretch(image, lv, exposure, bits))
    return calls


def test_initial_fit_edit_linked_previews_save(ui, pipeline, tmp_path):
    w, calls = ui, pipeline
    w.load_file(calls.path)
    until(lambda: not w.busy)
    assert w.valid and len(calls.fits) == 1 and w.views[1].isChecked()
    assert w.brightness.currentIndex() == 0 and .79 < w.preview.levels[1] < .81
    assert w.preview.before_levels[1] > .99
    assert w.hist.values.shape == (3, 256)
    w.canvas.zoom(1.75)
    zoom = w.canvas.transform().m11()
    for i in (0,1,2,3):
        w.views[i].click()
        assert w.canvas.transform().m11() == zoom
    w.strength.setValue(65)
    w.color.setValue(43)
    assert not w.save_button.isEnabled()
    until(lambda: not w.busy)
    assert len(calls.fits) == 1
    renders = list(calls.renders)
    w.brightness.setCurrentIndex(1)
    until(lambda: not w.busy)
    assert w.preview.before_levels == w.preview.levels and .79 < w.preview.levels[1] < .81
    w.brightness.setCurrentIndex(2)
    w.exposure.setValue(17)
    until(lambda: not w.busy)
    assert w.preview.levels[1] > .99
    assert calls.renders == renders and len(calls.fits) == 1
    assert all(exp == 1.7 for lv,exp in calls.exposure[-2:])
    assert calls.exposure[2][1] == 0 and calls.exposure[2][0] != calls.exposure[0][0]
    w.save_button.click()
    until(lambda: not w.busy)
    destination, settings, lv, exp, before = calls.saved[0]
    assert destination == tmp_path and exp == 1.7 and lv == before == w.preview.levels
    assert settings.strength == .65 and settings.color == .43
    assert w.open_output.isVisible()


def test_markers_normalized_and_ridge_requires_two_x_positions(ui, pipeline):
    w = ui
    w.load_file(pipeline.path)
    until(lambda: not w.busy)
    w.tools[1].click()
    assert w.canvas.overlay
    pt = w.canvas.viewport().rect().center()
    QTest.mouseClick(w.canvas.viewport(), Qt.MouseButton.LeftButton, pos=pt)
    assert np.allclose(w.canvas.marks[0][1:], [.5, .5], atol=.02)
    w.tools[2].click()
    w.mark(.2,.25)
    w.mark(.2,.25,True)
    assert len(w.canvas.marks) == 1
    w.mark(.3,.3)
    w.mode.setCurrentIndex(3)
    w.tools[3].click()
    w.mark(.8,.25)
    w.mark(.8,.28)
    assert not w.busy and not w.save_button.isEnabled()
    w.mark(.1,.35)
    until(lambda: not w.busy)
    settings = pipeline.fits[-1]
    assert settings.mode == 'inverted'
    assert tuple(settings.ridge) == ((.1,.35),(.8,.28))
    assert tuple(settings.exclude) == ((.3,.3),)
    assert '상단 지면' in w.summary.text()
    w.views[1].click()
    assert not w.canvas.overlay and w.tools[0].isChecked()
    w.undo_button.click()
    assert not w.save_button.isEnabled()
    w.reset_button.click()
    until(lambda: not w.busy)
    assert not w.canvas.marks and w.valid and pipeline.fits[-1].mode == 'auto'


def test_low_glow_visible_for_land_only_and_reuses_fit(ui, pipeline):
    w = ui
    w.resize(1350, 870)
    w.load_file(pipeline.path)
    until(lambda: not w.busy)
    assert not w.low_glow.isVisible() and not w.low_glow.isEnabled()
    w.tools[3].click()
    w.mark(.08, .75)
    w.mark(.92, .78)
    until(lambda: not w.busy)
    assert w.low_glow.isVisible() and w.low_glow.isEnabled()
    assert w.low_glow.value() == 100
    previous = w.preview
    fits = len(pipeline.fits)
    pipeline.renders.clear()
    w.views[1].click()
    w.low_glow.setValue(0)
    w.low_glow.setValue(35)
    assert not w.save_button.isEnabled()
    until(lambda: not w.busy)
    assert w.valid and w.preview.model is previous.model and len(pipeline.fits) == fits
    assert w.preview.corrected is not previous.corrected
    assert w.preview.frames[0] is previous.frames[0]
    assert pipeline.renders == ['corrected', 'model']
    assert w.preview.settings.low_glow == .35
    w.save_button.click()
    until(lambda: not w.busy)
    assert pipeline.saved[-1][1].low_glow == .35
    w.diffuse.click()
    until(lambda: not w.busy)
    assert not w.low_glow.isVisible() and not w.low_glow.isEnabled()
    w.diffuse.click()
    until(lambda: not w.busy)
    assert w.low_glow.isEnabled() and w.low_glow.value() == 35
    w.mode.setCurrentIndex(1)
    until(lambda: not w.busy)
    assert not w.low_glow.isVisible()
    w.reset_button.click()
    until(lambda: not w.busy)
    assert w.preview.settings.low_glow == 1.


def test_failure_then_manual_recovery(ui, pipeline, monkeypatch):
    fit = gui.bg.fit
    def fail(image, settings, check):
        if not settings.include:
            raise ValueError('배경 샘플 부족')
        return fit(image, settings, check)
    monkeypatch.setattr(gui.bg, 'fit', fail)
    ui.load_file(pipeline.path)
    until(lambda: not ui.busy)
    assert '배경 샘플 부족' in ui.status.text()
    assert ui.fallback is not None and not ui.save_button.isEnabled()
    ui.tools[1].click()
    ui.mark(.7,.7)
    until(lambda: not ui.busy)
    assert ui.valid and ui.save_button.isEnabled()


def test_delayed_edit_does_not_overwrite_latest_settings(ui, pipeline, monkeypatch):
    ui.load_file(pipeline.path)
    until(lambda: not ui.busy)
    started, release = Event(), Event()
    render = gui.bg.render
    def slow(image, model, settings, check, kind='corrected'):
        started.set()
        assert release.wait(4)
        return render(image, model, settings, check, kind)
    monkeypatch.setattr(gui.bg, 'render', slow)
    ui.strength.setValue(55)
    until(started.is_set)
    ui.strength.setValue(40)
    ui.color.setValue(37)
    release.set()
    until(lambda: not ui.busy)
    assert ui.preview.settings.strength == .40 and ui.preview.settings.color == .37
    assert ui.valid and len(pipeline.fits) == 1
    ui.strength.setValue(20)
    ui.cancel_button.click()
    assert not ui.busy and not ui.save_button.isEnabled()
    ui.apply_button.click()
    until(lambda: not ui.busy)
    assert ui.preview.settings.strength == .20


def test_cancel_and_close_with_pending_stack_source(app, pipeline, monkeypatch):
    started = Event()
    def slow(path, check):
        started.set()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            check()
            time.sleep(.005)
        raise AssertionError('Waited too long')
    monkeypatch.setattr(gui.io, 'load_image', slow)
    main = Window()
    main.show()
    main.result = dict(fits=str(pipeline.path))
    main.bg_button.click()
    w = main.background_window
    until(started.is_set)
    assert w.path == pipeline.path and w.busy
    w.cancel_button.click()
    until(lambda: not w.busy)
    assert '취소' in w.status.text()
    started.clear()
    w.from_stack.click()
    until(started.is_set)
    main.close()
    until(lambda: main.background_window is None and not main.isVisible())
    dispose(main, app)


def test_failed_export_keeps_editable_preview(ui, pipeline, monkeypatch):
    ui.load_file(pipeline.path)
    until(lambda: not ui.busy)
    original = ui.preview
    def fail(*args, **kwargs):
        raise OSError('저장 공간을 확인하세요.')
    monkeypatch.setattr(gui.io, 'save_result', fail)
    ui.save_button.click()
    until(lambda: not ui.busy)
    assert '저장 공간' in ui.status.text()
    assert ui.preview is original and ui.save_button.isEnabled()
    assert not ui.open_output.isVisible()


def test_cancel_export_keeps_preview_and_source(ui, pipeline, monkeypatch):
    ui.load_file(pipeline.path)
    until(lambda: not ui.busy)
    started = Event()
    def delayed(*args, check, **kwargs):
        started.set()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            check()
            time.sleep(.005)
        raise AssertionError('Waited too long')
    monkeypatch.setattr(gui.io, 'save_result', delayed)
    ui.save_button.click()
    until(started.is_set)
    assert not ui.settings.isEnabled() and not ui.open_button.isEnabled()
    ui.cancel_button.click()
    until(lambda: not ui.busy)
    assert '취소' in ui.status.text() and ui.source.image is pipeline.pixels
    assert ui.save_button.isEnabled() and not ui.open_output.isVisible()


def test_real_tiff_png_match_and_linear_reopen(ui, tmp_path):
    # Exercise both modules without doubles, including the display encoding.
    yy, xx = np.indices((160, 224), dtype=np.float32)
    gradient = 3000 + 4*xx + (yy/5)**2
    rgb = np.stack([gradient, gradient*1.08, gradient*.78], axis=-1)
    rgb += np.random.default_rng(42).normal(0, 30, rgb.shape)
    path = tmp_path/'입력.tif'
    tifffile.imwrite(path, rgb.astype(np.uint16), photometric='rgb')
    ui.load_file(path)
    until(lambda: not ui.busy)
    assert ui.valid, ui.status.text()
    ui.exposure.setValue(-3)
    until(lambda: not ui.busy)
    ui.save_button.click()
    until(lambda: not ui.busy)
    assert ui.saved, ui.status.text()
    folder = ui.saved
    for i, name in enumerate(('before.png', 'corrected.png', 'model.png')):
        with Image.open(folder/name) as stored:
            disk = np.asarray(stored)
        frame = ui.preview.frames[i][0]
        displayed = np.ndarray(shape=disk.shape, dtype=np.uint8, buffer=frame.constBits(),
                               strides=(frame.bytesPerLine(), 3, 1))
        np.testing.assert_array_equal(displayed, disk)
    for name in ('corrected.fits', 'corrected_16bit.tif'):
        ui.load_file(folder/name)
        until(lambda: not ui.busy)
        assert ui.valid and ui.path.name == name, ui.status.text()
