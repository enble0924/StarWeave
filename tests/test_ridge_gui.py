"""Stacking boundary edits, repair using a confirmed reference, and map access."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path
from threading import Event
import time

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QEventLoop, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from starweave import gui, ridge, ridge_gui


def wait(predicate):
    deadline = time.monotonic()+8
    while not predicate():
        assert time.monotonic() < deadline, 'Qt worker did not finish'
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    w = gui.Window()
    w.destination.setText(str(tmp_path))
    w.resize(990, 650)
    w.show()
    app.processEvents()
    yield w
    w.close()
    wait(lambda: not w.isVisible() and w.job is None)
    app.processEvents()


@pytest.fixture
def photos(tmp_path):
    data = np.full((240, 480), 256, np.uint16)
    data[160:] = 32
    paths = [tmp_path/f'원본 {i}.tif' for i in range(3)]
    for path in paths:
        tifffile.imwrite(path, data)
    return paths


def editor(w):
    dialog = w.ridge_dialog
    wait(lambda: dialog.job is None)
    QApplication.processEvents()
    return dialog


def click(view, x, y, button=Qt.MouseButton.LeftButton):
    QTest.mouseClick(view.viewport(), button, pos=view.mapFromScene(x+.5, y+.5))


def test_partial_edits_and_stack_reference(window, photos, monkeypatch):
    w = window
    line = np.full(480, 160.)
    monkeypatch.setattr(ridge_gui.terrain, 'horizon', lambda *_: line)
    assert not w.ridge_button.isEnabled()
    w.add_files(photos)
    w.table.selectRow(1)
    w.ridge_button.click()
    d = editor(w)
    assert d.path == photos[1] and d.apply.isEnabled()
    view = d.view
    click(view, 47, 139)
    assert not d.apply.isEnabled()
    click(view, 128, 132)
    assert d.apply.isEnabled() and len(view.points) == 2
    assert view.boundary[70] < 140 and view.boundary[178] == 160
    d.actual.click()
    assert view.transform().m11() == 1.
    click(view, 128, 132, Qt.MouseButton.RightButton)
    assert not d.apply.isEnabled()
    d.undo.click()
    assert d.apply.isEnabled()
    d.reset.click()
    assert not view.points and view.boundary is line
    d.undo.click()
    d.overlay.click()
    click(view, 280, 100)
    assert len(view.points) == 2
    d.overlay.click()
    points = view.points
    d.apply.click()
    assert w.ridge_dialog is None and w.ridge_points == points
    assert w.mode.currentIndex() == 2 and w.reference.currentData() == str(photos[1])
    assert w.ridge_hint.isVisible()
    w.ridge_button.click()
    d = editor(w)
    assert d.view.points == points
    d.reset.click()
    d.reject()
    assert w.ridge_points == points
    received = []
    def stack(options, progress, cancelled):
        received.append(options)
        raise gui.Cancelled()
    monkeypatch.setattr(gui, 'stack', stack)
    w.start_button.click()
    wait(lambda: not w.busy)
    assert received[0].ridge_points == points
    assert received[0].reference == photos[1] and received[0].mode == 'landscape'
    w.reference.setCurrentIndex(3)
    assert not w.ridge_points and w.ridge_source is None
    w.mode.setCurrentIndex(1)
    assert not w.ridge_button.isEnabled()


def test_no_automatic_ridge_drag_and_pan(window, photos, monkeypatch):
    w = window
    monkeypatch.setattr(ridge_gui.terrain, 'horizon', lambda *_: None)
    w.add_files(photos)
    w.ridge_button.click()
    d = editor(w)
    assert not d.apply.isEnabled()
    view = d.view
    click(view, 20, 110)
    click(view, 462, 136)
    assert d.apply.isEnabled()
    points = view.points
    start = view.mapFromScene(view._at(0))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=start+QPoint(1, 1))
    assert view.points == points
    def drag(pos):
        end = pos+QPoint(12, 25)
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        QTest.mouseMove(view.viewport(), end)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    drag(start)
    assert view.points[0][1] > points[0][1]
    d.undo.click()
    assert view.points == points
    drag(view.mapFromScene(230., 140.))
    assert view.points == points
    d.apply.click()
    w.table.selectRow(0)
    w.remove_selected()
    assert w.ridge_points == () and w.ridge_source is None


def test_repair_prompts_confirm_reference_and_update_comparison(window, photos, monkeypatch, tmp_path):
    w = window
    source = tmp_path/'stack.fits'
    monkeypatch.setattr(ridge, 'reference_path', lambda p: photos[1])
    picks = iter((source, photos[0], source, photos[1]))
    monkeypatch.setattr(ridge_gui.QFileDialog, 'getOpenFileName', lambda *args: (str(next(picks)), ''))
    monkeypatch.setattr(ridge_gui.terrain, 'horizon', lambda *_: np.full(480, 155.))
    w.repair_button.click()
    assert w.ridge_dialog is None and photos[1].name in w.status.text()
    jobs = []
    def repair(stack, ref, output, *, points, progress, preview_sink, cancelled):
        jobs.append((stack, ref, output, points))
        for idx in (1, 2):
            preview_sink(idx, np.full((240, 480, 3), 90*idx, np.uint8))
        return dict(directory=str(tmp_path), reference=str(ref), used=60, total=60, fits=str(tmp_path/'restored.fits'))
    monkeypatch.setattr(ridge, 'repair', repair)
    w.repair_button.click()
    d = editor(w)
    assert d.stack == source and d.path == photos[1]
    click(d.view, 23, 120)
    click(d.view, 70, 122)
    points = d.view.points
    d.apply.click()
    wait(lambda: not w.busy)
    assert jobs == [(source, photos[1], tmp_path, points)]
    assert '복구 완료' in w.status.text() and w.result['fits'].endswith('restored.fits')
    assert w.maps_button.isVisible() and w.actual_button.isVisible()
    assert w.viewer.item.pixmap().toImage().pixelColor(0, 0).red() == 180
    w.view_buttons[1].click()
    assert w.viewer.item.pixmap().toImage().pixelColor(0, 0).red() == 90


def test_repair_opens_latest_fits_and_map_without_lights(window, photos, monkeypatch, tmp_path):
    from starweave import pipeline, products, stack_maps, __version__
    w = window
    w.bg_button.click()
    assert w.background_window.stack_path is None
    w.background_window.close()
    wait(lambda: w.background_window is None)
    ref, meta = pipeline._load(photos[0], None)
    h, width = ref.shape
    data = ref.copy()
    data[160:180] = 200
    counts = np.ones((h, width), dtype='i')
    counts[:180] = 3
    prior = tmp_path/'prior'
    prior.mkdir()
    info = dict(version=__version__, used=3, total=3, method='mean', landscape=True,
                reference=str(photos[0]), reference_meta=meta, bounds=[0, 0, width, h],
                frames=[dict(path=str(p)) for p in photos], total_exposure_s=None,
                calibration=dict(darks=[], flats=[], biases=[]))
    products.write_products(prior, data, ref, counts, np.zeros_like(counts), info, lambda: None)
    picks = iter((prior/'stack.fits', photos[0]))
    monkeypatch.setattr(ridge_gui.QFileDialog, 'getOpenFileName', lambda *args: (str(next(picks)), ''))
    w.repair_button.click()
    d = editor(w)
    d.view.set_points(((0, 160/239), (1, 160/239)))
    d.apply.click()
    wait(lambda: not w.busy)
    assert w.result is not None, w.status.text()
    source = Path(w.result['fits'])
    assert source.is_file() and source.parent != prior and not w.files['lights']
    seen = []
    monkeypatch.setattr(stack_maps, 'show_maps', lambda win, p: seen.append(Path(p)))
    w.maps_button.click()
    assert seen == [source]
    w.bg_button.click()
    bg = w.background_window
    wait(lambda: not bg.busy)
    assert bg.path == source and bg.from_stack.isVisible()
    np.testing.assert_allclose(bg.source.meta['stack_ridge'], 160.)
    w.open_background()
    assert w.background_window is bg
    bg.close()
    wait(lambda: w.background_window is None)


def test_close_during_reference_decode(window, photos, monkeypatch):
    busy = Event()
    def load(job):
        busy.set()
        until = time.monotonic()+5
        while not job.isInterruptionRequested() and time.monotonic() < until:
            time.sleep(.01)
    monkeypatch.setattr(ridge_gui.ReferenceJob, 'run', load)
    window.add_files(photos)
    window.ridge_button.click()
    wait(busy.is_set)
    window.close()
    wait(lambda: not window.isVisible())
    assert window.ridge_dialog is None
