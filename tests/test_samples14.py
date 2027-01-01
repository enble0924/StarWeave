"""Single dot edits should never clear a whole neighbourhood."""
from dataclasses import asdict, replace
import json
import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPointF, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from starweave import background as bg, bg_gui as gui


def frame():
    y, x = np.indices((160, 320), dtype='f')
    sky = 600 + .2*x + .5*y + 10*np.sin(x/21)
    return sky + np.random.default_rng(509).normal(0, 1.2, sky.shape).astype('f')


def dots(model):
    return set(map(tuple, model.samples))


def test_frozen_samples_keep_other_dots_and_model_stable():
    image, settings = frame(), bg.Settings(mode='sky')
    model = bg.fit(image, settings)
    grid = bg.freeze_samples(model, settings)
    frozen = replace(settings, auto_samples=grid)
    # Locking without edits must not switch fits or change the output.
    locked = bg.fit(image, frozen)
    np.testing.assert_array_equal(model.surface, locked.surface)
    np.testing.assert_array_equal(model.samples, locked.samples)
    assert model.anchor == locked.anchor
    target = grid[len(grid)//2]
    assert min(np.hypot(x-target[0], y-target[1]) for x, y in grid if (x,y) != target) < .045
    minus = replace(frozen, removed=(target,))
    edited = bg.fit(image, minus)
    assert dots(edited) == set(grid)-{target}
    assert model.info['candidates']-edited.info['candidates'] == 1
    assert bg.freeze_samples(edited, minus) == grid
    extra = (.426, .183)
    plus = replace(minus, include=(extra,))
    manual = bg.fit(image, plus)
    assert dots(manual) == (set(grid)-{target}) | {extra}
    assert manual.info['user_samples'] == 1
    reopened = bg.Settings(**json.loads(json.dumps(asdict(plus))))
    replay = bg.fit(image, reopened)
    np.testing.assert_array_equal(replay.samples, manual.samples)
    np.testing.assert_array_equal(replay.surface, manual.surface)
    region = bg.fit(image, replace(frozen, exclude=(target,)))
    assert len(region.samples) < len(edited.samples)
    with pytest.raises(ValueError):
        bg.fit(image, replace(frozen, removed=((np.nan, .2),)))
    with pytest.raises(ValueError):
        bg.fit(image, replace(frozen, removed=grid))


def wait(w):
    deadline = time.monotonic()+15
    while w.busy:
        assert time.monotonic() < deadline, 'Background worker did not settle'
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()
    assert w.valid, w.status.text()


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    w = gui.BackgroundWindow()
    w.resize(980,620)
    w.show()
    app.processEvents()
    src = tmp_path/'은하수.tif'
    tifffile.imwrite(src,frame())
    w.destination.setText(str(tmp_path))
    w.load_file(src)
    wait(w)
    w.set_view(3)
    yield w
    w.close()
    while w.job is not None:
        app.processEvents()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def click(w, point, button=Qt.MouseButton.LeftButton):
    rect = w.canvas.item.boundingRect()
    p = w.canvas.mapFromScene(QPointF(point[0]*rect.width(),point[1]*rect.height()))
    assert w.canvas.viewport().rect().contains(p)
    QTest.mouseClick(w.canvas.viewport(),button,pos=p)


def test_direct_click_zoom_queued_edits_and_export(editor):
    w = editor
    original = dots(w.preview.model)
    here, next_to = sorted(original,key=lambda p:np.hypot(p[0]-.5,p[1]-.5))[:2]
    click(w, here, Qt.MouseButton.RightButton)
    assert set(map(tuple,w.canvas.automatic)) == original-{here}
    assert not w.save_button.isEnabled()
    w.tools[gui.TOOLS.index('remove')].click()
    click(w,next_to)
    assert set(map(tuple,w.canvas.automatic)) == original-{here,next_to}
    wait(w)
    assert dots(w.preview.model) == original-{here,next_to}
    w.undo_button.click()
    wait(w)
    assert dots(w.preview.model) == original-{here}
    w.canvas.zoom(3.)
    w.canvas.centerOn(w.canvas.item.boundingRect().center())
    # Empty sky near the deleted point must not delete a neighbour.
    click(w,here)
    assert not w.busy
    w.tools[gui.TOOLS.index('include')].click()
    click(w,here)
    wait(w)
    manual, = w.preview.settings.include
    assert dots(w.preview.model) == original-{here} | {manual}
    click(w,manual, Qt.MouseButton.RightButton)
    wait(w)
    assert dots(w.preview.model) == original-{here}
    w.undo_button.click()
    wait(w)
    assert w.preview.settings.include == (manual,)
    w.save_button.click()
    wait(w)
    result = json.loads((w.saved/'report.json').read_text('utf8'))
    assert result['settings']['removed'] == [list(here)]
    assert result['settings']['include'] == [list(manual)]
    assert set(map(tuple,result['samples'])) == dots(w.preview.model)
    w.clear_button.click()
    wait(w)
    assert dots(w.preview.model) == original
    w.undo_button.click()
    wait(w)
    assert w.preview.settings.include == (manual,)
    assert w.preview.settings.removed == (here,)


def test_protected_foreground_rejects_manual_add(editor):
    w = editor
    w.tools[gui.TOOLS.index('include')].click()
    w.preview.model.foreground = np.ones(frame().shape,bool)
    w.mark(.501,.501)
    assert not w._points('include')
    assert not w.busy
