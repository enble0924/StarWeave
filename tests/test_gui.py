"""Interaction tests for the desktop workspace and the worker boundary."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from pathlib import Path
from threading import Event
import json
import time

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from starweave import gui


def until(predicate, timeout=8):
    deadline = time.monotonic()+timeout
    while not predicate():
        assert time.monotonic() < deadline, 'Qt worker did not settle'
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()


@pytest.fixture
def window(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = gui.Window()
    win.destination.setText(str(tmp_path))
    win.resize(1100, 690)
    win.show()
    app.processEvents()
    yield win
    win.close()
    until(lambda: win.job is None)
    app.processEvents()


@pytest.fixture
def images(tmp_path):
    files = []
    for i in range(4):
        path = tmp_path/f'하늘 {i:02}.TIF'
        data = np.arange(120*160, dtype=np.uint16).reshape(120, 160)
        tifffile.imwrite(path, data+i)
        files.append(path)
    return files


def test_roles_duplicates_and_explicit_reference(window, images):
    w = window
    w.add_files([images[0], images[0], 'unrelated.txt'])
    assert not w.start_button.isEnabled()
    w.add_files(images[1:3])
    assert len(w.files['lights']) == 3 and w.start_button.isEnabled()
    until(lambda: w.source_path == images[1])
    assert not w.viewer.item.pixmap().isNull()
    w.set_ref.click()
    assert Path(w.reference.currentData()) == images[1]
    w.add_files([images[0], images[3]], 1)
    assert w.files['darks'] == [images[3]]
    w.tabs.setCurrentIndex(0)
    w.table.selectRow(1)
    w.remove.click()
    assert w.reference.currentData() is None
    assert w.files['lights'] == [images[0], images[2]]
    assert all(p.is_file() for p in images)
    w.table.selectAll()
    w.remove.click()
    assert w.view_stack.currentIndex() == 0
    assert not w.start_button.isEnabled()


def test_fixed_objects_default_choice_and_sky_only(window, images, monkeypatch):
    seen = []

    def combine(options, progress, cancelled):
        seen.append((options.mode, options.protect_objects))
        for idx in (1, 2):
            options.preview_sink(idx, np.zeros((120, 160, 3), np.uint8))
        report = options.output / 'report.json'
        report.write_text(json.dumps(dict(landscape=options.mode != 'sky',
                                          foreground_pixels=1300 if options.mode == 'auto' else 0)), encoding='utf-8')
        return dict(directory=str(options.output), total=2, used=2, reference=str(images[0]), report=str(report))

    monkeypatch.setattr(gui, 'stack', combine)
    window.add_files(images[:2])
    check = window.objects_check
    assert check.isVisible() and check.isChecked() and check.isEnabled()
    assert '합산 지도' in check.toolTip()
    for mode in [0, 1, 2, 2]:
        window.mode.setCurrentIndex(mode)
        assert check.isEnabled() == check.isChecked() == (mode != 1)
        if len(seen) == 3:
            check.click()
            window.mode.setCurrentIndex(1)
            window.mode.setCurrentIndex(2)
            assert not check.isChecked()
        window.start_button.click()
        assert not check.isEnabled()
        until(lambda: not window.busy)
        assert ('나무·건물 고정 → 합산 지도' in window.status.text()) == (mode == 0)
        assert ('능선 위 고정 대상 없음' in window.status.text()) == (mode == 2 and check.isChecked())
    assert seen == [('auto', True), ('sky', False), ('landscape', True), ('landscape', False)]


def test_worker_serialization_metrics_and_before_after_zoom(window, images, tmp_path, monkeypatch):
    started, release = Event(), Event()
    received = []
    def preview(path):
        started.set()
        assert release.wait(4)
        image = QImage(180, 120, QImage.Format.Format_RGB888)
        image.fill(0)
        return image
    def combine(options, progress, cancelled):
        assert release.is_set() and not cancelled()
        received.append(options)
        progress(20, '별 검출', dict(path=str(images[0]), stars=124, fwhm=2.6, status='분석'))
        progress(55, '정렬', dict(path=str(images[0]), matches=97, rms=.34, weight=.92, status='사용'))
        for name, color in [('before',0x112233), ('preview',0x445566)]:
            pix = QImage(460, 300, QImage.Format.Format_RGB888)
            pix.fill(color)
            assert pix.save(str(tmp_path/(name+'.png')))
        return dict(directory=str(tmp_path), before=str(tmp_path/'before.png'), preview=str(tmp_path/'preview.png'),
                    total=3, used=2, reference=str(images[0]))
    monkeypatch.setattr(gui, '_read_preview', preview)
    monkeypatch.setattr(gui, 'stack', combine)
    w = window
    w.add_files(images[:3])
    until(started.is_set)
    w.mark_reference()
    w.mode.setCurrentIndex(2)
    w.method.setCurrentIndex(1)
    w.crop.setChecked(True)
    w.start()
    w.start()
    assert w.busy and w.pending is not None and not received
    w.add_files(images[3:])
    assert len(w.files['lights']) == 3
    release.set()
    until(lambda: not w.busy)
    assert len(received) == 1
    options = received[0]
    assert options.mode == 'landscape' and options.method == 'mean' and options.crop
    assert options.reference == images[0] and options.output == tmp_path
    assert w.result['used'] == 2 and w.open_output.isVisible()
    assert [w.table.item(0,i).text() for i in (1,3,4,6)] == ['124','97','0.34','사용']
    assert w.view_buttons[2].isChecked()
    w.viewer.zoom(2)
    scale = w.viewer.transform().m11()
    w.view_buttons[1].click()
    assert w.viewer.transform().m11() == scale
    assert w.view_buttons[1].isChecked()
    assert images[0].name in w.caption.text() and w.table.item(0,0).text().startswith('★')


def test_close_waits_for_cancelled_job_and_can_retry(window, images, monkeypatch):
    started = Event()
    def slow_stack(options, progress, cancelled):
        started.set()
        deadline = time.monotonic()+4
        while not cancelled() and time.monotonic()<deadline:
            time.sleep(.01)
        raise gui.Cancelled()
    monkeypatch.setattr(gui, 'stack', slow_stack)
    w = window
    w.add_files(images[:2])
    w.start()
    until(started.is_set)
    w.cancel_button.click()
    until(lambda: not w.busy)
    assert w.start_button.isEnabled() and '취소' in w.status.text()
    started.clear()
    w.start()
    until(started.is_set)
    w.close()
    until(lambda: w.job is None and not w.isVisible())


def test_unreadable_preview_and_stack_error_are_visible(window, images, monkeypatch):
    def failing(options, progress, cancelled):
        raise ValueError('정렬할 별 부족')
    monkeypatch.setattr(gui, 'stack', failing)
    images[0].write_bytes(b'not a tiff')
    w = window
    w.add_files(images[:2])
    until(lambda: '읽기 오류' in w.table.item(0,6).text())
    assert images[0].name in w.status.text()
    w.start()
    until(lambda: not w.busy)
    assert '정렬할 별 부족' in w.status.text()
    assert w.start_button.isEnabled() and not w.open_output.isVisible()


def test_drag_drop_role_depends_on_target_and_clipping_needs_three(window, images):
    from PySide6.QtCore import QMimeData, QUrl, Qt
    from PySide6.QtGui import QDropEvent
    w = window
    def drop_at(widget, files):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(p)) for p in files])
        point = widget.mapTo(w, widget.rect().center())
        event = QDropEvent(point, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier)
        w.dropEvent(event)
        assert event.isAccepted()
    w.tabs.setCurrentIndex(2)
    drop_at(w.table, images[2:])
    assert w.files['flats'] == images[2:]
    drop_at(w.view_stack, images[:2])
    assert w.tabs.currentIndex() == 0 and w.files['lights'] == images[:2]
    w.method.setCurrentIndex(3)
    w.start_button.click()
    assert not w.busy and '3장' in w.status.text()


def test_large_list_progress_tracks_rows_until_manual_scroll(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QAbstractSlider
    files = [tmp_path/f'관측_{i:04}.fits' for i in range(256)]
    for path in files:
        path.touch()
    review = Event()

    def run_batch(options, progress, cancelled):
        assert options.lights == files and options.reference == files[-1]
        for i, path in enumerate(files):
            progress(i // 4, path.name, dict(path=str(path), weight=1/255,
                                              stars=1950, status='분석 완료'))
        while not review.wait(.01):
            if cancelled():
                raise gui.Cancelled()
        progress(65, '제외', dict(path=str(files[-2]), status='제외', reason='별 부족'))
        progress(66, '다음 사진', dict(path=str(files[-1]), status='분석 중'))
        while not cancelled():
            time.sleep(.01)
        raise gui.Cancelled()

    monkeypatch.setattr(gui, 'stack', run_batch)
    w = window
    w.add_files(files+files[:2])
    assert w.table.rowCount() == 256 and w.reference.count() == 257
    w.table.selectRow(255)
    w.mark_reference()
    w.start()
    until(lambda: w.table.item(255,5).text() == '0.39%')
    bar = w.table.verticalScrollBar()
    assert bar.value() == bar.maximum() > 0
    bar.triggerAction(QAbstractSlider.SliderAction.SliderToMinimum)
    review.set()
    until(lambda: w.progress.value() == 66)
    assert bar.value() == 0
    assert '별 부족' in w.table.item(254,6).toolTip()
    w.cancel()
    until(lambda: not w.busy)
    assert w.table.item(255,6).text() == '취소됨'
    assert w.start_button.isEnabled()


def test_cancel_during_preview_discards_queued_work(window, images, monkeypatch):
    started, release = Event(), Event()
    calls = []

    def preview(path):
        started.set()
        assert release.wait(4)
        return QImage(120, 80, QImage.Format.Format_RGB888)

    monkeypatch.setattr(gui, '_read_preview', preview)
    monkeypatch.setattr(gui, 'stack', lambda *a, **kw: calls.append(a))
    w = window
    w.add_files(images)
    until(started.is_set)
    w.start()
    assert w.pending is not None
    w.cancel_button.click()
    release.set()
    until(lambda: w.job is None)
    assert not w.busy and not calls
    assert w.source_path == images[0] and w.start_button.isEnabled()


def test_one_to_one_comparison_has_real_pixels_and_shared_position(window, images, monkeypatch):
    def compare(options, progress, cancelled):
        for idx in (1, 2):
            buffer = np.full((900, 2100, 3), idx*50, np.uint8)
            options.preview_sink(idx, buffer)
            buffer.fill(0)
        overlay = np.zeros((900,2100), np.uint8)
        overlay[90:100,100:300] = 1
        options.preview_sink(3, overlay)
        return dict(directory=str(options.output), total=2, used=2, reference=str(images[0]))

    monkeypatch.setattr(gui, 'stack', compare)
    w = window
    w.add_files(images[:2])
    w.start_button.click()
    until(lambda: not w.busy)
    assert w.actual_button.isVisible()
    assert w.show_tracks.isVisible() and not w.track_overlay.isVisible()
    w.show_tracks.click()
    assert w.track_overlay.isVisible()
    overlay = w.track_overlay.pixmap().toImage()
    assert overlay.pixelColor(101,92).alpha() == 255
    assert overlay.pixelColor(102,16).alpha() == 0
    assert '3장 미만' in w.status.text()
    w.actual_button.click()
    w.viewer.centerOn(1350,480)
    center = w.viewer.mapToScene(w.viewer.viewport().rect().center())
    for idx in (1,2):
        w.view_buttons[idx].click()
        assert w.track_overlay.isVisible() == (idx == 2)
        pix = w.viewer.item.pixmap()
        assert pix.width() == 2100 and pix.toImage().pixelColor(10,10).red() == 50*idx
        assert w.viewer.transform().m11() == 1
        moved = w.viewer.mapToScene(w.viewer.viewport().rect().center())
        assert (center-moved).manhattanLength() <= 4


def test_quality_flags_report_review_and_retry(window, images, tmp_path, monkeypatch):
    options_seen = []

    def combine(options, progress, cancelled):
        options_seen.append((options.screen, options.trails))
        frames = [
            dict(path=str(path), quality=91, status='합산', elongation=None, trail_pixels=0)
            for path in images
        ]
        frames[0].update(status='기준', quality=100)
        if options.screen:
            frames[1].update(status='제외', screened_out=True, reason='별 늘어짐', quality=0,
                             warning='별 늘어짐', elongation=2.2)
            frames[3]['warning'] = '검출된 별 감소'
        # Simulate a worker whose final trail mask only reaches the report.
        for i, frame in enumerate(frames):
            progress(40+i, '품질 확인', frame)
        if options.trails:
            frames[2]['trail_pixels'] = 1302
        for idx in (1, 2):
            options.preview_sink(idx, np.zeros((120, 160, 3), np.uint8))
        report = tmp_path/'report.json'
        info = dict(frames=frames, trail_frames=int(options.trails), trail_samples=frames[2]['trail_pixels'],
                    landscape=True, bounds=[0, 0, 160, 120])
        report.write_text(json.dumps(info), encoding='utf-8')
        return dict(directory=str(tmp_path), total=4, used=4-int(options.screen), report=str(report),
                    reference=str(images[0]))
    monkeypatch.setattr(gui, 'stack', combine)
    w = window
    assert w.screen_check.isChecked() and w.trails_check.isChecked()
    assert '유성' in w.trails_check.toolTip() and '평균' in w.trails_check.toolTip()
    w.add_files(images)
    w.start_button.click()
    until(lambda: not w.busy)
    assert options_seen == [(True, True)]
    assert '1장 제외' in w.status.text() and '궤적 제거 1장' in w.status.text()
    assert '1,302' in w.events.toPlainText()
    assert w.table.item(1,7).text() == '0' and w.table.item(0,7).text() == '100'
    assert '2.20' in w.table.item(1,7).toolTip()
    assert '별 늘어짐' in w.table.item(1,6).text()
    assert '궤적 제거' in w.table.item(2,6).text()
    assert w.review.isVisible() and w.review_rows == [1,3,2]
    w.tabs.setCurrentIndex(1)
    assert w.table.isColumnHidden(7)
    w.review.click()
    until(lambda: w.source_path == images[1])
    assert not w.table.isColumnHidden(7) and '품질 자동 선별' in w.guide.text()
    w.review.click()
    assert '검출된 별 감소' in w.guide.text()
    w.review.click()
    assert '유성' in w.guide.text()
    w.screen_check.click()
    w.trails_check.click()
    w.start_button.click()
    until(lambda: not w.busy)
    assert options_seen == [(True, True), (False, False)]
    assert not w.review.isVisible() and '궤적 제거 꺼짐' in w.status.text()
    assert '4장 사용' in w.status.text() and '0장 제외' in w.status.text()
