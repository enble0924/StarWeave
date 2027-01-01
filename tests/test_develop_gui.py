"""Exercise real color / tone processing through the offscreen editor."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')

from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import time

import numpy as np
from PIL import Image
import pytest
import tifffile
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPoint, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from starweave import develop_gui as gui, background, background_io


def until(predicate, timeout=12):
    deadline = time.monotonic()+timeout
    while not predicate():
        assert time.monotonic() < deadline, 'Editor worker timed out'
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()


def settle(w):
    until(lambda:not w.busy)
    assert w.valid,w.status.text()


@pytest.fixture
def ui(tmp_path):
    app = QApplication.instance() or QApplication([])
    w = gui.DevelopWindow()
    w.resize(980,650)
    w.destination.setText(str(tmp_path))
    w.show()
    app.processEvents()
    yield w
    w.close()
    until(lambda:not w.busy and not w.isVisible())
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def path(tmp_path):
    rng = np.random.default_rng(40)
    data = rng.normal(3900,55,(176,272,3))
    data *= [.91,1.,1.06]
    yy,xx = np.mgrid[:176,:272]
    for i in range(40):
        x,y = rng.uniform([9,9],[262,166])
        signal = rng.uniform(1300,4200)*np.exp(-((xx-x)**2+(yy-y)**2)/3.)
        data += signal[...,None]*[1.14,.97,.92]
    filename = tmp_path/'색상 테스트.tif'
    tifffile.imwrite(filename,data.astype(np.uint16),photometric='rgb')
    return filename


def test_round_stars_only_compare_history_and_reload(ui,path,monkeypatch):
    w=ui
    w.tabs.setCurrentIndex(3)
    w.load_file(path)
    settle(w)
    panel=w.restore
    assert panel.round_only.isEnabled() and not panel.example.isEnabled()
    assert panel.roundness.spin.value()==0
    rst=gui.dev.rst
    def measured(a,s,**kw):
        # A stable coordinate lets this test cover view switching even if
        # detection thresholds later change for small, nearly round fields.
        shape=dict(count=8, before=2.31, after=1.12, example=[123,76])
        return rst.Result(a.copy(),dict(rounding=shape if s.roundness else None,deconvolved=False))
    monkeypatch.setattr(rst,'apply',measured)
    panel.round_only.click()
    settle(w)
    assert w.settings.restoration==rst.Settings(luma=0.,chroma=0.,strength=0.,roundness=1.)
    assert panel.example.isEnabled() and panel.round_report.isVisible()
    assert '2.31 → 1.12' in panel.round_report.text()
    assert '원형 복원' in panel.metrics.text() and '노이즈' not in panel.metrics.text()
    assert not panel.dirty and not panel.iterations.isEnabled()
    panel.compare.click()
    assert w.view==0
    panel.example.click()
    settle(w)
    assert w.view==1 and w.detail_center==(123.5/272,76.5/176)
    assert w.canvas.example==pytest.approx((123.5,76.5))
    assert w.canvas.transform().m11()==1.
    panel.compare.click()
    assert w.view==0 and w.detail_pair is not None and w.canvas.example is not None
    panel.native.click()
    assert w.detail_pair is None and w.canvas.example is None
    panel.roundness.spin.setValue(60)
    assert not w.busy and panel.dirty and panel.apply.isEnabled()
    panel.apply.click()
    settle(w)
    assert w.settings.restoration.roundness==.60 and not panel.dirty
    panel.roundness.spin.setValue(0)
    assert not panel.apply.isEnabled() and panel.revert.isEnabled()
    panel.revert.click()
    assert panel.roundness.spin.value()==60
    w.save()
    settle(w)
    recipe=w.saved/'settings.json'
    assert gui.io.read_settings(recipe).restoration.roundness==.60
    w.undo_button.click()
    settle(w)
    assert panel.roundness.spin.value()==100
    panel.recommended.click()
    settle(w)
    assert w.settings.restoration==rst.Settings()
    assert not panel.round_report.isVisible() and not panel.example.isEnabled()
    w.load_settings(recipe)
    settle(w)
    assert panel.roundness.spin.value()==60 and panel.example.isEnabled()
    w.load_file(path)
    settle(w)
    assert not panel.example.isEnabled() and not panel.round_report.isVisible()
    assert panel.roundness.spin.value()==0


def test_round_stars_no_detections_and_nonlinear_history(ui,tmp_path):
    from astropy.io import fits
    w=ui
    w.tabs.setCurrentIndex(3)
    image=np.random.default_rng(150).normal(.2,.0005,(168,312)).astype('f')
    path=tmp_path/'flat.fits'
    fits.writeto(path,image)
    w.load_file(path)
    settle(w)
    panel=w.restore
    assert panel.round_only.isEnabled() and not panel.chroma.isEnabled()
    panel.round_only.click()
    settle(w)
    assert panel.active.roundness==1.
    assert not panel.example.isEnabled()
    assert '찾지 못했습니다' in panel.round_report.text()
    assert '원형 복원 보류' in panel.metrics.text()
    header=fits.Header()
    header.add_history('Histogram Transformation')
    path=tmp_path/'stretched.fits'
    fits.writeto(path,image,header)
    w.load_file(path)
    settle(w)
    assert not panel.round_only.isEnabled() and not panel.roundness.isEnabled()
    assert not panel.example.isEnabled() and not panel.round_report.isVisible()


def test_finish_inspect_and_strength_controls(ui,path):
    w=ui
    w.tabs.setCurrentIndex(4)
    w.load_file(path)
    settle(w)
    w.polish.auto.click()
    settle(w)
    panel=w.polish
    assert panel.values['halo'].spin.value()==100
    assert panel.values['elongation'].spin.value()==100
    # The fixture is a small field. Provide fixed example coordinates to
    # check navigation independently of the detection thresholds.
    panel.present(w.settings.polish,dict(separation=dict(stars=5,cores=dict(count=1,example=[30,25]))))
    assert panel.jumps[0].isEnabled() and not panel.jumps[1].isEnabled()
    panel.jumps[0].click()
    settle(w)
    assert panel.layer==1 and len(w.detail_pair)==4
    assert panel.jumps[2].isEnabled()
    panel.jumps[2].click()
    settle(w)
    assert w.detail_pair is None
    panel.values['halo'].spin.setValue(45)
    panel.values['elongation'].spin.setValue(0)
    panel.apply.click()
    settle(w)
    assert panel.layer==1
    assert w.settings.polish.halo==.45 and w.settings.polish.elongation==0


def test_finish_navigation_apply_zoom_history_save(ui,path):
    w=ui
    w.tabs.setCurrentIndex(4)
    w.load_file(path)
    settle(w)
    assert w.tabs.currentIndex()==4
    assert not w.polish.values['camera'].isEnabled()
    first=w.settings
    w.polish.auto.click()
    settle(w)
    assert w.settings.polish.separate
    assert not w.polish.dirty
    w.polish.switches[1].click()
    curve=w.polish.curve
    QTest.mouseClick(curve,Qt.MouseButton.LeftButton,pos=curve.loc(.35,.45).toPoint())
    assert w.polish.dirty and len(w.polish.options().sat_curve)==3
    w.polish.switches[0].click()
    assert len(w.polish.options().curve)==5
    w.polish.undo.click()
    assert not w.polish.dirty
    w.polish.buttons[1].click()
    assert w.polish.layer==1
    w._native((.5,.5))
    settle(w)
    assert len(w.detail_pair)==4
    w.polish.buttons[2].click()
    w.views[0].click()
    w.views[1].click()
    w._native()
    assert w.detail_pair is None
    w.polish.values['stars'].spin.setValue(42)
    assert w.polish.dirty
    w.save()
    assert not w.busy and w.saved is None
    w.polish.apply.click()
    settle(w)
    assert w.settings.polish.stars==.42
    w.undo()
    settle(w)
    w.undo()
    settle(w)
    assert w.settings==first
    w.redo()
    settle(w)
    w.save()
    settle(w)
    assert (w.saved/'starless.fits').exists()
    w.load_file(w.saved/'calibrated.fits')
    settle(w)
    assert w.settings.curves==first.curves and not w.settings.auto_color
    assert w.settings.polish is None
    w.load_settings(w.path.parent/'settings.json')
    settle(w)
    assert w.settings.polish.separate and w.settings.restoration is None
    assert not w.settings.auto_color and not w.settings.neutral
    assert w.settings.gains==(1.,1.,1.)


def test_finish_live_drag_then_apply_revert_native_and_export(ui,path):
    w=ui
    w.tabs.setCurrentIndex(4)
    w.load_file(path)
    settle(w)
    panel=w.polish
    panel.auto.click()
    settle(w)
    before=w.preview.after.copy()
    history=len(w.history)
    slider=panel.values['stars'].slider
    w.views[0].click()
    slider.setSliderDown(True)
    slider.setValue(51)
    until(lambda:w.live_frame is not None)
    assert w.view==1 and slider.isSliderDown() and slider.isEnabled()
    assert np.any(w.live_frame[0]!=before)
    for i in range(52,77):
        slider.setValue(i)
    slider.setSliderDown(False)
    until(lambda:not w.busy and w.live_key and w.live_key.polish.stars==.76)
    assert len(w.history)==history and w.settings.polish.stars==.84
    np.testing.assert_array_equal(w.preview.after,before)
    after=w.live_frame[0].copy()
    assert np.any(after!=before)
    w.save()
    assert w.saved is None
    panel.apply.click()
    settle(w)
    np.testing.assert_array_equal(w.preview.after,after)
    assert len(w.history)==history+1 and not panel.dirty and w.live_frame is None
    w._native((.5,.5))
    settle(w)
    panel.buttons[1].click()
    curve=panel.curve
    QTest.mouseClick(curve,Qt.MouseButton.LeftButton,pos=curve.loc(.45,.49).toPoint())
    until(lambda:w.live_key is not None and not w.busy)
    assert w.live_frame[1].shape==w.detail_pair[2].shape
    assert np.any(w.live_frame[1]!=w.detail_pair[2]) and panel.layer==1
    assert w.preview.after is not w.live_frame[0]
    panel.undo.click()
    assert not panel.dirty and w.live_frame is None
    w.save()
    settle(w)
    np.testing.assert_array_equal(np.asarray(Image.open(w.saved/'final.png')),after)
    w.undo()
    settle(w)
    np.testing.assert_array_equal(w.preview.after,before)


def test_finish_live_coalescing_interruption_and_tab_change(ui,path,monkeypatch):
    w=ui
    w.tabs.setCurrentIndex(4)
    w.load_file(path)
    settle(w)
    panel=w.polish
    initial=w.settings
    orig=gui.dev.fin.draft
    started=Event()
    release=Event()
    calls=[]
    def slow(*args,**kwargs):
        calls.append(args[2].polish.green)
        started.set()
        if not release.wait(8):
            raise AssertionError('GUI stalled during live changes')
        return orig(*args,**kwargs)
    monkeypatch.setattr(gui.dev.fin,'draft',slow)
    slider=panel.values['green'].slider
    slider.setValue(39)
    until(started.is_set)
    for i in range(40,60):
        slider.setValue(i)
    assert slider.isEnabled() and panel.undo.isEnabled()
    w.tabs.setCurrentIndex(0)
    release.set()
    settle(w)
    assert w.live_frame is None and w.settings==initial and calls==[.39]
    w.tabs.setCurrentIndex(4)
    until(lambda:w.live_key is not None and not w.busy)
    assert w.live_key.polish.green==.59 and not w.history
    slider.setValue(63)
    until(lambda:w.job is not None)
    w.cancel()
    settle(w)
    assert w.settings==initial and not panel.dirty and w.live_frame is None
    slider.setValue(66)
    until(lambda:w.job is not None)
    panel.apply.click()
    settle(w)
    assert w.settings.polish.green==.66 and len(w.history)==1
    assert not panel.dirty and w.live_frame is None


def test_finish_live_separation_cache_reuse_and_native_exit(ui,path,monkeypatch):
    from starweave import separation
    w=ui
    w.tabs.setCurrentIndex(4)
    w.load_file(path)
    settle(w)
    panel=w.polish
    panel.separate.click()
    until(lambda:w.live_key is not None and not w.busy)
    assert 'compact' not in w.plan.polish
    assert w.live_key.polish.separate
    with monkeypatch.context() as m:
        m.setattr(separation,'split',lambda *a,**kw:pytest.fail('native separation lost during edit'))
        panel.values['stars'].slider.setValue(60)
        until(lambda:not w.busy and w.live_key.polish.stars==.60)
        panel.apply.click()
        settle(w)
    assert w.settings.polish.stars==.6
    w._native((.5,.5))
    settle(w)
    panel.values['halo'].slider.setValue(9)
    until(lambda:not w.busy and w.live_key is not None)
    assert w.live_key.polish.halo==.09
    assert w.plan.polish['separation_key']==(1.,1.)
    w._native()
    assert w.detail_pair is None and w.live_frame is None
    until(lambda:not w.busy and w.live_key is not None)
    assert w.live_frame[0].shape==w.preview.after.shape
    w.undo()
    assert w.live_frame is None and not panel.dirty and w.settings.polish.stars==.6


def test_non_destructive_gain_history_and_planning(ui,path,monkeypatch):
    calls = []
    prepare = gui.dev.prepare
    def traced(doc,roi,check,previous=None):
        calls.append(roi)
        return prepare(doc,roi,check,previous=previous)
    monkeypatch.setattr(gui.dev,'prepare',traced)
    w = ui
    w.load_file(path)
    settle(w)
    initial, image = w.settings,w.doc.image.copy()
    assert initial == gui.dev.automatic(w.plan,gui.dev.Settings())
    assert w.gains[0].spin.lineEdit().width()>40
    w.gains[0].spin.setValue(1.22)
    w.gains[0].spin.setValue(1.34)
    settle(w)
    assert w.settings.gains[0]==1.34 and w.settings.curves==initial.curves
    w.undo_button.click()
    settle(w)
    assert w.settings==initial
    w.redo_button.click()
    settle(w)
    assert w.settings.gains[0]==1.34
    assert calls==[None]
    w.canvas.zoom(2)
    zoom=w.canvas.transform().m11()
    w.views[0].click()
    assert w.canvas.transform().m11()==zoom
    w.views[1].click()
    w.region.click()
    center=w.canvas.viewport().rect().center()
    QTest.mousePress(w.canvas.viewport(),Qt.MouseButton.LeftButton,pos=center-QPoint(40,40))
    QTest.mouseRelease(w.canvas.viewport(),Qt.MouseButton.LeftButton,pos=center+QPoint(45,45))
    settle(w)
    assert w.settings.roi is not None and calls[-1]==w.settings.roi and len(calls)==2
    w.reset_button.click()
    settle(w)
    assert w.settings==initial and len(calls)==3
    np.testing.assert_array_equal(w.doc.image,image)


def test_histogram_drag_channels_precision_and_stf(ui,path):
    w=ui
    w.load_file(path)
    settle(w)
    w.tabs.setCurrentIndex(1)
    QApplication.processEvents()
    w.linear.click()
    settle(w)
    assert w.settings.curves==gui.dev.identity_curves()
    assert w.plot.histograms[0].shape==(4,65536)
    assert '화면 기준' in w.clipping.toolTip()
    assert w.tones[1].spin.lineEdit().width()>60
    w.channels[1].click()
    w.tones[0].spin.setValue(.00001)
    settle(w)
    assert w.settings.curves[1][0]==.00001
    x=round(w.plot._positions()[1])
    y=w.plot.height()-9
    QTest.mousePress(w.plot,Qt.MouseButton.LeftButton,pos=QPoint(x,y))
    QTest.mouseRelease(w.plot,Qt.MouseButton.LeftButton,pos=QPoint(x-34,y))
    settle(w)
    assert .3<w.settings.curves[1][1]<.5
    assert w.settings.curves[0]==(0.,.5,1.)
    w.plot.zoom(2)
    assert w.plot.span==.5
    w.plot.focus_input()
    assert 0 < w.plot.span < .5
    w.plot.zoom(4096)
    assert w.plot.span == 1/2048
    w.plot.zoom(.01)
    assert w.plot.span == 1. and w.plot.left == 0.
    w.preserve.click()
    settle(w)
    before=w.settings
    w.stf.click()
    settle(w)
    assert before==w.settings and '화면 자동 밝기 제외' in w.save_button.text()
    screen=w.preview.after.copy()
    w.save_button.click()
    settle(w)
    expected=gui.dev.preview(w.doc,w.plan,before,screen=False)
    np.testing.assert_array_equal(np.asarray(Image.open(w.saved/'final.png')),expected.after)
    w.auto_tone.click()
    settle(w)
    assert w.settings==gui.dev.automatic(w.plan,before) and w.save_button.isEnabled()
    np.testing.assert_array_equal(w.preview.after,screen)
    w.undo()
    settle(w)
    assert w.settings==before


def test_export_recipe_matches_and_reloads(ui,path):
    w=ui
    w.load_file(path)
    settle(w)
    w.gains[2].spin.setValue(.89)
    w.neutral.click()
    settle(w)
    expected=w.settings
    w.save_button.click()
    settle(w)
    assert w.saved,w.status.text()
    folder=w.saved
    assert tifffile.imread(folder/'final_16bit.tif').dtype==np.uint16
    assert (folder/'calibrated.fits').is_file()
    np.testing.assert_array_equal(np.asarray(Image.open(folder/'final.png')),w.preview.after)
    for name in ('settings.json','report.json'):
        w.reset()
        settle(w)
        w.load_settings(folder/name)
        settle(w)
        assert w.settings==expected
    w.load_file(folder/'calibrated.fits')
    settle(w)
    assert w.doc.provenance['stage']=='calibrated'
    assert not w.settings.auto_color and not w.settings.neutral
    np.testing.assert_array_equal(gui.dev.calibrate(w.doc.image,w.plan,w.settings),w.doc.image)


def test_background_handoff_shares_boundary_not_source(ui,path):
    image,meta=background_io.load_image(path)
    settings=background.Settings(mode='landscape',ridge=((.1,.75),(.9,.78)))
    model=background.fit(image,settings)
    ui.load_background(image,meta,model,settings)
    settle(ui)
    assert ui.protect.isEnabled() and ui.settings.protect
    np.testing.assert_array_equal(ui.doc.ridge,model.ridge)
    assert not np.shares_memory(ui.doc.image,image)
    ui.protect.click()
    settle(ui)
    assert not ui.settings.protect and '전체' in ui.ground.text()


def test_mono_and_missing_ridge_warning(ui,path,tmp_path,monkeypatch):
    mono=tmp_path/'mono.tif'
    tifffile.imwrite(mono,tifffile.imread(path)[...,0])
    original=gui.io.load_file
    def load(filename,check):
        doc=original(filename,check=check)
        doc.provenance['ridge_warning']='능선 확인 필요'
        return doc
    monkeypatch.setattr(gui.io,'load_file',load)
    ui.load_file(mono)
    settle(ui)
    assert not ui.gains[0].isEnabled() and ui.tabs.currentIndex()==1
    assert not ui.channels[1].isEnabled()
    assert '능선 확인' in ui.ground.text()
    assert not ui.protect.isEnabled()


def test_cancel_load_and_close(ui,path,monkeypatch):
    entered=Event()
    def slow(filename,check):
        entered.set()
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            check()
            time.sleep(.01)
        raise AssertionError('Expected an interrupt')
    monkeypatch.setattr(gui.io,'load_file',slow)
    ui.load_file(path)
    until(entered.is_set)
    ui.cancel_button.click()
    until(lambda:not ui.busy)
    assert '취소' in ui.status.text() and ui.open_button.isEnabled()
    entered.clear()
    ui.load_file(path)
    until(entered.is_set)
    ui.close()
    until(lambda:not ui.busy and not ui.isVisible())


@pytest.fixture
def fake_photometry(monkeypatch):
    """No network even when testing explicit permissions or invalid hints."""
    from starweave import photometry
    calls=[]
    def run(doc,plan,*,calibrate,profile,white,check,progress,**options):
        calls.append(dict(calibrate=calibrate,profile=profile,white=white,**options))
        check()
        progress('대조 중')
        stars=np.array([[8.,11.],[85.,17.]])
        solution=SimpleNamespace(wcs=None,stars=stars,info=dict(
            ra=180.,dec=-2.3,fov=11.2,matches=74,rms_px=.37,method='fixture'))
        info=dict(plan.info)
        measure=None
        if calibrate:
            gains=(1.3,1.,.88) if profile==calls[0]['profile'] else (.87,1.,.77)
            measure=SimpleNamespace(gains=gains,stars=stars[:1],info=dict(
                matches=27,profile=profile,white=white,method='fixture',scatter=.02))
            info.update(spcc_profile=profile,spcc_white=white)
        return replace(plan,info=info,solution=solution,spcc=measure,cache={})
    monkeypatch.setattr(photometry,'run',run)
    return calls


def test_only_explicit_photometry_with_per_file_consent(ui,path,fake_photometry,tmp_path):
    w=ui
    w.tabs.setCurrentIndex(2)
    w.load_file(path)
    settle(w)
    p=w.photo
    assert p.details.isVisible() and not p.online.isChecked() and not fake_photometry
    p.ra.setText('180')
    p.solve.click()
    assert not w.busy and not fake_photometry
    p.dec.setText('−2.3')
    p.fov.setText('11.2')
    cat=tmp_path/'별 목록.npz'
    cat.touch()
    p.set_catalog(cat)
    p.solve.click()
    settle(w)
    assert fake_photometry[0]['online'] is False and not fake_photometry[0]['calibrate']
    assert fake_photometry[0]['catalog']==cat
    assert fake_photometry[0]['hint']==dict(ra=180.,dec=-2.3,fov=11.2)
    assert '74개' in p.positions.text() and '0.37' in p.positions.text()
    assert not p.apply.isEnabled()
    p.overlay.click()
    np.testing.assert_allclose(w.canvas.stars[0],[8.5/272,11.5/176])
    p.clear_hint()
    p.clear_catalog.click()
    p.online.click()
    assert len(fake_photometry)==1
    p.calibrate.click()
    settle(w)
    assert fake_photometry[-1]['online'] and fake_photometry[-1]['hint'] is None
    assert w.settings.use_spcc and w.settings.spcc_profile==p.profile.currentData()
    assert '27개' in p.calibration.text() and '1.300' in p.calibration.text()
    assert len(w.canvas.stars)==1
    w.load_file(path)
    settle(w)
    assert not w.settings.use_spcc and not p.online.isChecked()
    assert not p.overlay.isChecked() and w.plan.solution is None
    assert len(fake_photometry)==2


def test_repeated_calibration_history_roi_and_recipe(ui,path,fake_photometry,monkeypatch):
    w=ui
    w.load_file(path)
    settle(w)
    w.tabs.setCurrentIndex(2)
    p=w.photo
    p.calibrate.click()
    settle(w)
    initial, first=w.settings,w.plan.spcc
    p.profile.setCurrentIndex(1)
    p.calibrate.click()
    settle(w)
    second=w.plan.spcc
    assert second is not first and w.settings.spcc_profile!=initial.spcc_profile
    w.undo()
    settle(w)
    assert w.settings==initial and w.plan.spcc is first
    assert p.profile.currentData()==initial.spcc_profile
    w.redo()
    settle(w)
    assert w.plan.spcc is second
    w._selected((.1,.05,.6,.4))
    settle(w)
    assert w.plan.spcc is second and w.settings.use_spcc
    p.apply.click()
    settle(w)
    assert not w.settings.use_spcc and w.auto_color.isEnabled()
    monkeypatch.setattr(gui.io,'read_settings',lambda path:initial)
    w.load_settings('settings.json')
    assert 'SPCC' in w.status.text() and not w.settings.use_spcc
    monkeypatch.setattr(gui.io,'read_settings',lambda path:replace(initial,spcc_profile='csv:missing-test-profile'))
    w.load_settings('settings.json')
    assert 'missing-test-profile' in w.status.text() and not w.settings.use_spcc
    assert len(fake_photometry)==2


def test_photometry_failure_and_warning_leave_manual_tools(ui,path,fake_photometry,monkeypatch):
    from starweave import photometry
    w=ui
    w.load_file(path)
    settle(w)
    w.tabs.setCurrentIndex(2)
    run=photometry.run
    def fail(*args,**kwargs):
        raise ValueError('좌표를 확인하세요.')
    monkeypatch.setattr(photometry,'run',fail)
    w.photo.solve.click()
    settle(w)
    assert '좌표를 확인' in w.status.text() and w.gains[0].isEnabled()
    def partial(*args,**kwargs):
        kwargs['calibrate']=False
        plan=run(*args,**kwargs)
        plan.info['spcc_warning']='분광 별 부족'
        plan.info['wcs_warning']='오프라인 좌표 사용'
        return plan
    monkeypatch.setattr(photometry,'run',partial)
    w.photo.calibrate.click()
    settle(w)
    assert w.plan.solution is not None and w.plan.spcc is None
    assert '분광 별 부족' in w.photo.calibration.text()
    assert '오프라인 좌표 사용' in w.status.text()
    assert '오프라인 좌표 사용' in w.photo.positions.toolTip()
    assert not w.settings.use_spcc and w.auto_color.isEnabled()


def test_nonlinear_history_allows_coordinates_only(ui,path,fake_photometry):
    from astropy.io import fits
    transformed=path.with_suffix('.fits')
    header=fits.Header()
    header.add_history('Histogram Transformation')
    fits.writeto(transformed,np.moveaxis(tifffile.imread(path).astype('f'),2,0),header)
    ui.tabs.setCurrentIndex(2)
    ui.load_file(transformed)
    settle(ui)
    assert '선형 원본' in ui.status.text() and not ui.photo.calibrate.isEnabled()
    assert 'Histogram Transformation' in ui.photo.calibrate.toolTip()
    ui.photo.solve.click()
    settle(ui)
    assert len(fake_photometry)==1 and not fake_photometry[0]['calibrate']
    assert '선형 원본' in ui.photo.calibration.text() and ui.plan.solution is not None
    ui.load_file(path)
    settle(ui)
    assert ui.photo.calibrate.isEnabled()


def test_photometry_cancellation_keeps_previous_preview(ui,path,fake_photometry,monkeypatch):
    from starweave import photometry
    entered=Event()
    def delayed(*args,check,**options):
        entered.set()
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            check()
            time.sleep(.005)
        raise AssertionError('Worker ignored cancel request')
    monkeypatch.setattr(photometry,'run',delayed)
    w=ui
    w.load_file(path)
    settle(w)
    w.tabs.setCurrentIndex(2)
    preview,settings=w.preview,w.settings
    w.photo.solve.click()
    until(entered.is_set)
    assert not w.save_button.isEnabled() and not w.photo.online.isEnabled()
    w.cancel_button.click()
    settle(w)
    assert w.preview is preview and w.settings==settings and '취소' in w.status.text()


def test_offline_local_spectra_and_export(ui,tmp_path,monkeypatch):
    """No source WCS. Solve from a local catalogue and recover the injected gains."""
    import socket
    from astropy.io import fits
    from test_spcc import _field

    requests=[]
    def offline(*args,**kwargs):
        requests.append(True)
        raise AssertionError('Offline processing must not access the network')
    monkeypatch.setattr(socket.socket,'connect',offline)
    monkeypatch.setattr(socket,'getaddrinfo',offline)
    image,_,catalog,_,gains=_field(monkeypatch,tmp_path)
    catalog['mag']=np.linspace(5.,10.,len(catalog['ra']))
    path=tmp_path/'선형 사진.fits'
    stars=tmp_path/'분광 목록.npz'
    fits.writeto(path,np.moveaxis(image,2,0))
    np.savez(stars,**catalog)
    ui.tabs.setCurrentIndex(2)
    ui.load_file(path)
    settle(ui)
    panel=ui.photo
    panel.set_catalog(stars)
    panel.profile.setCurrentIndex(panel.profile.findData('csv:Test'))
    panel.ra.setText('0.153')
    panel.dec.setText('36.1')
    panel.fov.setText('5.307')
    assert not panel.online.isChecked() and panel.calibrate.isEnabled()
    assert not panel.save_wcs.isEnabled()
    panel.solve.click()
    until(lambda:not ui.busy,timeout=35)
    assert ui.plan.solution is not None and ui.plan.spcc is None,ui.status.text()
    assert panel.save_wcs.isEnabled()
    panel.save_wcs.click()
    settle(ui)
    folder=ui.saved
    assert folder and folder.name.startswith('StarWeave_WCS_'),ui.status.text()
    assert {p.name for p in folder.iterdir()}=={'solved.fits','solution.wcs','matched_stars.csv','report.json'}
    np.testing.assert_array_equal(fits.getdata(folder/'solved.fits'),np.moveaxis(image,2,0))
    panel.calibrate.click()
    until(lambda:not ui.busy,timeout=35)
    assert ui.valid and ui.settings.use_spcc,ui.status.text()
    assert ui.plan.solution.info['matches']>=50
    assert ui.plan.spcc.info['matches']>=50
    np.testing.assert_allclose(ui.plan.spcc.gains,gains,rtol=.012)
    panel.overlay.click()
    assert ui.canvas.show_stars and len(ui.canvas.stars)==ui.plan.spcc.info['matches']
    panel.save_wcs.click()
    settle(ui)
    assert ui.saved!=folder and ui.settings.use_spcc
    np.testing.assert_array_equal(fits.getdata(ui.saved/'solved.fits'),np.moveaxis(image,2,0))
    ui.save_button.click()
    settle(ui)
    assert ui.saved and (ui.saved/'calibrated.fits').is_file(),ui.status.text()
    assert gui.io.read_settings(ui.saved/'settings.json')==ui.settings
    assert not requests
