"""Non-destructive colour and tone controls for StarWeave."""
from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen,
    QPixmap, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox, QButtonGroup, QDoubleSpinBox, QFileDialog, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QProgressBar, QScrollArea, QSizePolicy, QStackedWidget,
    QTabBar, QVBoxLayout, QWidget,
)

from . import develop as dev, develop_io as io
from .bg_gui import EXTENSIONS, EXTRA_STYLE, Slider
from .photometry_gui import PhotometryPanel
from .restoration_gui import RestorationPanel
from .finishing_gui import FinishingPanel
from .gui import (
    STYLE, VERSION, Check, Choice, Viewer, _app_icon, _box, _button, _graphic, _initialize_fonts,
    _label, _row, _rule,
)

EDIT_STYLE = """
QTabBar::tab { padding:8px 5px; }
QDoubleSpinBox {background:#0e1625; color:#b4f5e6; border:1px solid #334159;
    border-radius:4px; padding:3px 4px; font-size:13px;}
QDoubleSpinBox:focus {border:1px solid #76e3cd;}
QDoubleSpinBox:disabled {color:#73849d;}
QDoubleSpinBox QLineEdit {background:transparent; color:#b4f5e6; min-height:0; border:0; padding:0;}
QPushButton#link {background:transparent; color:#94e5d5; border:1px solid #365763;
    border-radius:5px; padding:4px 6px;}
QPushButton#link:hover, QPushButton#link:checked {background:#284955;}
QPushButton#link:disabled {color:#71829e; border-color:#273248;}
"""
CHANNELS = ('RGB', 'R', 'G', 'B')
COLORS = ('#7ce8d3', '#ff9994', '#91df96', '#8ebbff')


class Spin(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


class Parameter(QWidget):
    """One numerical setting shared by a slider and a precise value field."""
    changed = Signal(float)

    def __init__(self, name, low, high, value, digits=3, color=None):
        super().__init__()
        self.factor = 10**digits
        self.slider = Slider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName(name)
        self.spin = Spin()
        self.spin.setAccessibleName(name)
        self.spin.setDecimals(digits)
        self.spin.setKeyboardTracking(False)
        self.spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin.setFixedWidth(82 if digits>5 else 68)
        self.spin.setFixedHeight(28)
        # The Windows offscreen style gives a buttonless spin editor width 1.
        self.spin.lineEdit().setFixedWidth(self.spin.width()-8)
        self.spin.setSingleStep(.00001 if digits >= 5 else .01)
        self.slider.setSingleStep(max(1, round(self.spin.singleStep()*self.factor)))
        self.slider.setPageStep(max(1, round(self.factor*.05)))
        self.set_range(low, high)
        self.set_value(value)
        self.spin.valueChanged.connect(self._change)
        self.slider.valueChanged.connect(lambda v: self._change(v/self.factor))
        self.label = _label(name, 'section')
        self.label.setFixedWidth(63)
        if color:
            self.label.setStyleSheet(f'color:{color}')
        self.setLayout(_row(self.label, self.slider, self.spin))

    def _change(self, value):
        self.set_value(value)
        self.changed.emit(self.spin.value())

    def set_range(self, low, high):
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setRange(low, high)
        self.slider.setRange(round(low*self.factor), round(high*self.factor))
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)

    def set_value(self, value):
        self.spin.blockSignals(True)
        self.slider.blockSignals(True)
        self.spin.setValue(value)
        self.slider.setValue(round(value*self.factor))
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)


class TonePlot(QWidget):
    """Display log counts and zoom into the 16-bit input and result histograms."""
    changed = Signal(int, float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(103)
        self.setMaximumHeight(194)
        self.setMouseTracking(True)
        self.histograms = None
        self.values = (0., .5, 1.)
        self.channel = 0
        self.drag = None
        self.left = 0.
        self.span = 1.
        self.setToolTip('점선은 입력, 실선은 결과입니다. 아래 삼각형을 드래그하세요. 휠로 원하는 밝기 구간을 확대하고 두 번 클릭하면 전체 범위로 돌아갑니다.')

    def _positions(self):
        lo, mid, hi = self.values
        return [9 + (v-self.left)/self.span*(self.width()-18) for v in (lo, lo + mid*(hi-lo), hi)]

    def zoom(self, factor, target=None):
        span = 1. if factor<=.01 else min(1., max(1/2048, self.span/factor))
        start = self.values[0] - .20*span if target is None else self.left + target*(self.span-span)
        self.left = float(np.clip(start, 0., 1.-span))
        self.span = span
        self.update()

    def focus_input(self):
        if self.histograms is None:
            return
        counts = self.histograms[0][self.channel]
        cumulative = np.cumsum(counts)
        if cumulative[-1] <= 0:
            return
        a,b = np.searchsorted(cumulative, cumulative[-1]*np.array([.01,.98]))/(len(counts)-1)
        low,mid,high = self.values
        pivot = low+(high-low)*mid
        if low < b and pivot < b+6*max(b-a,.0001):
            a,b = min(a,low), max(pivot,b)
        self.span = min(1.,max(1/2048,(b-a)*1.45))
        self.left = float(np.clip((a+b-self.span)*.5,0.,1.-self.span))
        self.update()

    def wheelEvent(self, event):
        if self.histograms is not None:
            target = np.clip((event.position().x()-9)/(self.width()-18), 0., 1.)
            self.zoom(1.5**(event.angleDelta().y()/120), target)
            event.accept()

    def mouseDoubleClickEvent(self, event):
        self.drag = None
        self.zoom(0.01)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#090f1c'))
        p.drawRoundedRect(QRectF(self.rect()), 6, 6)
        width, height = self.width()-18, self.height()-25
        p.translate(9, 6)
        p.setPen(QPen(QColor('#253148'), 1))
        for i in range(1, 8):
            p.drawLine(QPointF(i*width/8, 0), QPointF(i*width/8, height))
        for i in range(1, 5):
            p.drawLine(QPointF(0, i*height/4), QPointF(width, i*height/4))
        if self.histograms is None:
            p.setPen(QColor('#8f9eb8'))
            p.drawText(QRectF(0, 0, width, height), Qt.AlignmentFlag.AlignCenter,
                       '사진을 열면 입력과 결과의 밝기 분포가 표시됩니다.')
            p.end()
            return
        before, after = self.histograms
        start, end = int(self.left*before.shape[1]), round((self.left+self.span)*before.shape[1])
        # Sum bins in each screen column. Maintain full precision when zooming.
        positions = np.linspace(0,end-start,min(end-start,width)+1,dtype=int)[:-1]
        def group(row):
            return np.add.reduceat(row[start:end],positions)
        curves = ((group(before[self.channel]), '#a6afc2', True),)
        mono = np.array_equal(after[1],after[3]) and np.array_equal(after[1],after[2])
        indices = (1,2,3) if not self.channel and not mono else (self.channel,)
        curves += tuple((group(after[i]), COLORS[i], False)
                        for i in indices)
        maximum = max(1., max(float(np.max(row)) for row, _, _ in curves))
        for row, color, dashed in curves:
            y = height * (1 - np.log1p(row)/np.log1p(maximum))
            path = QPainterPath(QPointF(0, y[0]))
            for i in range(1, len(row)):
                path.lineTo(i*width/(len(row)-1), y[i])
            pen = QPen(QColor(color), 1.25)
            if dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            else:
                shade = QColor(color)
                shade.setAlpha(28)
                area = QPainterPath(path)
                area.lineTo(width, height)
                area.lineTo(0, height)
                p.fillPath(area, shade)
            p.strokePath(path, pen)
        if self.span < 1.:
            p.setPen(QColor('#ced9eb'))
            p.drawText(QRectF(0,0,width,18), Qt.AlignmentFlag.AlignRight, f'{self.left:.5f} — {self.left+self.span:.5f}')
        for i, px in enumerate(self._positions()):
            x = px-9
            if x < -1 or x > width+1:
                continue
            p.setPen(QPen(QColor('#84d7d4' if i == 1 else '#91a1bc'), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(x, 0), QPointF(x, height))
            p.setBrush(QColor(('#101929','#69dfc9','#edf5ff')[i]))
            p.setPen(QPen(QColor('#bdcde3'), 1))
            p.drawPolygon(QPolygonF([QPointF(x, height+1), QPointF(x-6.5,height+13),
                                     QPointF(x+6.5,height+13)]))
        p.end()

    def _move(self, x):
        if self.drag is None:
            return
        v = self.left + self.span*np.clip((x-9)/(self.width()-18), 0., 1.)
        lo, _, hi = self.values
        if self.drag == 1:
            v = (v-lo)/max(hi-lo, .00001)
        self.changed.emit(self.drag, float(v))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.histograms is not None:
            x = event.position().x()
            distances = np.abs(np.array(self._positions())-x)
            if min(distances) < 14:
                self.drag = int(np.argmin(distances))

    def mouseMoveEvent(self, event):
        if self.histograms is not None:
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        self._move(event.position().x())

    def mouseReleaseEvent(self, event):
        self._move(event.position().x())
        self.drag = None


class DevelopCanvas(Viewer):
    selection = Signal(tuple)
    magnify = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.selecting = False
        self.start = self.end = self.roi = self.stars = self.ridge = self.example = None
        self.show_stars = False

    def select(self, active):
        self.selecting = active
        self.start = self.end = None
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if active else Qt.CursorShape.OpenHandCursor)
        self.viewport().update()

    def _locate(self, event):
        p = self.mapToScene(event.position().toPoint())
        r = self.item.boundingRect()
        return QPointF(np.clip(p.x(), 0, r.width()), np.clip(p.y(), 0, r.height()))

    def mousePressEvent(self, event):
        if self.selecting and event.button() == Qt.MouseButton.LeftButton:
            self.start = self.end = self._locate(event)
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if not self.selecting and event.button() == Qt.MouseButton.LeftButton:
            r = self.item.boundingRect()
            p = self.mapToScene(event.position().toPoint())
            if r.contains(p):
                self.magnify.emit((p.x()/r.width(),p.y()/r.height()))
                return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = self._locate(event)
            self.viewport().update()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.start is not None:
            r = self.item.boundingRect()
            box = QRectF(self.start, self._locate(event)).normalized()
            self.start = self.end = None
            if box.width() >= 2 and box.height() >= 2:
                self.selection.emit((box.left()/r.width(), box.top()/r.height(),
                                     box.right()/r.width(), box.bottom()/r.height()))
            self.viewport().update()
            return
        super().mouseReleaseEvent(event)

    def drawForeground(self, p, rect):
        if self.item.pixmap().isNull():
            return
        p.save()
        r = self.item.boundingRect()
        w, h = r.width(), r.height()
        scale = max(.001, self.transform().m11())
        if self.show_stars and self.stars is not None:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor('#81e8d0'), 1.35/scale))
            p.setBrush(Qt.BrushStyle.NoBrush)
            for x, y in self.stars:
                p.drawEllipse(QPointF(x*w, y*h), 5/scale, 5/scale)
        if self.example is not None:
            # Four unobtrusive corner marks locate the example even when the
            # requested crop has been clamped against the edge of the frame.
            x, y = self.example
            radius, tick = max(18., 19./scale), 6./scale
            for color,width in (('#091425',3.),('#81e8d0',1.5)):
                p.setPen(QPen(QColor(color),width/scale))
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        anchor = QPointF(x+sx*radius, y+sy*radius)
                        p.drawLine(anchor,anchor-QPointF(sx*tick,0))
                        p.drawLine(anchor,anchor-QPointF(0,sy*tick))
        if self.start is not None or (self.roi is not None and self.selecting):
            if self.start is not None:
                box = QRectF(self.start, self.end).normalized()
            else:
                left, top, right, bottom = self.roi
                box = QRectF(left*w, top*h, (right-left)*w, (bottom-top)*h)
            p.setPen(QPen(QColor('#78efd3'), 1.5/scale))
            p.setBrush(QColor(75, 204, 180, 42))
            p.drawRect(box)
        p.restore()


def _crop_position(center, source, crop):
    """Return the selected pixel within a native crop clamped to the image."""
    h,w = source.shape[:2]
    dh,dw = crop.shape[:2]
    return tuple(pos*n-max(0,min(n-size,round(pos*n-size/2)))
                 for pos,n,size in zip(center,(w,h),(dw,dh)))


def _set_spcc(settings,plan,enabled):
    if not enabled:
        return replace(settings,use_spcc=False,spcc_profile='',spcc_white='')
    return replace(settings,use_spcc=True,spcc_profile=plan.info['spcc_profile'],
                   spcc_white=plan.info['spcc_white'])


class Worker(QThread):
    progress = Signal(str)

    def __init__(self, action, doc, plan, settings, screen, request=None, previous=None):
        super().__init__()
        self.action = action
        self.doc = doc
        self.plan = plan
        self.settings = settings
        self.screen = screen
        self.request = request
        self.previous = previous
        self.center = self.detail = None
        self.finish_detail = False
        self.history_move = None
        self.error = ''
        self.cancelled = False
        self.result = None

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError

    def run(self):
        try:
            if self.action == 'save_wcs':
                self.progress.emit('색과 밝기를 바꾸지 않고 입력 사진에 좌표를 기록하는 중…')
                self.result = io.save_wcs(self.request, self.doc, self.plan, check=self.check)
                return
            if self.action == 'save':
                self.progress.emit('원본 해상도에서 색상과 밝기를 적용해 새 폴더에 저장 중…')
                self.result = io.save_result(self.request, self.doc, self.plan, self.settings, check=self.check)
                return
            if self.action == 'detail':
                self._detail()
                return
            if self.action == 'draft':
                self.result = dev.fin.draft(self.doc,self.plan,self.settings,self.screen,self.check,
                                            center=self.center)
                return
            if self.action in ('file', 'background'):
                if self.action == 'file':
                    self.progress.emit('선형 사진을 읽는 중…')
                    self.doc = io.load_file(self.request, check=self.check)
                    if self.doc.provenance.get('stage') == 'calibrated':
                        self.settings = replace(self.settings,auto_color=False,neutral=False)
                else:
                    self.progress.emit('배경 추출 결과를 원본 해상도로 불러오는 중…')
                    self.doc = io.from_background(*self.request, check=self.check)
                self.request = None
            self.check()
            if self.plan is None:
                self.progress.emit('별의 색과 하늘 배경을 분석하는 중…')
                self.plan = dev.prepare(self.doc, roi=self.settings.roi, check=self.check, previous=self.previous)
            if self.action == 'photometry':
                from . import photometry
                self.progress.emit('사진의 별과 카탈로그를 대조하는 중…')
                self.plan = photometry.run(self.doc,self.plan,**self.request,check=self.check,
                                           progress=self.progress.emit)
                self.check()
                if self.request['calibrate']:
                    self.settings = _set_spcc(self.settings,self.plan,self.plan.spcc is not None)
                elif self.plan.spcc is None or not dev.spcc_compatible(self.plan,self.settings):
                    self.settings = _set_spcc(self.settings,self.plan,False)
            if self.action in ('restore','polish'):
                self.progress.emit('원본 해상도에서 복원하는 중…' if self.action=='restore' else '마무리 보정을 계산하는 중…')
                self.settings = self.request
                self.plan = replace(self.plan,cache={},restore=self.plan.restore.copy(),polish=self.plan.polish.copy())
            if self.action=='file' and 'display_bounds' in self.doc.provenance:
                saved = dev.settings_from_dict(self.doc.provenance['settings'])
                self.settings = replace(self.settings,curves=saved.curves,preserve=saved.preserve,
                                        soft_shadows=saved.soft_shadows,protect=saved.protect)
            elif self.action in ('file', 'background', 'auto'):
                self.settings = dev.automatic(self.plan, self.settings)
            self.check()
            self.result = dev.preview(self.doc, self.plan, self.settings, check=self.check,
                                      screen=self.screen, progress=self.progress.emit)
            self.check()
            if self.center is not None:
                self._detail()
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__

    def _detail(self):
        render = dev.fin.detail if self.finish_detail else dev.detail
        self.detail = render(self.doc,self.plan,self.settings,center=self.center,size=768,
                             screen=self.screen,check=self.check)
        self.check()


def _pixmap(rgb):
    pixels = np.ascontiguousarray(rgb)
    h, w = pixels.shape[:2]
    image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class DevelopWindow(QMainWindow):
    """One serialized worker and a coalescing edit queue per source document."""
    def __init__(self, parent=None, stack_path=None, photometry=False, restoration=False, finishing=False):
        super().__init__(parent)
        _initialize_fonts(self)
        self.setWindowTitle(f'StarWeave {VERSION}  ·  색 보정 · 히스토그램 · 측광 · 선형 복원 · 마무리')
        self.setWindowIcon(_app_icon())
        self.setStyleSheet(STYLE+EXTRA_STYLE+EDIT_STYLE)
        self.setMinimumSize(980, 620)
        available = self.screen().availableGeometry()
        self.resize(min(1380, available.width()-36), min(875, available.height()-52))
        self.setAcceptDrops(True)
        self.stack_path = stack_path
        self.start_photometry = photometry
        self.start_restoration = restoration
        self.start_finishing = finishing
        self.detail_center = self.detail_pair = None
        self.path = self.doc = self.plan = self.preview = self.job = self.saved = None
        self.pending = self.closing = self.valid = self.syncing = False
        self.settings = dev.Settings()
        self.planned_roi = None
        self.channel = self.last_key = 0
        self.view = 1
        self.last_time = 0.
        self.history, self.future = [], []
        self.timer = QTimer(self, interval=65, singleShot=True)
        self.timer.timeout.connect(self._process)
        # Throttle the cheap drag preview. Only the newest settled value is
        # allowed to start a native separation, and only after a short pause.
        self.live_timer = QTimer(self,interval=32,singleShot=True)
        self.live_timer.timeout.connect(self._live_render)
        self.settle_timer = QTimer(self,interval=260,singleShot=True)
        self.settle_timer.timeout.connect(self._live_render)
        self.live_frame = self.live_plan = self.live_key = None
        self.live_pending = False
        self.live_commit = None
        self.live_generation = 0
        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(15,10,15,11)
        outer.setSpacing(9)
        symbol = QLabel()
        symbol.setPixmap(_graphic())
        self.filename = _label('새 작업')
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.open_button = _button('파일 열기', self.choose, tip='선형 TIFF 또는 FITS 한 장 열기  Ctrl+O')
        self.source_button = _button('현재 스택 열기', lambda: self.load_file(self.stack_path))
        self.source_button.setVisible(bool(stack_path))
        self.undo_button = _button('실행 취소', self.undo, 'quiet', '이전 설정으로 돌아갑니다  Ctrl+Z')
        self.redo_button = _button('다시 실행', self.redo, 'quiet', '취소한 설정을 복원합니다  Ctrl+Y')
        self.reset_button = _button('초기화', self.reset, 'quiet', '처음 열었을 때의 자동 색 보정과 밝기로 돌아갑니다.')
        header = _row(symbol, _label('StarWeave','brand'), _label(f'{VERSION}  ·  선형 편집','badge'),
                      self.filename, self.undo_button, self.redo_button, self.reset_button,
                      self.source_button, self.open_button, gap=5)
        header.setStretch(3,1)
        outer.addLayout(header)
        body = QHBoxLayout()
        body.setSpacing(11)
        body.addWidget(self._viewer(), 1)
        body.addWidget(self._sidebar())
        outer.addLayout(body, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0,0)
        self.progress.hide()
        outer.addWidget(self.progress)
        self.status = _label('선형 TIFF 또는 FITS를 열면 별의 상대 색 균형과 밝기를 자동으로 맞춥니다.', 'status')
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status.setMinimumHeight(30)
        self.cancel_button = _button('작업 취소', self.cancel, 'stop')
        self.retry_button = _button('다시 계산', self._queue)
        self.open_output = _button('결과 폴더 열기', self.open_saved)
        footer = _row(self.status, self.cancel_button, self.retry_button, self.open_output)
        footer.setStretch(0,1)
        outer.addLayout(footer)
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.choose)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, activated=self.redo)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save)
        if finishing:
            self.tabs.setCurrentIndex(4)
        elif restoration:
            self.tabs.setCurrentIndex(3)
        elif photometry:
            self.tabs.setCurrentIndex(2)
        self._controls()

    @property
    def busy(self):
        return self.pending or self.job is not None

    def _viewer(self):
        panel, box = _box(padding=10, gap=7)
        self.canvas = DevelopCanvas()
        self.canvas.selection.connect(self._selected)
        self.canvas.magnify.connect(self._native)
        self.views, self.view_group = [], QButtonGroup(self)
        for i, title in enumerate(('원본', '보정 결과')):
            b = _button(title, lambda checked, idx=i: self.set_view(idx), 'segment')
            b.setCheckable(True)
            self.view_group.addButton(b)
            self.views.append(b)
        self.views[1].setChecked(True)
        self.stf = _button('화면 자동 밝기', self._screen, 'link',
                           '히스토그램 설정 대신 자동 밝기(STF)를 화면에만 적용합니다. 저장 결과는 바뀌지 않습니다.')
        self.stf.setCheckable(True)
        self.zoom = _label('—')
        self.zoom.setMinimumWidth(40)
        self.zoom.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.zoomChanged.connect(lambda s:self.zoom.setText(f'{s*100:.0f}%'))
        self.minus = _button('−', lambda:self.canvas.zoom(.8), 'quiet')
        self.plus = _button('＋', lambda:self.canvas.zoom(1.25), 'quiet')
        self.fit_button = _button('화면 맞춤', self.canvas.fit, 'quiet')
        box.addLayout(_row(*self.views, self.stf, None, self.minus, self.zoom, self.plus, self.fit_button,gap=3))
        self.scene_stack = QStackedWidget()
        empty, center = _box('previewArea', 12, 9)
        center.addStretch()
        icon = QLabel()
        icon.setPixmap(_graphic(True))
        center.addWidget(icon,0,Qt.AlignmentFlag.AlignHCenter)
        center.addWidget(_label('보정할 사진을 여기에 놓으세요','hero'), 0, Qt.AlignmentFlag.AlignHCenter)
        center.addWidget(_label('배경을 추출한 선형 TIFF · FITS 한 장을 추천합니다.'),0,Qt.AlignmentFlag.AlignHCenter)
        self.select_button = _button('사진 선택', self.choose, 'primary')
        center.addWidget(self.select_button,0,Qt.AlignmentFlag.AlignHCenter)
        center.addStretch()
        self.scene_stack.addWidget(empty)
        self.scene_stack.addWidget(self.canvas)
        box.addWidget(self.scene_stack, 1)
        self.summary = _label('원본을 유지하고 색 보정과 히스토그램 설정을 별도로 저장합니다.')
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.summary)
        self.photo = PhotometryPanel()
        self.photo.requested.connect(self._photometry)
        self.photo.save_requested.connect(self.save_wcs)
        self.photo.apply.toggled.connect(self._use_spcc)
        self.photo.overlay.toggled.connect(self._overlay)
        box.addWidget(self.photo.details)
        self.restore = RestorationPanel(Parameter)
        self.restore.requested.connect(self._restore)
        self.restore.magnify.connect(self._native)
        self.restore.inspect.connect(self._inspect_star)
        self.restore.field.selected.connect(lambda pos:self._native(pos,replace_crop=True))
        self.restore.compare_changed.connect(lambda before:self.set_view(0 if before else 1))
        box.addWidget(self.restore.details)
        box.addWidget(_rule())
        self.protect = Check('지면 보호')
        self.protect.setToolTip('감지된 지면에는 하늘용 복원과 색 보정을 적용하지 않습니다. 보호를 변경하면 적용된 복원을 다시 계산합니다.')
        self.protect.toggled.connect(lambda v:self._edit('protect',protect=v))
        self.ground = _label('경계 분석 전')
        self.ground.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.load_settings_button = _button('설정 불러오기', self.choose_settings, 'quiet',
                                            '이전에 저장한 report.json의 편집 설정을 불러옵니다.')
        bottom = _row(self.protect, self.ground, self.load_settings_button)
        bottom.setStretch(1,1)
        box.addLayout(bottom)
        return panel

    def _sidebar(self):
        sidebar, outer = _box(padding=10, gap=7)
        sidebar.setFixedWidth(372)
        self.tabs = QTabBar()
        self.tabs.setDrawBase(False)
        self.tabs.addTab('색 보정')
        self.tabs.addTab('히스토그램')
        self.tabs.addTab('측광')
        self.tabs.addTab('선형 복원')
        self.tabs.addTab('마무리')
        self.polish = FinishingPanel(Parameter)
        self.polish.requested.connect(self._polish)
        self.polish.preview_changed.connect(self._live_changed)
        self.polish.show_layer.connect(lambda _:self.set_view(1))
        self.polish.inspect.connect(self._inspect_star)
        outer.addWidget(self.tabs)
        self.pages = QStackedWidget()
        for builder in (self._colour, self._tones, lambda:self.photo, lambda:self.restore,lambda:self.polish):
            page = QScrollArea()
            page.setWidgetResizable(True)
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page.setWidget(builder())
            self.pages.addWidget(page)
        self.tabs.currentChanged.connect(self.pages.setCurrentIndex)
        self.tabs.currentChanged.connect(self._tab_changed)
        outer.addWidget(self.pages, 1)
        outer.addWidget(_rule())
        self.destination = QLineEdit()
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        self.destination.setText(str((Path(root) if root else Path.home())/'StarWeave'))
        self.destination.setToolTip(self.destination.text())
        self.destination.setAccessibleName('결과 저장 위치')
        self.destination.textChanged.connect(self.destination.setToolTip)
        self.browse = _button('변경', self.choose_output)
        outer.addLayout(_row(_label('저장 위치','section'),self.destination,self.browse))
        self.save_button = _button('보정 결과 저장',self.save,'primary',
                                   '선형 색 보정 FITS·TIFF와 히스토그램을 적용한 포토샵용 16비트 TIFF를 새 폴더에 저장합니다.')
        outer.addWidget(self.save_button)
        return sidebar

    def _colour(self):
        panel, box = _box('settings', 4, 7)
        self.auto_color = Check('별 색 균형 자동 조절')
        self.auto_color.toggled.connect(lambda v:self._edit('auto',auto_color=v))
        self.overlay = _button('별 표시', self._overlay, 'link')
        self.overlay.setCheckable(True)
        box.addLayout(_row(self.auto_color,None,self.overlay))
        self.estimate = _label('사진 속 별의 상대적인 색을 사용합니다. 외부 카탈로그를 조회하지 않습니다.','muted',True)
        box.addWidget(self.estimate)
        self.balance = _label('R  —      G  —      B  —','value')
        box.addWidget(self.balance)
        self.return_relative = _button('SPCC 끄기  ·  일반 색 보정으로',lambda:self._use_spcc(False),'link')
        self.return_relative.hide()
        box.addWidget(self.return_relative)
        box.addWidget(_rule())
        self.neutral = Check('배경색 중화')
        self.neutral.toggled.connect(lambda v:self._edit('neutral', neutral=v))
        box.addWidget(self.neutral)
        self.region = _button('배경 영역 지정', self._select_region, 'link',
                              '별이나 성운이 적은 빈 하늘을 드래그하세요. 선택 영역에서 기준 배경색을 측정합니다.')
        self.region.setCheckable(True)
        self.clear_region = _button('자동 영역',lambda:self._edit('roi', roi=None),'quiet')
        box.addLayout(_row(self.region,self.clear_region))
        self.roi_hint = _label('별이나 성운이 적은 하늘을 직접 선택할 수 있습니다.', 'muted',True)
        box.addWidget(self.roi_hint)
        box.addWidget(_rule())
        self.gains_reset = _button('배율 초기화',lambda:self._edit('gains_reset',gains=(1.,1.,1.)),'quiet')
        box.addLayout(_row(_label('수동 색상 배율','heading'), None,self.gains_reset))
        self.gains = []
        for i, title in enumerate(('R  빨강','G  초록','B  파랑')):
            param = Parameter(title,.25,4.,1.,color=COLORS[i+1])
            param.changed.connect(lambda value, idx=i:self._change_gain(idx,value))
            self.gains.append(param)
            box.addWidget(param)
        box.addWidget(_label('자동 조절이 켜져 있으면 추정 배율에 곱합니다. 직접 조절하려면 자동 조절을 끄세요.', 'muted',True))
        box.addStretch()
        return panel

    def _tones(self):
        panel, box = _box('settings', 4, 5)
        self.channels, self.channel_group = [], QButtonGroup(self)
        for i, title in enumerate(CHANNELS):
            b = _button(title,lambda checked,idx=i:self._channel(idx),'segment')
            b.setCheckable(True)
            self.channel_group.addButton(b)
            self.channels.append(b)
        self.channels[0].setChecked(True)
        self.plot = TonePlot()
        self.plot.changed.connect(self._change_tone)
        box.addLayout(_row(*self.channels,None,_button('분포',self.plot.focus_input,'quiet','입력 밝기가 밀집된 구간 확대'),
                           _button('−', lambda:self.plot.zoom(.5),'quiet','그래프 축소'),
                           _button('＋',lambda:self.plot.zoom(2),'quiet','그래프 확대'),
                           _button('전체',lambda:self.plot.zoom(.01),'quiet','밝기 전체 범위'),gap=1))
        box.addWidget(self.plot, 1)
        box.addWidget(_label('점선 입력  ·  실선 결과  ·  휠 확대  ·  삼각형 드래그'))
        self.clipping = _label('암부 손실  —      명부 손실  —','value')
        self.clipping.setToolTip('화면 기준  ·  미리보기에서 0과 1로 잘린 개별 색 채널 값의 비율입니다. 보호된 지면은 집계에서 제외됩니다.')
        box.addWidget(self.clipping)
        self.tones = []
        for i, title in enumerate(('암부','중간톤','명부')):
            param = Parameter(title,0.,1.,(0.,.5,1.)[i],digits=6)
            param.changed.connect(lambda value, idx=i:self._change_tone(idx,value))
            self.tones.append(param)
            box.addWidget(param)
        self.tones[1].setToolTip('암부와 명부 사이에서 중간 밝기가 되는 상대 위치입니다. 낮출수록 밝아집니다.')
        self.preserve = Check('색상 유지  ·  밝기만 변환')
        self.preserve.setToolTip('공통 RGB 중간톤을 밝기에 적용해 별과 성운의 색 균형을 유지합니다.')
        self.preserve.toggled.connect(lambda v:self._edit('preserve', preserve=v))
        box.addWidget(self.preserve)
        self.soft = Check('풍경 암부 보호')
        self.soft.setToolTip('지면을 보호할 때 공통 곡선의 가장 어두운 부분을 부드럽게 연결해 구름이나 나뭇가지가 검게 잘리는 현상을 줄입니다.')
        self.soft.toggled.connect(lambda v:self._edit('soft_shadows',soft_shadows=v))
        box.addWidget(self.soft)
        self.auto_tone = _button('자동 밝기 적용', self._automatic,'link',
                                 '자동 화면 밝기(STF)를 공통 히스토그램에 복사합니다. 개별 채널 설정도 초기화됩니다.')
        self.linear = _button('선형으로', self._identity,'quiet','공통 및 개별 채널을 변환 전 상태로 초기화합니다.')
        box.addLayout(_row(self.auto_tone, self.linear))
        self.tone_hint = _label('','muted',True)
        box.addWidget(self.tone_hint)
        return panel

    def _controls(self):
        self.syncing = True
        self.auto_color.setChecked(self.settings.auto_color and not self.settings.use_spcc)
        self.neutral.setChecked(self.settings.neutral)
        self.protect.setChecked(self.settings.protect)
        self.preserve.setChecked(self.settings.preserve)
        self.soft.setChecked(self.settings.soft_shadows)
        self.canvas.roi = self.settings.roi
        for control, gain in zip(self.gains, self.settings.gains):
            control.set_value(gain)
        self._tone_controls()
        self.syncing = False
        self._state()

    def _tone_controls(self):
        lo, mid, hi = self.settings.curves[self.channel]
        self.tones[0].set_range(0., hi-.000001)
        self.tones[1].set_range(.000001,.999999)
        self.tones[2].set_range(lo+.000001,1.)
        for param, value in zip(self.tones,(lo,mid,hi)):
            param.set_value(value)
        self.plot.channel = self.channel
        self.plot.values = (lo,mid,hi)
        self.plot.update()

    def _state(self):
        loaded = self.doc is not None
        live = self.job is not None and self.job.action in ('draft','live')
        locked = self.live_commit is not None or (self.job is not None and self.job.action not in ('preview','draft','live'))
        ready = loaded and not locked
        color = ready and self.doc.image.ndim == 3
        for widget in (self.open_button,self.source_button,self.select_button):
            widget.setEnabled(not self.busy)
        self.pages.setEnabled(ready)
        self.undo_button.setEnabled(ready and bool(self.history))
        self.redo_button.setEnabled(ready and bool(self.future))
        self.reset_button.setEnabled(ready)
        self.load_settings_button.setEnabled(ready and not self.busy)
        self.destination.setEnabled(not locked)
        self.browse.setEnabled(not locked)
        self.cancel_button.setVisible(self.busy)
        self.cancel_button.setEnabled(self.job is None or not self.job.isInterruptionRequested())
        self.retry_button.setVisible(loaded and not self.valid and not self.busy)
        self.progress.setVisible(locked)
        self.open_output.setVisible(self.saved is not None)
        self.save_button.setEnabled(self.valid and not self.busy)
        self.save_button.setText('보정 결과 저장  ·  화면 자동 밝기 제외' if self.stf.isChecked() else '보정 결과 저장')
        self.protect.setEnabled(ready and self.doc.ridge is not None
                                 and not ((self.settings.restoration or self.settings.polish) and self.busy))
        self.soft.setVisible(loaded and self.doc.ridge is not None)
        self.soft.setEnabled(ready and self.settings.protect)
        self.photo.set_state(self.plan,ready and self.valid and not self.busy,color,self.settings.use_spcc)
        self.restore.state(ready and self.valid and not self.busy,color,
                           loaded and bool(self.doc.meta.get('nonlinear_history')),self.detail_pair is not None)
        self.polish.state(ready and self.valid and (not self.busy or live),loaded and self.doc.image.ndim==3,
                          dev.fin.sensor(self.doc,self.settings),self.tabs.currentIndex()==4 and self.detail_pair is not None)
        self.return_relative.setVisible(self.settings.use_spcc)
        for control in (self.stf,self.minus,self.plus,self.fit_button,*self.views):
            control.setEnabled(ready and self.preview is not None)
        if self.detail_pair is not None and self.tabs.currentIndex()==3 and not self.settings.restoration:
            self.views[0].setEnabled(False)
        for control in (self.auto_color,self.neutral,self.region,self.gains_reset,self.preserve,
                        *self.gains,*self.channels[1:]):
            control.setEnabled(color)
        self.overlay.setEnabled(color and self.plan is not None and len(self.plan.estimate.stars)>0)
        self.auto_color.setEnabled(color and not self.settings.use_spcc)
        self.clear_region.setEnabled(color and self.settings.roi is not None)
        self.auto_tone.setEnabled(self.valid and self.plan is not None and not self.busy)
        self.auto_tone.setText('화면 밝기 복사' if self.stf.isChecked() else '자동 밝기 적용')
        self.tone_hint.setText('미리보기 전용 밝기입니다. ‘화면 밝기 복사’로 현재 채널별 설정을 자동 밝기로 대체합니다.'
                               if self.stf.isChecked() else
                               '‘자동 밝기 적용’은 채널별 설정을 초기화하고 전체 밝기를 한 번에 맞춥니다.')
        if loaded:
            warning = self.doc.provenance.get('ridge_warning')
            if warning:
                text = str(warning) if len(str(warning))<34 else str(warning)[:31]+'…'
            elif self.doc.ridge is None:
                text = '감지된 지면 없음  ·  화면 전체 적용'
            elif self.settings.protect:
                text = ('상단' if self.doc.inverted else '하단') + ' 감지  ·  지면은 별도 밝기로 표시'
            else:
                text = '화면 전체에 색상과 밝기 적용'
            self.ground.setText(text)
            self.ground.setToolTip(str(warning) if warning else text)
        self.roi_hint.setText('빈 하늘을 드래그하세요. 버튼을 다시 누르면 이동합니다.' if self.region.isChecked()
                              else '선택한 영역에서 배경색을 측정합니다.' if self.settings.roi
                              else '별이나 성운이 적은 하늘을 직접 선택할 수 있습니다.')

    def _message(self, text, error=False):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setStyleSheet('color:#ffb49b' if error else '')

    def _edit(self, key, **values):
        if self.syncing or self.doc is None or self.closing or (self.job and self.job.action not in ('preview','draft','live')):
            return
        if key=='protect' and self.settings.restoration is not None:
            if not self.busy:
                self._start('restore',replace(self.settings,**values))
            return
        if key=='protect' and self.settings.polish is not None:
            if not self.busy:
                self._start('polish',replace(self.settings,**values))
            return
        self._replace(replace(self.settings,**values), key)

    def _snapshot(self):
        # Keep only the lightweight measurement records. A full plan also owns
        # the preview buffers and cannot safely be kept for each history entry.
        meta = {k:v for k,v in self.plan.info.items() if k.startswith(('spcc','wcs','solution'))}
        return self.settings,self.plan.solution,self.plan.spcc,meta

    def _replace(self, settings, key=None):
        if settings == self.settings:
            return
        now = time.monotonic()
        if not isinstance(key,tuple) or key != self.last_key or now-self.last_time > .45:
            self.history.append(self._snapshot())
            self.history = self.history[-100:]
        self.last_key, self.last_time = key, now
        self.future.clear()
        self.settings = settings
        self._controls()
        self._queue()

    def _change_gain(self, idx, value):
        gains = list(self.settings.gains)
        gains[idx] = value
        self._edit(('gain',idx),gains=tuple(gains))

    def _change_tone(self, idx, value):
        if self.syncing or self.doc is None:
            return
        if self.stf.isChecked():
            self.stf.setChecked(False)
            self._queue()
        curves = list(self.settings.curves)
        line = list(curves[self.channel])
        spin = self.tones[idx].spin
        line[idx] = round(float(np.clip(value,spin.minimum(),spin.maximum())),6)
        curves[self.channel] = tuple(line)
        self._edit(('tone',self.channel,idx),curves=tuple(curves))

    def _channel(self, idx):
        self.channel = idx
        self.channels[idx].setChecked(True)
        self._tone_controls()

    def _history(self, undo):
        if undo and self.tabs.currentIndex()==4 and self.polish.dirty:
            self.polish.revert()
            return
        source,target = (self.history,self.future) if undo else (self.future,self.history)
        if source and (self.job is None or self.job.action == 'preview'):
            settings,solution,spcc,_ = source[-1]
            if (not self.busy and solution is self.plan.solution and spcc is self.plan.spcc
                    and settings.polish != self.settings.polish):
                self._start('polish',settings,history_move=(source,target))
                return
            if (not self.busy and solution is self.plan.solution and spcc is self.plan.spcc
                    and (settings.restoration != self.settings.restoration
                         or (settings.restoration and settings.protect != self.settings.protect))):
                # Returning to an older PSF may require a new full-resolution run.
                # Only move the history cursor when that run has succeeded.
                self._start('restore',settings,history_move=(source,target))
                return
            self.last_key = None
            target.append(self._snapshot())
            self.settings,solution,spcc,meta = source.pop()
            if solution is not self.plan.solution or spcc is not self.plan.spcc:
                info = {k:v for k,v in self.plan.info.items() if not k.startswith(('spcc','wcs','solution'))}
                self.plan = replace(self.plan,solution=solution,spcc=spcc,info={**info,**meta},cache={})
                self.photo.restore_profile(self.plan)
                self.photo.present(self.plan,self.doc.image.ndim==3)
            self.stf.setChecked(False)
            self._controls()
            self._queue()

    def undo(self):
        self._history(True)

    def redo(self):
        self._history(False)

    def reset(self):
        self.polish.sync(None)
        self.restore.sync(None,{})
        self._channel(0)
        self.plot.zoom(.01)
        self.stf.setChecked(False)
        self.region.setChecked(False)
        self.canvas.select(False)
        self.overlay.setChecked(False)
        self.photo.overlay.setChecked(False)
        self.canvas.show_stars = False
        if self.settings != self.initial:
            self._replace(self.initial)
        else:
            self._queue()

    def _screen(self):
        self.view = 1
        self.views[1].setChecked(True)
        if self.stf.isChecked() and self.tabs.currentIndex()!=3:
            self.tabs.setCurrentIndex(1)
        self._queue()

    def _automatic(self):
        if self.plan is not None and not self.busy:
            self.stf.setChecked(False)
            self._channel(0)
            self._start('auto')

    def _identity(self):
        self.stf.setChecked(False)
        self._channel(0)
        self._edit('identity',curves=dev.identity_curves())
        self._queue()

    def _overlay(self,*_):
        if self.plan is None or self.tabs.currentIndex() in (3,4):
            self.canvas.stars = None
            self.canvas.show_stars = False
        elif self.tabs.currentIndex()==2:
            self.canvas.stars = self.photo.points(self.plan,self.doc.image.shape)
            self.canvas.show_stars = self.photo.overlay.isChecked()
        else:
            self.canvas.stars = self.plan.estimate.stars
            self.canvas.show_stars = self.overlay.isChecked()
        self.canvas.viewport().update()

    def _tab_changed(self,index):
        if self.live_commit is None:
            self._live_stop()
        self.photo.details.setVisible(index==2)
        self.restore.details.setVisible(index==3)
        if index in (2,3,4):
            self.region.setChecked(False)
            self.canvas.select(False)
            if index==2 and not self.photo.loaded:
                self.photo.load_profiles(self.doc.meta.get('camera','') if self.doc else None)
        if self.detail_pair is not None or index!=3:
            self.detail_pair = self.detail_center = None
            if self.doc is not None:
                self._state()
        self._restore_views()
        if self.preview is not None:
            self.set_view(1)
            if index==4 and self.polish.dirty:
                self._live_changed()
        self._overlay()

    def _restore_views(self):
        if self.tabs.currentIndex()==4 and (self.settings.polish or self.polish.dirty):
            self.views[0].setText('마무리 전')
            self.views[1].setText('마무리 후')
            return
        active = self.tabs.currentIndex()==3 and self.settings.restoration is not None
        self.views[0].setText('복원 전' if active else '원본')
        self.views[1].setText('복원 후' if active else '보정 결과')

    def _live_stop(self):
        self.live_generation += 1
        self.live_timer.stop()
        self.settle_timer.stop()
        self.live_pending = False
        self.live_frame = self.live_plan = self.live_key = self.live_commit = None
        if self.job and self.job.action in ('draft','live'):
            self.job.requestInterruption()

    def _live_changed(self):
        if self.closing or self.tabs.currentIndex()!=4 or not self.valid:
            return
        self._restore_views()
        if not self.polish.dirty:
            self._live_stop()
            self.set_view(1)
            self._message('마지막으로 적용한 마무리 설정을 표시합니다.')
            return
        if self.job and self.job.action not in ('draft','live'):
            return
        self.view = 1
        self.views[1].setChecked(True)
        self.live_pending = True
        if self.job and self.job.action=='live':
            self.job.requestInterruption()
        if not self.live_timer.isActive():
            self.live_timer.start()
        self.settle_timer.start()
        self._message('마무리 미리보기 갱신 중…  ·  저장하려면 설정 적용을 누르세요.')

    def _live_render(self):
        if (self.busy or self.closing or not self.valid or not self.live_pending
                or not self.polish.dirty or self.tabs.currentIndex()!=4):
            return
        # One outstanding render, one slot for the latest set of controls.
        fast=self.settle_timer.isActive()
        self.live_pending=fast
        self._start('draft' if fast else 'live',replace(self.settings,polish=self.polish.options()))

    def _live_finished(self,worker):
        if self.live_commit is not None:
            target,self.live_commit=self.live_commit,None
            if worker.action=='live' and worker.settings==target and not (worker.cancelled or worker.error):
                # Let the ordinary success path commit one undo checkpoint.
                worker.action='polish'
                self._live_stop()
                return False
            self._start('polish',target)
            return True
        if (worker.generation==self.live_generation and not worker.cancelled and
                self.polish.dirty and self.tabs.currentIndex()==4 and self.valid):
            fast = worker.action=='draft'
            latest = worker.settings.polish==self.polish.options()
            if worker.error:
                if not fast and latest:
                    self.live_frame=None
                    self.set_view(1)
                    self._message('미리보기를 계산할 수 없습니다. '+worker.error,True)
            elif latest or (fast and self.settle_timer.isActive()):
                # Dropping every intermediate frame would freeze the canvas
                # during a drag. Never let a late frame replace a settled one.
                if fast:
                    self.live_frame=worker.result
                else:
                    v=worker.result
                    self.live_frame=worker.detail[1:] if worker.detail else (v.after,v.starless,v.stars)
                    self.live_plan=worker.plan
                    self.live_key=worker.settings
                self.set_view(self.view)
                self._message('축소 미리보기  ·  잠시 후 정밀 미리보기로 바뀝니다.' if fast else
                              '마무리 미리보기  ·  설정 적용으로 확정하거나 되돌리기로 취소하세요.')
        if self.live_pending and not self.live_timer.isActive() and (
                not self.settle_timer.isActive() or worker.settings.polish!=self.polish.options()):
            self._live_render()
        if not self.job:
            self._state()
        return True

    def _polish(self,options):
        if not self.valid or self.closing:
            return
        if self.job and self.job.action in ('draft','live'):
            # Applying while the last exact frame is in flight should not
            # restart a costly separation or let a previous slider value win.
            target=replace(self.settings,polish=options)
            if self.job.action!='live' or self.job.settings!=target:
                self._live_stop()
            self.live_commit=target
            self._state()
            return
        if self.busy:
            return
        self._start('polish',replace(self.settings,polish=options))

    def _restore(self, options):
        if self.busy or not self.valid or self.closing:
            return
        if options is not None and self.doc.meta.get('nonlinear_history'):
            self._message('복원에는 밝기 변환 전 선형 사진을 사용하세요.',True)
            return
        self._start('restore',replace(self.settings,restoration=options))

    def _inspect_star(self,xy):
        if self.tabs.currentIndex() not in (3,4) or self.busy or not self.valid:
            return
        if xy is None:
            if self.detail_pair is not None:
                self._native()
            return
        h,w=self.doc.image.shape[:2]
        if self.tabs.currentIndex()==3:
            self.set_view(1)
        self._native(((xy[0]+.5)/w,(xy[1]+.5)/h),replace_crop=True)

    def _native(self, center=None, *, replace_crop=False):
        if self.busy or not self.valid or self.closing or self.tabs.currentIndex() not in (3,4):
            return
        if self.tabs.currentIndex()==4 and not (self.settings.polish or self.polish.dirty):
            self._message('권장값이나 설정을 먼저 적용한 뒤 사진을 두 번 클릭하세요.')
            return
        if self.detail_pair is not None and not replace_crop:
            self._live_stop()
            self.detail_pair = self.detail_center = None
            self.set_view(self.view)
            self.canvas.fit()
            self._state()
            self._message('전체 사진  ·  사진을 두 번 클릭하면 원본 크기로 확인할 수 있습니다.')
            if self.polish.dirty:
                self._live_changed()
            return
        if center is None:
            r = self.canvas.item.boundingRect()
            p = self.canvas.mapToScene(self.canvas.viewport().rect().center())
            center = (float(np.clip(p.x()/r.width(),0,1)),float(np.clip(p.y()/r.height(),0,1)))
        self._start('detail',center)

    def _use_spcc(self,enabled):
        if self.syncing or self.closing or not self.plan or self.plan.spcc is None:
            return
        self._replace(_set_spcc(self.settings,self.plan,enabled))

    def _photometry(self,calibrate):
        if self.busy or not self.valid or self.closing:
            return
        try:
            request = self.photo.request(calibrate)
        except ValueError as exc:
            self._message(str(exc),True)
            return
        self.region.setChecked(False)
        self.canvas.select(False)
        self._start('photometry',request)

    def _select_region(self):
        self.canvas.select(self.region.isChecked())
        self._state()

    def _selected(self, roi):
        self.region.setChecked(False)
        self.canvas.select(False)
        self._edit('roi',roi=roi,neutral=True)

    def choose(self):
        if self.busy:
            return
        name,_ = QFileDialog.getOpenFileName(self,'선형 사진 열기','','선형 사진 (*.tif *.tiff *.fits *.fit *.fts)')
        if name:
            self.load_file(name)

    def choose_settings(self):
        name,_ = QFileDialog.getOpenFileName(self,'편집 설정 불러오기','','StarWeave 설정 (*.json)')
        if name:
            self.load_settings(name)

    def load_settings(self,path):
        if not self.load_settings_button.isEnabled():
            return
        try:
            settings = io.read_settings(Path(path))
        except (ValueError,OSError,TypeError,KeyError) as exc:
            self._message('설정을 읽지 못했습니다. '+str(exc),True)
            return
        # A calibrated sibling already contains the linear part of its own
        # recipe. Only resume the reversible display stages in that case.
        if ('display_bounds' in self.doc.provenance and self.path is not None
                and Path(path).resolve().parent==self.path.resolve().parent
                and settings==dev.settings_from_dict(self.doc.provenance['settings'])):
            settings = dev.Settings(auto_color=False,neutral=False,curves=settings.curves,
                                    preserve=settings.preserve,protect=settings.protect,
                                    soft_shadows=settings.soft_shadows,polish=settings.polish)
        if settings.restoration is not None and self.doc.meta.get('nonlinear_history'):
            self._message('복원 설정에는 밝기 변환 전 선형 사진이 필요합니다.',True)
            return
        if settings.use_spcc and not dev.spcc_compatible(self.plan,settings):
            self.tabs.setCurrentIndex(2)
            if self.photo.history_warning:
                self._message(self.photo.history_warning,True)
                return
            if self.doc.image.ndim != 3:
                self._message('흑백 사진에는 SPCC 설정을 적용할 수 없습니다. RGB 선형 사진을 열어 주세요.',True)
                return
            for value,combo in ((settings.spcc_profile,self.photo.profile),(settings.spcc_white,self.photo.white)):
                index = combo.findData(value)
                if index<0:
                    self._message(f'이 컴퓨터에 설정의 {combo.accessibleName()} 항목이 없습니다.  ·  {value}',True)
                    return
                combo.setCurrentIndex(index)
            self._message('측광 설정을 적용하려면 같은 RGB 응답과 백색 기준으로 SPCC를 실행한 뒤 설정을 다시 불러오세요.',True)
            return
        self.stf.setChecked(False)
        self._channel(0)
        if settings.polish!=self.settings.polish:
            self._start('polish',settings)
            return
        if (settings.restoration != self.settings.restoration or
                (settings.restoration and settings.protect != self.settings.protect)):
            self._start('restore',settings)
            return
        if settings == self.settings:
            self._queue()
        else:
            self._replace(settings)

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self,'결과 폴더를 만들 위치',self.destination.text())
        if path:
            self.destination.setText(path)

    def open_saved(self):
        if self.saved and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved))):
            self._message('폴더를 열 수 없습니다. '+str(self.saved),True)

    def dragEnterEvent(self,event):
        if not self.busy and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self,event):
        if self.busy:
            return
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            path = Path(urls[0].toLocalFile())
            if path.suffix.lower() == '.json' and self.doc is not None:
                self.load_settings(path)
            else:
                self.load_file(path)
        else:
            self._message('선형 사진 한 장을 선택하세요.',True)
        event.acceptProposedAction()

    def load_file(self,path):
        if not path or self.busy or self.closing:
            return
        path = Path(path).expanduser().absolute()
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            self._message('열 수 있는 선형 TIFF 또는 FITS 파일을 선택하세요.',True)
            return
        self._load('file',path)

    def load_background(self,image,meta,model,settings):
        if not self.busy and not self.closing:
            self._load('background',(image,meta,model,settings))

    def _load(self,action,request):
        self._live_stop()
        self.doc = self.plan = self.preview = self.saved = self.planned_roi = None
        self.path = request if action == 'file' else Path(request[1]['path'])
        self.filename.setText(self.path.name+('  ·  배경 추출본' if action=='background' else ''))
        self.filename.setToolTip(str(self.path))
        self.history.clear()
        self.future.clear()
        self.last_key = None
        self.settings = dev.Settings()
        self.valid = False
        self.stf.setChecked(False)
        self._channel(0)
        self.photo.reset()
        self.detail_pair = self.detail_center = None
        self.restore.sync(None,{})
        self.restore.show_before(False)
        self.polish.sync(None)
        self.polish.present(None,{})
        tab = self.tabs.currentIndex()
        self.tabs.setCurrentIndex(4 if self.start_finishing or tab==4 else 3 if self.start_restoration or tab==3 else 2 if self.start_photometry or tab==2 else 0)
        self._restore_views()
        self.plot.histograms = None
        self.plot.zoom(.01)
        self.overlay.setChecked(False)
        self.canvas.show_stars = False
        self.canvas.stars = None
        self.canvas.example = None
        self.region.setChecked(False)
        self.canvas.select(False)
        self.canvas.item.setPixmap(QPixmap())
        self.canvas.fitted = True
        self.scene_stack.setCurrentIndex(0)
        self.ground.setText('경계 분석 전')
        self.estimate.setText('색 균형 분석 전')
        self.balance.setText('R  —      G  —      B  —')
        self.summary.setText(self.path.name)
        self.clipping.setText('암부 손실  —      명부 손실  —')
        self.zoom.setText('—')
        self.view = 1
        self.views[1].setChecked(True)
        self._controls()
        self._start(action,request)

    def set_view(self,idx):
        self.view = idx
        self.views[idx].setChecked(True)
        if self.preview is None:
            return
        restoring = self.tabs.currentIndex()==3
        comparable = restoring and self.preview.restoration_before is not None
        native = self.detail_pair is not None and self.tabs.currentIndex() in (3,4)
        if native and restoring and not comparable:
            idx = self.view = 1
            self.views[1].setChecked(True)
        image = self.preview.after if idx else self.preview.restoration_before if comparable else self.preview.before
        if restoring and idx and self.preview.unfinished is not None:
            image = self.preview.unfinished
        polishing = self.tabs.currentIndex()==4 and self.preview.unfinished is not None
        if polishing:
            if not idx:
                image = self.preview.unfinished
            elif self.polish.layer and self.preview.starless is not None:
                image = self.preview.starless if self.polish.layer==1 else self.preview.stars
        if native:
            image = self.detail_pair[idx]
            if polishing and idx and self.polish.layer and self.detail_pair[2] is not None:
                image = self.detail_pair[1+self.polish.layer]
        live = self.tabs.currentIndex()==4 and self.polish.dirty and self.live_frame is not None
        if live:
            if idx:
                layer = self.polish.layer if self.live_frame[1] is not None else 0
                image = self.live_frame[layer]
            elif not polishing:
                image = self.detail_pair[0] if native else self.preview.after
        self.canvas.example = None
        if native and comparable:
            point = self.restore.rounding().get('example')
            h,w = self.doc.image.shape[:2]
            if point is not None and self.detail_center==((point[0]+.5)/w,(point[1]+.5)/h):
                self.canvas.example = _crop_position(self.detail_center,self.doc.image,image)
        self.scene_stack.setCurrentIndex(1)
        self.canvas.set_image(_pixmap(image),preserve=True)
        h,w = self.doc.image.shape[:2]
        label = '보정 결과' if idx else '색 보정 전  ·  같은 밝기 변환'
        if polishing:
            label = ('마무리 후','배경만  ·  별 분리 추정','별만  ·  최종 기여분')[self.polish.layer] if idx else '마무리 전'
        if live:
            label = ('마무리 미리보기','배경만 미리보기','별만 미리보기')[layer] if idx else '마무리 전'
        self.restore.show_before(comparable and not idx)
        self.restore.field.mark(self.detail_center if native else None)
        if comparable:
            label = ('복원 후' if idx else '복원 전')+'  ·  같은 색과 밝기'
        if native:
            label += '  ·  원본 픽셀 부분 보기'
        if self.stf.isChecked():
            label += '  ·  화면 자동 밝기(STF)'
        self.summary.setText(f'{w:,} × {h:,}  ·  {label}  ·  휠 확대, 드래그 이동')
        self.summary.setToolTip(self.summary.text())

    def _present(self):
        self.polish.present(self.settings.polish,self.preview.polish_info)
        info = self.plan.restore.get('result')
        if self.settings.restoration != self.restore.active:
            self.restore.sync(self.settings.restoration,info.info if info and self.settings.restoration else {})
        elif self.settings.restoration and info is not None:
            self.restore.measured = info.info
        self._restore_views()
        self._overlay()
        self.photo.present(self.plan,self.doc.image.ndim==3)
        est = self.plan.estimate
        if self.settings.use_spcc and self.plan.spcc is not None:
            self.estimate.setText('SPCC 배율에 아래 수동 배율을 곱합니다.')
            self.estimate.setToolTip('측광 탭에서 응답과 백색 기준을 바꿔 다시 실행할 수 있습니다.')
            self.balance.setText('SPCC  ' + '    '.join(f'{c}  {v:.3f}' for c,v in zip('RGB',self.plan.spcc.gains)))
        elif self.doc.image.ndim == 2:
            self.estimate.setText('흑백 사진은 히스토그램의 공통 밝기만 조절할 수 있습니다.')
            self.balance.setText('흑백 사진')
        else:
            count = len(est.stars)
            self.estimate.setText(f'별 {count}개  ·  사진 속 별을 기준으로 한 상대 색 균형입니다.'
                                  if est.reliable else f'별 {count}개  ·  {est.reason}  수동 배율을 사용하세요.')
            self.estimate.setToolTip('외부 카탈로그 없이 사진 속 별을 기준으로 추정합니다. '+str(est.reason))
            self.balance.setText('추정  ' + '    '.join(f'{c}  {v:.3f}' for c,v in zip('RGB',est.gains)))
        self.plot.histograms = (self.preview.hist_in,self.preview.hist_out)
        self.plot.update()
        lo,hi = self.preview.clipped
        self.clipping.setText(f'암부 손실 {lo:.3f}%     명부 손실 {hi:.3f}%')
        self.clipping.setStyleSheet('color:#ffbb96' if max(lo,hi)>1. else '')
        if 'bounds' in self.plan.info:
            a,b = self.plan.info['bounds']
            self.tones[0].setToolTip(f'입력 범위 {a:.6g} ~ {b:.6g}를 0~1로 정규화한 암부 기준입니다.')
        self.set_view(self.view)

    def _queue(self):
        if self.closing or self.doc is None:
            return
        self._live_stop()
        self.valid = False
        self.pending = True
        self.saved = None
        self.timer.start()
        self._state()

    def _process(self):
        if self.pending and not self.job and not self.closing:
            self.pending = False
            self._start('preview')

    def save(self):
        self._save('save')

    def save_wcs(self):
        if self.plan is not None and self.plan.solution is not None:
            self._save('save_wcs')

    def _save(self, action):
        if self.busy or not self.valid:
            return
        if action=='save' and self.polish.dirty:
            self.tabs.setCurrentIndex(4)
            self._message('마무리 설정을 변경했습니다. 설정 적용 또는 되돌리기를 누른 다음 저장하세요.',True)
            return
        if action=='save' and self.restore.dirty:
            self.tabs.setCurrentIndex(3)
            self._message('복원 설정을 변경했습니다. ‘설정 적용’ 또는 ‘되돌리기’를 누른 다음 저장하세요.',True)
            return
        text = self.destination.text().strip()
        if not text:
            self._message('결과를 저장할 폴더를 선택하세요.',True)
            return
        try:
            path = Path(text).expanduser().absolute()
        except (ValueError,OSError,RuntimeError) as exc:
            self._message(str(exc),True)
            return
        self._start(action,path)

    def _start(self,action,request=None,history_move=None):
        if action in ('save','save_wcs'):
            self.region.setChecked(False)
            self.canvas.select(False)
        live=action in ('draft','live')
        target = request if live or action in ('restore','polish') else self.settings
        plan = self.plan if target.roi == self.planned_roi else None
        if (live or (action=='polish' and target==self.live_key and history_move is None)) and self.live_plan:
            # Only a complete native preview can donate its separation cache.
            plan=self.live_plan
        if live:
            plan=replace(plan,cache=plan.cache.copy(),restore=plan.restore.copy(),polish=plan.polish.copy())
        else:
            self._live_stop()
        self.job = Worker(action,self.doc,plan,target,self.stf.isChecked(),request,previous=self.plan)
        self.job.generation=self.live_generation
        self.job.center = request if action=='detail' else self.detail_center
        self.job.finish_detail = self.tabs.currentIndex()==4
        if self.job.finish_detail and target.polish is None and not (action=='detail' and self.polish.dirty):
            self.job.center = None
        self.job.history_move = history_move
        self.job.progress.connect(self._message)
        self.job.finished.connect(self._finished)
        self._state()
        self.job.start()

    def cancel(self):
        if self.live_pending or (self.job and self.job.action in ('draft','live')):
            self.polish.revert()
            self._live_stop()
        self.timer.stop()
        self.pending = False
        if self.job:
            self.job.requestInterruption()
            self._message('현재 처리가 끝나면 취소합니다.')
        else:
            self._message('미리보기 갱신을 취소했습니다.')
        self._state()

    def _finished(self):
        worker,self.job = self.job,None
        worker.wait()
        worker.deleteLater()
        if self.closing:
            self.close()
            return
        if self.pending:
            if not self.timer.isActive():
                self._process()
            return
        if worker.action in ('draft','live') and self._live_finished(worker):
            return
        if worker.action in ('restore','polish') and (worker.error or worker.cancelled):
            self._controls()
            self.set_view(self.view)
        if worker.cancelled:
            self._message('작업을 취소했습니다.')
        elif worker.error:
            if worker.action=='photometry' and not self.photo.history_warning and self.plan.spcc is None:
                self.photo.calibration.setText('현재 보정을 유지합니다. 색 보정 탭에서 자동·수동 조절이 가능합니다.')
                self.photo.calibration.setToolTip(worker.error)
            self._message('작업 실패  ·  '+worker.error,True)
        elif worker.action == 'save_wcs':
            self.saved = worker.result
            self._message('좌표만 저장 완료  ·  solved.fits  ·  색 보정과 밝기 변환 제외  ·  '+str(self.saved))
        elif worker.action == 'save':
            self.saved = worker.result
            self._message('저장 완료  ·  포토샵용 final_16bit.tif  ·  '+str(self.saved))
        elif worker.action == 'detail':
            if self.tabs.currentIndex()==(4 if worker.finish_detail else 3):
                self.detail_pair,self.detail_center = worker.detail,worker.center
                self.set_view(self.view)
                self.canvas.actual_size()
                # A crop at a corner is clamped to the image. Keep its selected
                # node on screen even when switching from a previously panned crop.
                x,y = _crop_position(worker.center,self.doc.image,worker.detail[0])
                self.canvas.centerOn(x,y)
                self._message('모서리 표시 안의 별을 ‘복원 전 보기’로 비교하세요. 휠을 돌려 확대할 수 있습니다.'
                              if self.canvas.example is not None else
                              '원본 픽셀 100%  ·  사진을 다시 두 번 클릭하면 전체 보기로 돌아갑니다.')
        else:
            if worker.action in ('file','background'):
                self.initial = worker.settings
                self.photo.set_history(worker.doc.meta.get('nonlinear_history'))
                if self.photo.loaded:
                    self.photo.load_profiles(worker.doc.meta.get('camera',''))
                if worker.doc.image.ndim == 2 and self.tabs.currentIndex() not in (2,3,4):
                    self.tabs.setCurrentIndex(1)
            if worker.history_move is not None:
                source,target = worker.history_move
                source.pop()
                target.append(self._snapshot())
                self.last_key = None
                self.saved = None
            elif worker.action=='photometry' or (worker.action in ('auto','restore','polish') and worker.settings != self.settings):
                self.history.append(self._snapshot())
                self.history = self.history[-100:]
                self.future.clear()
                self.last_key = None
                self.saved = None
            if worker.action in ('photometry','restore','polish'):
                self.view = 1
                self.views[1].setChecked(True)
            self.settings = worker.settings
            self.planned_roi = self.settings.roi
            self.doc,self.plan,self.preview = worker.doc,worker.plan,worker.result
            if worker.action=='polish':
                layer=self.polish.layer
                self.polish.sync(self.settings.polish)
                if layer and self.preview.starless is not None:
                    self.polish.layer=layer
                    self.polish.buttons[layer].setChecked(True)
            if self.detail_center is not None:
                self.detail_pair = worker.detail
                if worker.detail is None:
                    self.detail_center = None
            if worker.action=='restore':
                result = self.plan.restore.get('result')
                self.restore.sync(self.settings.restoration,result.info if result and self.settings.restoration else {})
            self.valid = True
            self._controls()
            self._present()
            warning = self.doc.provenance.get('ridge_warning')
            if worker.action=='polish':
                self._message('마무리 완료  ·  사진을 두 번 클릭해 원본 크기로 비교하세요. 다시 두 번 클릭하면 돌아갑니다.' if self.settings.polish
                              else '마무리 보정을 해제했습니다. 기존 색과 히스토그램은 유지됩니다.')
            elif worker.action=='restore':
                shape = self.restore.rounding()
                warning = self.restore.measured.get('warning') or shape.get('warning')
                if warning:
                    self._message(str(warning),True)
                elif self.settings.restoration is None:
                    self._message('복원을 해제했습니다. 색과 밝기 설정은 유지됩니다.')
                elif shape and not shape.get('count'):
                    self._message('원형 복원 보류  ·  안정적으로 복원할 수 있는 별을 찾지 못했습니다.')
                elif shape.get('example') is not None:
                    self._message('복원 완료  ·  ‘대표 별 1:1’을 누르고 ‘복원 전 보기’로 별 모양을 비교하세요.')
                else:
                    self._message('복원 완료  ·  사진을 두 번 클릭해 원본 픽셀로 전후를 비교하세요.')
            elif worker.action=='photometry':
                reasons = [self.plan.info.get(k) for k in ('wcs_warning','spcc_warning')]
                reason = '  ·  '.join(dict.fromkeys(str(r) for r in reasons if r))
                if reason:
                    self._message('좌표 확인 완료  ·  '+str(reason),True)
                elif worker.request['calibrate'] and self.plan.spcc is not None:
                    self._message('SPCC 적용 완료  ·  별 표시로 대조 위치를 확인하고 색 보정 탭에서 배율을 미세 조정하세요.')
                else:
                    self._message('좌표 확인 완료  ·  ‘좌표만 저장’을 누르면 색과 밝기를 바꾸지 않고 solved.fits를 만듭니다.')
            elif self.photo.history_warning and worker.action in ('file','background'):
                self._message(self.photo.history_warning,True)
            elif warning:
                self._message(str(warning),True)
            elif worker.screen:
                self._message('화면 미리보기 전용  ·  ‘화면 밝기 복사’를 누르면 이 밝기를 저장할 히스토그램에 적용합니다.')
            elif 'display_bounds' in self.doc.provenance and worker.action=='file':
                self._message('기존 선형 보정과 히스토그램을 이어받았습니다. 마무리 탭에서 권장값을 적용할 수 있습니다.')
            elif self.doc.provenance.get('stage')=='calibrated' and worker.action=='file':
                self._message('이미 색 보정된 파일입니다. 중복 적용을 막기 위해 별 색 균형과 배경색 중화를 껐습니다.')
            else:
                self._message('포토샵용 16비트 TIFF에는 히스토그램을 적용합니다. 선형 색 보정본과 편집 설정도 함께 저장합니다.')
        self._state()
        if worker.action in ('preview','detail') and self.polish.dirty:
            self._live_changed()

    def closeEvent(self,event):
        self.closing = True
        self._live_stop()
        self.timer.stop()
        self.pending = False
        if self.job is not None:
            self.job.requestInterruption()
            self.centralWidget().setEnabled(False)
            self._message('처리를 안전하게 중단한 후 닫습니다.')
            event.ignore()
        else:
            self.doc = self.plan = self.preview = None
            self.detail_pair = None
            self.canvas.item.setPixmap(QPixmap())
            event.accept()
