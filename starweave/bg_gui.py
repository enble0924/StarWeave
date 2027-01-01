"""Interactive background extraction with a shared linear source and a preview cache."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QStandardPaths, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen,
    QPixmap, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QProgressBar,
    QScrollArea, QSizePolicy, QSlider, QStackedWidget, QVBoxLayout, QWidget,
)

from . import background as bg, background_io as io
from .display import downsample, limits, preview8
from .gui import (
    STYLE, VERSION, Check, Choice, Viewer, _app_icon, _box, _button, _graphic, _initialize_fonts,
    _label, _row, _rule,
)

EXTENSIONS = ('.fit', '.fits', '.fts', '.tif', '.tiff')
MODES = ('auto', 'sky', 'landscape', 'inverted')
TOOLS = ('pan', 'include', 'exclude', 'ridge', 'remove')
TOOL_HINTS = (
    '휠로 확대하고 드래그로 이동하세요. 밝기 기준을 선택해 원본과 보정본을 같은 조건에서 비교할 수 있습니다.',
    '빈 하늘을 클릭해 샘플을 한 점 추가하세요. 자동점과 추가점 모두 오른쪽 클릭으로 한 점씩 지울 수 있습니다.',
    '빨간 원 안의 자동 샘플과 주변 하늘을 배경 계산에서 제외합니다. 원의 중심을 오른쪽 클릭하면 해제됩니다.',
    '하늘과 지면 사이를 따라 두 점 이상 찍으세요. 오른쪽 클릭으로 가까운 능선점을 지웁니다.',
    '자동점 또는 추가점을 클릭해 한 점만 지우세요. Ctrl+Z로 되돌릴 수 있습니다.',
)
EXTRA_STYLE = """
QSlider::groove:horizontal {height:4px; border-radius:2px; background:#34445e;}
QSlider::sub-page:horizontal {background:#55c6b2; border-radius:2px;}
QSlider::handle:horizontal {width:14px; margin:-5px 0; border-radius:7px; background:#92efda;}
QSlider::handle:horizontal:disabled {background:#71829e;}
QSlider::sub-page:horizontal:disabled {background:#43546e;}
QLabel#value {font-size:13px; color:#9aecda; font-weight:600;}
QLabel#legend {font-size:12px; color:#a4b8d4;}
"""


@dataclass
class Source:
    image: np.ndarray
    meta: object
    small: np.ndarray
    foreground: np.ndarray | None = None


@dataclass
class Preview:
    settings: bg.Settings
    model: object
    corrected: np.ndarray
    sky: np.ndarray
    levels: tuple
    before_levels: tuple
    brightness: int
    exposure: float
    frames: list


def _rgb_frame(rgb):
    """Detach from numpy before crossing the worker boundary."""
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
    hist = np.array([np.bincount(channel.ravel(), minlength=256)
                     for channel in np.moveaxis(rgb, 2, 0)])
    return image, hist


def _fit_key(settings):
    return (settings.mode, settings.include, settings.exclude, settings.ridge, settings.diffuse,
            settings.radial, settings.auto_samples, settings.removed)


class Worker(QThread):
    progress = Signal(str)

    def __init__(self, action, source, previous, settings, brightness, exposure, path=None):
        super().__init__()
        self.action = action
        self.source = source
        self.previous = previous
        self.settings = settings
        self.brightness = brightness
        self.exposure = exposure
        self.path = path
        self.result = None
        self.fallback = None
        self.cancelled = False
        self.discard = False
        self.error = ''

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            if self.action == 'save':
                prev = self.previous
                self.progress.emit('원본 해상도로 보정하고 새 폴더에 저장 중…')
                self.result = io.save_result(self.path, self.source.image, self.source.meta,
                                             prev.model, prev.settings, prev.levels,
                                             exposure=prev.exposure, check=self.check,
                                             before_lv=prev.before_levels)
                return
            if self.action == 'load':
                self.progress.emit('선형 사진을 읽는 중…')
                image, meta = io.load_image(self.path, check=self.check)
                self.check()
                self.source = Source(image, meta, downsample(image, 1500),
                                     io.load_foreground(meta, self.check))
            self.result = self._preview()
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            # A failed first fit still needs a view for manual samples or ridge points.
            if self.source is not None and self.previous is None and not self.isInterruptionRequested():
                try:
                    self.fallback = _rgb_frame(preview8(self.source.small))
                except (ValueError, MemoryError):
                    pass

    def _preview(self):
        s, prev, small = self.settings, self.previous, self.source.small
        self.check()
        if prev is None or _fit_key(prev.settings) != _fit_key(s):
            self.progress.emit('하늘을 분석하고 배경 샘플을 선택하는 중…')
            fit_settings = s
            line = self.source.meta.get('stack_ridge')
            if s.mode in ('auto','landscape') and not s.ridge and line is not None:
                h,w = self.source.image.shape[:2]
                anchors = tuple((x/(w-1), y/(h-1)) for x,y in enumerate(line))
                fit_settings = replace(s,ridge=anchors)
            if self.source.foreground is not None and s.mode != 'sky':
                model = bg.fit(self.source.image, fit_settings, check=self.check,
                               foreground=self.source.foreground)
            else:
                model = bg.fit(self.source.image, fit_settings, check=self.check)
            if fit_settings is not s:
                model.info.update(manual_ridge=False, ridge_source='stack')
        else:
            model = prev.model
        self.check()
        self.progress.emit('미리보기와 히스토그램을 계산하는 중…')
        reuse_model = prev is not None and model is prev.model
        # The low-altitude field is already fitted. Changing its contribution
        # affects both displayed images, not the original model or samples.
        reuse_sky = reuse_model and s.low_glow == prev.settings.low_glow
        if reuse_sky and (s.strength, s.color) == (prev.settings.strength, prev.settings.color):
            corrected = prev.corrected
        else:
            corrected = bg.render(small, model, s, check=self.check)
        self.check()
        sky = prev.sky if reuse_sky else bg.render(small, model, s, check=self.check, kind='model')
        # 0 independent, 1 corrected levels on both, 2 source levels on both.
        if self.brightness != 1:
            before = (prev.before_levels if reuse_model and prev.brightness != 1
                      else bg.levels(small, model))
        if self.brightness != 2:
            levels = (prev.levels if reuse_model and prev.brightness != 2 and corrected is prev.corrected
                      else bg.levels(corrected, model))
        if self.brightness == 1:
            before = levels
        elif self.brightness == 2:
            levels = before
        frames = []
        for i, (pixels, lv) in enumerate(((small, before), (corrected, levels))):
            self.check()
            if (reuse_model and self.exposure == prev.exposure and lv is (prev.before_levels, prev.levels)[i]
                    and pixels is (small, prev.corrected)[i]):
                frames.append(prev.frames[i])
            else:
                frames.append(_rgb_frame(bg.presentation(pixels, model, lv, exposure=self.exposure, bits=8)))
        self.check()
        if reuse_sky:
            frames.append(prev.frames[2])
        else:
            frames.append(_rgb_frame(bg.stretch(sky, limits(sky), exposure=0., bits=8)))
        self.check()
        # Keep a readable reference below the sampling overlay even when the
        # linked corrected stretch would clip the source.
        if self.brightness != 1:
            frames.append(frames[0])
        elif reuse_model and prev.exposure == self.exposure:
            frames.append(prev.frames[3])
        else:
            frames.append(_rgb_frame(bg.presentation(small, model, bg.levels(small, model),
                                                     exposure=self.exposure, bits=8)))
        return Preview(s, model, corrected, sky, levels, before, self.brightness, self.exposure, frames)


class Histogram(QWidget):
    """Linked RGB histogram of displayed pixels, with a square-root count scale."""
    def __init__(self):
        super().__init__()
        self.values = None
        self.setFixedHeight(86)
        self.setToolTip('현재 화면 전체의 밝기 분포입니다. 가로축은 0~255, 세로축은 픽셀 수의 제곱근입니다.')

    def set_values(self, hist):
        self.values = hist
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#0a1321'))
        p.drawRoundedRect(rect, 5, 5)
        p.setPen(QPen(QColor('#233149'), 1))
        width, height = self.width()-4, self.height()-8
        p.translate(2, 3)
        for i in range(1, 4):
            p.drawLine(QPointF(i*width/4, 0), QPointF(i*width/4, height))
            p.drawLine(QPointF(0, i*height/4), QPointF(width, i*height/4))
        if self.values is None:
            p.setPen(QColor('#8193af'))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, '사진을 열면 분포가 표시됩니다.')
        else:
            curves = np.sqrt(self.values)
            peak = max(1., float(curves[:, 1:-1].max()))
            for line, color in zip(curves, ('#ff807f', '#62dfab', '#73adff')):
                path = QPainterPath(QPointF(0, height))
                for x, count in enumerate(line):
                    path.lineTo(x*width/255, height*(1-min(1., count/peak)))
                path.lineTo(width, height)
                shade = QColor(color)
                shade.setAlpha(36)
                p.fillPath(path, shade)
                p.setPen(QPen(QColor(color), 1.1))
                p.drawPath(path)
        p.end()


class Slider(QSlider):
    def wheelEvent(self, event):
        event.ignore()


class Canvas(Viewer):
    point = Signal(float, float, bool)

    def __init__(self):
        super().__init__()
        self.tool = 'pan'
        self.model = None
        self.overlay = False
        self.marks = []
        self.automatic = np.empty((0, 2))
        self.rejected = set()
        self.hover = None
        self.setMouseTracking(True)
        self.full_height = 1

    def set_tool(self, tool):
        self.tool = tool
        self.hover = None
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor if tool == 'pan'
                                  else Qt.CursorShape.CrossCursor)
        self.viewport().update()

    def mousePressEvent(self, event):
        delete = self.overlay and event.button() == Qt.MouseButton.RightButton
        if delete or (self.tool != 'pan' and event.button() == Qt.MouseButton.LeftButton):
            pt = self.mapToScene(event.position().toPoint())
            rect = self.item.boundingRect()
            if rect.contains(pt) and rect.width() and rect.height():
                self.point.emit(pt.x()/rect.width(), pt.y()/rect.height(), delete)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if self.overlay and self.tool in ('include', 'remove'):
            rect = self.item.boundingRect()
            pt = self.mapToScene(event.position().toPoint())
            target = (self.nearest(pt.x()/rect.width(), pt.y()/rect.height(), ('auto', 'include'))
                      if rect.contains(pt) and not rect.isEmpty() else None)
            if self.hover != target:
                self.hover = target
                self.viewport().update()

    def leaveEvent(self, event):
        self.hover = None
        self.viewport().update()
        super().leaveEvent(event)

    def nearest(self, x, y, kinds, radius=7):
        """Hit-test visible points in screen pixels, respecting zoom and aspect."""
        rect = self.item.boundingRect()
        scale = self.transform()
        units = np.array([rect.width()*scale.m11(), rect.height()*scale.m22()])
        best, hit = radius**2, None
        if 'auto' in kinds and len(self.automatic):
            distances = np.sum(((self.automatic-(x, y))*units)**2, axis=1)
            i = int(np.argmin(distances))
            if distances[i] <= best:
                best, hit = distances[i], ('auto', *self.automatic[i])
        for mark in self.marks:
            if mark[0] in kinds:
                d = ((mark[1]-x)*units[0])**2 + ((mark[2]-y)*units[1])**2
                if d <= best:
                    best, hit = d, mark
        return hit

    def drawForeground(self, p, rect):
        if not self.overlay or self.item.pixmap().isNull():
            return
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.item.boundingRect().width(), self.item.boundingRect().height()
        scale = max(.001, self.transform().m11())
        r = 4/scale
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.model is not None:
            p.setPen(QPen(QColor('#71fbe2'), 1.25/scale))
            for x, y in self.automatic:
                p.drawEllipse(QPointF(x*w, y*h), r*.8, r*.8)
            ridge = self.model.ridge
            if ridge is not None:
                step = max(1, len(ridge)//2000)
                line = QPolygonF([QPointF(i*w/len(ridge), ridge[i]*h/self.full_height)
                                  for i in range(0, len(ridge), step)])
                p.setPen(QPen(QColor('#ffd885'), 1.5/scale))
                p.drawPolyline(line)
        manual = sorted((x, y) for tool, x, y in self.marks if tool == 'ridge')
        if manual:
            p.setPen(QPen(QColor('#ffcf76'), 2/scale, Qt.PenStyle.DashLine))
            p.drawPolyline(QPolygonF([QPointF(x*w, y*h) for x, y in manual]))
        for tool, x, y in self.marks:
            if tool == 'remove':
                continue
            rejected = tool == 'include' and (x, y) in self.rejected
            x, y = x*w, y*h
            color = {'include': '#89cbff', 'exclude': '#ff827e', 'ridge': '#ffcf76'}[tool]
            if tool == 'exclude':
                p.setPen(QPen(QColor(color), 1/scale, Qt.PenStyle.DashLine))
                p.setBrush(QColor(255, 85, 80, 28))
                p.drawEllipse(QPointF(x,y), w*.045, h*.045)
            p.setPen(QPen(QColor('#0c111c'), 1.2/scale))
            p.setBrush(QColor('#ffad73' if rejected else color))
            p.drawEllipse(QPointF(x,y), 1.45*r, 1.45*r)
            if tool == 'exclude' or rejected:
                p.drawLine(QPointF(x-r*.6,y-r*.6), QPointF(x+r*.6,y+r*.6))
                p.drawLine(QPointF(x-r*.6,y+r*.6), QPointF(x+r*.6,y-r*.6))
            elif tool == 'include':
                p.drawLine(QPointF(x-r*.7,y), QPointF(x+r*.7,y))
                p.drawLine(QPointF(x,y-r*.7), QPointF(x,y+r*.7))
        if self.hover is not None:
            _, x, y = self.hover
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor('#ff827e' if self.tool == 'remove' else '#ffffff'), 1.5/scale))
            p.drawEllipse(QPointF(x*w, y*h), r*2, r*2)
        p.restore()


class BackgroundWindow(QMainWindow):
    def __init__(self, parent=None, stack_path=None):
        super().__init__(parent)
        _initialize_fonts(self)
        self.setWindowTitle(f'StarWeave {VERSION}  ·  배경 추출')
        self.setWindowIcon(_app_icon())
        self.setStyleSheet(STYLE + EXTRA_STYLE)
        self.setMinimumSize(980, 620)
        screen = self.screen().availableGeometry()
        self.resize(min(1360, screen.width()-32), min(870, screen.height()-48))
        self.stack_path = stack_path
        self.develop_window = None
        self.path = self.source = self.preview = self.fallback = None
        self.saved = self.job = None
        self.auto_samples = None
        self.edit_history = []
        self.view = 1
        self.pending = self.closing = self.valid = self.resetting = False
        self.timer = QTimer(self, singleShot=True, interval=180)
        self.timer.timeout.connect(self._update)
        self.setAcceptDrops(True)
        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 10, 16, 11)
        outer.setSpacing(10)
        symbol = QLabel()
        symbol.setPixmap(_graphic())
        self.filename = _label('새 작업')
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.open_button = _button('파일 열기', self.choose, tip='선형 TIFF 또는 FITS 열기  Ctrl+O')
        self.from_stack = _button('현재 스택 열기', lambda: self.load_file(self.stack_path))
        self.from_stack.setVisible(bool(stack_path))
        self.reset_button = _button('초기화', self.reset, 'quiet', '모든 수동점과 보정 및 보기 설정을 초기화합니다.')
        header = _row(symbol, _label('StarWeave', 'brand'), _label('배경 추출', 'badge'),
                      self.filename, self.reset_button, self.from_stack, self.open_button, gap=10)
        header.setStretch(3, 1)
        outer.addLayout(header)
        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        workspace.addWidget(self._build_viewer(), 1)
        workspace.addWidget(self._build_settings())
        outer.addLayout(workspace, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        outer.addWidget(self.progress)
        self.status = _label('보정 전 선형 TIFF 또는 FITS를 열면 하늘의 밝기와 색 변화를 자동으로 분석합니다.', 'status')
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.status.setMinimumHeight(30)
        self.open_output = _button('결과 폴더 열기', self.open_saved)
        self.cancel_button = _button('작업 취소', self.cancel, 'stop')
        self.develop_button = _button('색 보정 · 측광 · 복원  →', self.open_develop,
                                      tip='중간 저장 없이 원본 해상도의 선형 보정 결과를 이어서 편집합니다.')
        footer = _row(self.status, self.open_output, self.cancel_button, self.develop_button)
        footer.setStretch(0, 1)
        outer.addLayout(footer)
        QShortcut(QKeySequence.StandardKey.Open, self, activated=self.choose)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.undo)
        QShortcut(QKeySequence.StandardKey.Save, self, activated=self.save)
        self._sync()

    @property
    def busy(self):
        return self.job is not None or self.pending

    def _build_viewer(self):
        panel, box = _box(padding=10, gap=7)
        self.views = []
        self.view_group = QButtonGroup(self)
        for i, title in enumerate(('원본', '보정본', '배경 모델', '샘플')):
            b = _button(title, lambda checked, idx=i: self.set_view(idx), 'segment')
            b.setCheckable(True)
            self.view_group.addButton(b)
            self.views.append(b)
        self.views[1].setChecked(True)
        self.canvas = Canvas()
        self.canvas.point.connect(self.mark)
        self.zoom = _label('—')
        self.zoom.setMinimumWidth(42)
        self.zoom.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.canvas.zoomChanged.connect(lambda scale: self.zoom.setText(f'{scale*100:.0f}%'))
        self.minus = _button('−', lambda: self.canvas.zoom(.8), 'quiet')
        self.plus = _button('＋', lambda: self.canvas.zoom(1.25), 'quiet')
        self.fit_button = _button('화면 맞춤', self.canvas.fit, 'quiet')
        box.addLayout(_row(*self.views, None, self.minus, self.zoom, self.plus, self.fit_button, gap=3))
        self.scene_stack = QStackedWidget()
        empty, center = _box('previewArea', 12, 9)
        center.addStretch()
        symbol = QLabel()
        symbol.setPixmap(_graphic(True))
        center.addWidget(symbol, 0, Qt.AlignmentFlag.AlignHCenter)
        center.addWidget(_label('스택한 사진을 여기에 놓으세요', 'hero'), 0, Qt.AlignmentFlag.AlignHCenter)
        center.addWidget(_label('선형 TIFF · FITS 한 장을 선택하면 자동으로 배경을 추출합니다.'), 0, Qt.AlignmentFlag.AlignHCenter)
        center.addSpacing(4)
        self.empty_open = _button('사진 선택', self.choose, 'primary')
        center.addWidget(self.empty_open, 0, Qt.AlignmentFlag.AlignHCenter)
        center.addStretch()
        self.scene_stack.addWidget(empty)
        self.scene_stack.addWidget(self.canvas)
        box.addWidget(self.scene_stack, 1)
        self.summary = _label('원본은 그대로 유지됩니다. 보정 결과는 새 폴더에 저장됩니다.')
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.summary)
        box.addWidget(_rule())
        self.tools = []
        self.tool_group = QButtonGroup(self)
        for i, title in enumerate(('이동', '샘플 추가', '영역 제외', '능선 지정', '한 점 삭제')):
            button = _button(title, lambda checked, idx=i: self.set_tool(idx), 'segment', TOOL_HINTS[i])
            button.setCheckable(True)
            self.tools.append(button)
            self.tool_group.addButton(button)
        self.tools[0].setChecked(True)
        self.undo_button = _button('실행 취소', self.undo, 'quiet', '마지막 편집을 되돌립니다  Ctrl+Z')
        self.clear_button = _button('편집 초기화', self.clear_points, 'quiet', '수동점과 능선 편집을 지우고 자동 샘플로 돌아갑니다.')
        order = ('pan', 'include', 'remove', 'exclude', 'ridge')
        box.addLayout(_row(*(self.tools[TOOLS.index(tool)] for tool in order), None,
                           self.undo_button, self.clear_button, gap=3))
        self.hint = _label(TOOL_HINTS[0], 'legend')
        self.hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.hint)
        return panel

    def _slider(self, box, text, lo, hi, initial, formatter):
        slider = Slider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(initial)
        slider.setAccessibleName(text)
        label = _label(formatter(initial), 'value')
        slider.valueChanged.connect(lambda value: label.setText(formatter(value)))
        slider.valueChanged.connect(self._queue)
        box.addLayout(_row(_label(text, 'section'), None, label))
        box.addWidget(slider)
        return slider

    def _build_settings(self):
        sidebar, outer = _box(padding=10, gap=8)
        sidebar.setFixedWidth(309)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.settings, box = _box('settings', 4, 5)
        scroll.setWidget(self.settings)
        outer.addWidget(scroll, 1)
        box.addWidget(_label('배경 추출', 'heading'))
        self.mode = Choice()
        self.mode.addItems(['자동 판별', '하늘 전용', '풍경  ·  하단 지면', '풍경  ·  상단 지면'])
        self.mode.setAccessibleName('사진 유형')
        self.mode.currentIndexChanged.connect(self._mode_changed)
        box.addWidget(self.mode)
        box.addWidget(_label('능선이 있는 사진은 지면을 보호합니다.', 'muted', True))
        self.diffuse = Check('넓은 성운 보호')
        self.diffuse.setToolTip('밝기가 한 방향으로 변하는 단순한 배경만 제거합니다. 넓은 성운이 배경 모델에 보일 때 켜세요. 복잡한 광해는 남을 수 있습니다.')
        self.diffuse.toggled.connect(self._queue)
        self.radial = Check('원형 편차 완화')
        self.radial.setToolTip('렌즈 중심을 기준으로 반복되는 고리 모양의 밝기와 색 차이를 줄입니다. 중앙의 둥근 성운이나 은하도 약해질 수 있으니 배경 모델을 확인하세요.')
        self.radial.toggled.connect(self._queue)
        self.diffuse.toggled.connect(self.radial.setDisabled)
        box.addLayout(_row(self.diffuse, self.radial, gap=3))
        self.strength = self._slider(box, '광해 제거 강도', 0, 100, 100, lambda v: f'{v}%')
        self.color = self._slider(box, '광해 색상 제거', 0, 100, 100, lambda v: f'{v}%')
        self.color.setToolTip('색 얼룩이 줄어드는 정도를 조절합니다. 천체 색이 약해지면 값을 낮춰 보세요.')
        self.glow_controls, glow_box = _box('settings', 0, 4)
        self.low_glow = self._slider(glow_box, '저고도 얼룩 완화', 0, 100, 100, lambda v: f'{v}%')
        glow_hint = ('능선 위 하늘에 넓게 퍼진 광해를 더 줄입니다. 은하수나 구름의 무늬가 약해지면 '
                     '값을 낮춰 보세요. 0%에서는 기본 배경 추출만 적용합니다.')
        self.glow_controls.setToolTip(glow_hint)
        self.low_glow.setToolTip(glow_hint)
        box.addWidget(self.glow_controls)
        box.addWidget(_rule())
        self.hist_label = _label('화면 히스토그램', 'heading')
        box.addWidget(self.hist_label)
        self.hist = Histogram()
        box.addWidget(self.hist)
        self.brightness = Choice()
        self.brightness.setAccessibleName('밝기 기준')
        self.brightness.addItems(['각각 자동 밝기', '보정본 밝기로 비교', '원본 밝기로 비교'])
        self.brightness.setToolTip('각각 자동 밝기는 두 사진을 따로 최적화합니다. 원본과 보정본의 밝기 차이를 보려면 같은 기준을 선택하세요.')
        self.brightness.currentIndexChanged.connect(self._queue)
        box.addWidget(self.brightness)
        self.exposure = self._slider(box, '화면 노출', -30, 30, 0, lambda v: f'{v/10:+.1f} EV')
        box.addWidget(_label('보기용 TIFF와 비교 PNG에만 이 밝기를 적용합니다. 선형 파일의 밝기는 유지됩니다.', 'muted', True))
        box.addWidget(_rule())
        self.destination = QLineEdit()
        self.destination.setAccessibleName('결과 저장 위치')
        root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        self.destination.setText(str((Path(root) if root else Path.home())/'StarWeave'))
        self.destination.setToolTip(self.destination.text())
        self.destination.textChanged.connect(self.destination.setToolTip)
        self.browse = _button('변경', self.choose_output)
        box.addWidget(_label('결과 저장 위치', 'section'))
        box.addLayout(_row(self.destination, self.browse))
        self.save_hint = _label('선형 FITS·16비트 TIFF와 포토샵용 보기 TIFF를 원본 해상도로 새 폴더에 저장합니다.', 'muted', True)
        box.addWidget(self.save_hint)
        box.addStretch()
        self.apply_button = _button('미리보기 다시 계산', self._queue)
        self.save_button = _button('보정 결과 저장', self.save, 'primary')
        outer.addWidget(self.apply_button)
        outer.addWidget(self.save_button)
        return sidebar

    def _message(self, text, error=False):
        self.status.setText(text)
        self.status.setToolTip(text)
        self.status.setStyleSheet('color:#ffb09e' if error else '')

    def _sync(self):
        blocked = self.job is not None and self.job.action != 'preview'
        loaded = self.source is not None
        for b in (self.empty_open, self.open_button, self.from_stack):
            b.setEnabled(not self.busy)
        self.reset_button.setEnabled(loaded and not blocked)
        self.settings.setEnabled(not blocked)
        for control in (self.mode, self.diffuse, self.strength, self.color, self.brightness, self.exposure):
            control.setEnabled(loaded)
        self.radial.setEnabled(loaded and not self.diffuse.isChecked())
        has_land = (self.preview is not None and self.preview.model.ridge is not None
                    and MODES[self.mode.currentIndex()] != 'sky' and not self.diffuse.isChecked())
        self.glow_controls.setVisible(has_land)
        self.low_glow.setEnabled(has_land and not self._incomplete())
        if loaded and self.source.image.ndim == 2:
            self.color.setEnabled(False)
        self.save_button.setEnabled(self.valid and not self.busy)
        self.develop_button.setEnabled(self.valid and not self.busy)
        self.apply_button.setVisible(loaded and not self.valid and not self.busy)
        self.apply_button.setEnabled(not self._incomplete())
        self.open_output.setVisible(self.saved is not None)
        self.cancel_button.setVisible(self.busy)
        self.cancel_button.setEnabled(self.pending or self.job is None or not self.job.isInterruptionRequested())
        self.progress.setVisible(blocked)
        for i, button in enumerate(self.views):
            button.setEnabled(self.preview is not None or (i in (0, 3) and self.fallback is not None))
        for button in (self.plus, self.minus, self.fit_button, *self.tools):
            button.setEnabled(loaded and not blocked and (self.preview is not None or self.fallback is not None))
        self.undo_button.setEnabled(bool(self.edit_history) and not blocked)
        self.clear_button.setEnabled((bool(self.canvas.marks) or self.auto_samples is not None) and not blocked)

    def choose(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, '선형 사진 열기', '', '선형 사진 (*.tif *.tiff *.fit *.fits *.fts)')
        if path:
            self.load_file(path)

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, '새 결과 폴더를 만들 위치', self.destination.text())
        if path:
            self.destination.setText(path)

    def open_saved(self):
        if self.saved and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved))):
            self._message('결과 폴더를 열 수 없습니다. ' + str(self.saved), True)

    def open_develop(self):
        if not self.valid or self.busy or self.closing:
            return
        if self.develop_window is not None:
            self.develop_window.raise_()
            self.develop_window.activateWindow()
            return
        from .develop_gui import DevelopWindow
        dialog = DevelopWindow(self)
        self.develop_window = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.destination.setText(self.destination.text())
        dialog.destroyed.connect(self._develop_closed)
        dialog.show()
        dialog.load_background(self.source.image, self.source.meta, self.preview.model,
                               self.preview.settings)

    def _develop_closed(self):
        self.develop_window = None
        if self.closing:
            QTimer.singleShot(0, self.close)

    def dragEnterEvent(self, event):
        if not self.busy and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.busy:
            return
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            self.load_file(urls[0].toLocalFile())
        else:
            self._message('선형 TIFF 또는 FITS 한 장만 놓으세요.', True)
        event.acceptProposedAction()

    def _defaults(self):
        self.resetting = True
        self.mode.setCurrentIndex(0)
        self.diffuse.setChecked(False)
        self.radial.setChecked(False)
        self.strength.setValue(100)
        self.color.setValue(100)
        self.low_glow.setValue(100)
        self.exposure.setValue(0)
        self.brightness.setCurrentIndex(0)
        self.canvas.marks.clear()
        self.canvas.automatic = np.empty((0, 2))
        self.auto_samples = None
        self.edit_history.clear()
        self.set_tool(0)
        self.resetting = False

    def load_file(self, path):
        if self.busy or self.closing or not path:
            return
        path = Path(path).expanduser().absolute()
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            self._message('열 수 있는 TIFF 또는 FITS를 선택하세요. ' + str(path), True)
            return
        self.path, self.source, self.preview, self.fallback = path, None, None, None
        self.saved = self.canvas.model = None
        self.valid = False
        self._defaults()
        self.filename.setText(path.name)
        self.filename.setToolTip(str(path))
        self.view = 1
        self.views[1].setChecked(True)
        self.canvas.item.setPixmap(QPixmap())
        self.canvas.fitted = True
        self.scene_stack.setCurrentIndex(0)
        self.hist.set_values(None)
        self.hist_label.setText('화면 히스토그램')
        self.summary.setText(path.name)
        self.zoom.setText('—')
        self._start('load', path)

    def reset(self):
        if self.source is None or not self.reset_button.isEnabled():
            return
        self._defaults()
        self.view = 1
        self.views[1].setChecked(True)
        self._queue()

    def set_view(self, idx):
        self.view = idx
        self.views[idx].setChecked(True)
        if idx != 3:
            self.set_tool(0)
        self._show()

    def set_tool(self, idx):
        self.canvas.set_tool(TOOLS[idx])
        self.tools[idx].setChecked(True)
        self.hint.setText(TOOL_HINTS[idx])
        self.hint.setToolTip(TOOL_HINTS[idx])
        if idx:
            self.set_view(3)

    def _show(self):
        if self.preview is None and self.fallback is None:
            return
        idx = self.view
        frame = self.preview.frames[idx] if self.preview else self.fallback
        image, hist = frame
        self.hist.set_values(hist)
        self.hist_label.setText(f'화면 히스토그램  ·  {self.views[idx].text()}')
        self.scene_stack.setCurrentIndex(1)
        self.canvas.overlay = self.view == 3
        if self.canvas.tool == 'pan':
            self.hint.setText('점을 오른쪽 클릭해 한 점만 지우세요. 휠 확대 · 드래그 이동 · Ctrl+Z 실행 취소'
                              if self.canvas.overlay else TOOL_HINTS[0])
            self.hint.setToolTip(self.hint.text())
        self.canvas.model = self.preview.model if self.preview else None
        self._refresh_points()
        h, w = self.source.image.shape[:2]
        self.canvas.full_height = h
        self.canvas.set_image(QPixmap.fromImage(image), preserve=True)
        if self.preview is None:
            self.summary.setText('원본 미리보기  ·  사진 유형을 바꾸거나 수동점을 추가한 뒤 다시 계산하세요.')
        else:
            model = self.preview.model
            mode = ('하늘 전용' if model.ridge is None else
                    '상단 지면 보호' if getattr(model, 'inverted', False) else '하단 지면 보호')
            if getattr(model,'info',{}).get('ridge_source')=='stack':
                mode = '스택 능선 보호'
            if getattr(model, 'foreground', None) is not None:
                mode += ' + 전경 보호'
            text = f'{w:,} × {h:,}  ·  {mode}  ·  배경 샘플 {len(model.samples)}개'
            if self.view == 3:
                text = f'{mode}  ·  샘플 {len(model.samples)}개  ·  민트 자동 / 파랑 추가 / 빨강 제외 / 노랑 능선'
                if self.canvas.rejected:
                    text += f'  ·  주황색 미사용 {len(self.canvas.rejected)}개'
            elif self.view == 2:
                text += '  ·  모델 전용 밝기'
            else:
                text += '  ·  ' + self.brightness.itemText(self.preview.brightness)
                if max(h, w) > 1500:
                    text += '  ·  축소 미리보기'
            self.summary.setText(text)
        self.summary.setToolTip(self.summary.text())
        self.canvas.viewport().update()

    def _points(self, tool):
        return tuple((x, y) for kind, x, y in self.canvas.marks if kind == tool)

    def _incomplete(self):
        return self.mode.currentIndex() in (2, 3) and len(self._points('ridge')) == 1

    def _settings(self):
        mode = MODES[self.mode.currentIndex()]
        return bg.Settings(mode=mode, strength=self.strength.value()/100, color=self.color.value()/100,
                           include=self._points('include'), exclude=self._points('exclude'),
                           auto_samples=self.auto_samples, removed=self._points('remove'),
                           ridge=tuple(sorted(self._points('ridge'))), diffuse=self.diffuse.isChecked(),
                           radial=self.radial.isChecked() and not self.diffuse.isChecked(),
                           low_glow=self.low_glow.value()/100)

    def _mode_changed(self, idx):
        if self.resetting:
            return
        self.auto_samples = None
        if idx < 2:
            self.canvas.marks[:] = [mark for mark in self.canvas.marks if mark[0] != 'ridge']
            if self.canvas.tool == 'ridge':
                self.set_tool(0)
        self._queue()

    def mark(self, x, y, remove=False):
        tool = self.canvas.tool
        if ((tool == 'pan' and not (self.canvas.overlay and remove)) or self.source is None
                or not self.tools[0].isEnabled()):
            return
        marks = self.canvas.marks
        if remove or tool == 'remove':
            kinds = (tool,) if tool in ('ridge', 'exclude') else ('auto', 'include')
            hit = self.canvas.nearest(x, y, kinds)
            if hit is None:
                self._message('지우려는 점의 중심을 클릭하세요. 휠로 확대하면 더 정확하게 선택할 수 있습니다.')
                return
            self._begin_edit(tool)
            if hit[0] == 'auto':
                marks.append(('remove', float(hit[1]), float(hit[2])))
            else:
                marks.remove(hit)
        else:
            if tool == 'include':
                if self.canvas.nearest(x, y, ('auto', 'include'), radius=3):
                    self._message('이미 있는 샘플입니다. 가까이에 추가하려면 화면을 확대하세요.')
                    return
                if not self._open_sky(x, y):
                    self._message('지면과 보호 영역을 피해 빈 하늘에 점을 추가하세요.')
                    return
            self._begin_edit(tool)
            if tool == 'ridge':
                if self.mode.currentIndex() < 2:
                    self.mode.setCurrentIndex(3 if getattr(self.canvas.model, 'inverted', False) else 2)
                marks[:] = [m for m in marks if m[0] != 'ridge' or abs(m[1]-x) > .001]
            marks.append((tool, x, y))
        self._queue()

    def _open_sky(self, x, y):
        model = self.canvas.model
        if model is None or self._geometry_changed():
            return True
        h, w = self.source.image.shape[:2]
        col, row = round(x*(w-1)), round(y*(h-1))
        if model.ridge is not None:
            if (model.ridge[col]-row)*(-1 if model.inverted else 1) <= 0:
                return False
        mask = getattr(model, 'foreground', None)
        return mask is None or not mask[row, col]

    def _geometry_changed(self):
        s = self._settings()
        return (self.preview is None or self.preview.settings.mode != s.mode
                or self.preview.settings.ridge != s.ridge)

    def _begin_edit(self, tool):
        self.edit_history.append((tuple(self.canvas.marks), self.auto_samples, self.mode.currentIndex()))
        if tool == 'ridge':
            self.auto_samples = None
        elif self.auto_samples is None and not self._geometry_changed():
            self.auto_samples = bg.freeze_samples(self.preview.model, self.preview.settings)

    def _refresh_points(self):
        """Render pending edits immediately, even while the worker refits."""
        self.canvas.hover = None
        self.canvas.rejected.clear()
        if self.preview is None:
            self.canvas.automatic = np.empty((0, 2))
            return
        previous = self.preview
        if self.valid and self._points('include'):
            active = set(map(tuple, previous.model.samples))
            self.canvas.rejected.update(p for p in self._points('include') if p not in active)
        if self.auto_samples is None:
            grid = bg.freeze_samples(previous.model, previous.settings)
        else:
            grid = self.auto_samples
        self.canvas.automatic = bg._filter_samples(np.asarray(grid, dtype=float).reshape(-1, 2), self._settings())

    def undo(self):
        if self.undo_button.isEnabled() and self.edit_history:
            marks, self.auto_samples, mode = self.edit_history.pop()
            self.resetting = True
            self.mode.setCurrentIndex(mode)
            self.resetting = False
            self.canvas.marks[:] = marks
            self._queue()

    def clear_points(self):
        self._begin_edit('reset')
        self.auto_samples = None
        self.canvas.marks.clear()
        self._queue()

    def _queue(self, *_):
        if self.resetting or self.closing or not self.source:
            return
        self.valid = False
        self.saved = None
        self._refresh_points()
        self.timer.stop()
        self.pending = not self._incomplete()
        if self.pending:
            self.timer.start()
            self._message('변경한 설정으로 미리보기를 갱신합니다.')
        else:
            self._message('능선에 한 점 더 찍으세요. 점을 두 개 이상 지정해야 계산할 수 있습니다.')
            if self.job:
                self.job.requestInterruption()
        self.canvas.viewport().update()
        self._sync()

    def _update(self):
        if self.job is None and self.pending and not self.closing:
            self.pending = False
            self._start('preview')

    def save(self):
        if self.busy or not self.valid:
            return
        text = self.destination.text().strip()
        if not text:
            self._message('결과를 저장할 폴더를 선택하세요.', True)
            return
        try:
            path = Path(text).expanduser().absolute()
        except (OSError, ValueError, RuntimeError) as exc:
            self._message(str(exc), True)
            return
        self._start('save', path)

    def _start(self, action, path=None):
        worker = Worker(action, self.source, self.preview, self._settings(),
                        self.brightness.currentIndex(), self.exposure.value()/10, path)
        self.job = worker
        worker.progress.connect(self._progress)
        worker.finished.connect(self._finished)
        self._sync()
        worker.start()

    def _progress(self, text):
        if self.job and not self.pending and not self.job.isInterruptionRequested():
            self._message(text)

    def cancel(self):
        self.timer.stop()
        self.pending = False
        if self.job:
            self.job.discard = self.job.action != 'save'
            self.job.requestInterruption()
            self._message('현재 단계를 마치고 작업을 중단합니다.')
        else:
            self._message('미리보기 갱신을 취소했습니다. 값을 변경하거나 다시 계산하세요.')
        self._sync()

    def _finished(self):
        worker, self.job = self.job, None
        # The finished signal can precede native thread-local cleanup on Windows.
        worker.wait()
        worker.deleteLater()
        if self.closing:
            self.close()
            return
        if self.pending:
            if not self.timer.isActive():
                self._update()
            return
        if self._incomplete():
            self._sync()
            return
        if worker.cancelled or worker.discard:
            if worker.action == 'load':
                self.summary.setText('사진을 다시 선택하면 배경을 자동으로 분석합니다.')
            self._message('작업을 취소했습니다.')
        elif worker.error:
            if worker.action == 'load' and worker.source is not None:
                self.source, self.fallback = worker.source, worker.fallback
                self.set_view(0)
            elif worker.action == 'load':
                self.summary.setText('선형 16비트 TIFF, 실수형 TIFF 또는 FITS를 선택하세요.')
            self._message('작업 실패  ·  ' + worker.error, True)
        elif worker.action == 'save':
            self.saved = worker.result
            self._message('저장 완료  ·  ' + str(self.saved))
        else:
            self.source, self.preview = worker.source, worker.result
            self.valid = True
            self.fallback = None
            self._show()
            self._message('배경 추출 완료  ·  원본과 보정본을 비교하고, 배경 모델에 천체가 과하게 포함되지 않았는지 확인하세요.')
            if self.canvas.rejected:
                self._message('주황색 × 표시는 유효한 하늘이 부족해 계산에서 빠진 추가점입니다. 지운 뒤 빈 하늘을 다시 클릭하세요.', True)
        self._sync()

    def closeEvent(self, event):
        self.closing = True
        self.timer.stop()
        self.pending = False
        if self.develop_window is not None:
            self.develop_window.close()
            event.ignore()
            return
        if self.job is not None:
            self.job.requestInterruption()
            self.centralWidget().setEnabled(False)
            self._message('작업 중단 후 창을 닫습니다.')
            event.ignore()
        else:
            self.source = self.preview = self.fallback = self.canvas.model = None
            self.canvas.item.setPixmap(QPixmap())
            event.accept()
