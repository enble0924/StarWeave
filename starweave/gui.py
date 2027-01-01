"""StarWeave desktop workspace. All image decoding and stacking run off the UI thread."""
from dataclasses import dataclass
from pathlib import Path
import json
import os
import sys

from PySide6.QtCore import (
    QPointF, QRectF, QStandardPaths, Qt, QThread, QTimer, QUrl, Signal,
)
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QFontDatabase, QIcon, QImage, QKeySequence, QPainter,
    QPainterPath, QPen, QPixmap, QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog,
    QFileDialog, QFrame, QGraphicsScene, QGraphicsView, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QMainWindow, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QTabBar, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import __version__
from .formats import SUPPORTED
from .pipeline import Cancelled, Options, stack


ROLES = ('lights', 'darks', 'flats', 'biases')
NAMES = ('라이트', '다크', '플랫', '바이어스')
VERSION = '.'.join(__version__.split('.')[:2])
GUIDES = (
    '같은 대상을 연속 촬영한 원본을 2장 이상 추가하세요.',
    '라이트와 노출·감도·온도가 같은 차광 사진을 추가하세요.',
    '같은 광학 구성으로 균일한 밝기의 면을 촬영한 사진을 추가하세요.',
    '같은 감도로 가장 짧게 노출한 차광 사진을 추가하세요.',
)
MODE_HINTS = (
    '능선이 보이면 기준 사진의 지면을 유지합니다.',
    '화면 전체를 별에 맞춰 정렬합니다. 심원천체에 적합합니다.',
    '하늘은 별에 맞춰 합치고 지면은 기준 사진에서 가져옵니다.',
)
METHOD_HINTS = (
    '품질 가중 평균  ·  5장부터 이상값도 제외',
    '모든 사진에 같은 가중치를 주어 평균합니다.',
    '가운데 값을 골라 일시적인 밝은 흔적을 줄입니다.',
    '다른 사진과 크게 다른 픽셀을 제외합니다. 정렬에 성공한 사진이 3장 이상 필요합니다.',
)

STYLE = """
QWidget { color:#dee6f3; font-size:13px; }
QMainWindow, QWidget#root, QDialog { background:#0c111c; }
QFrame#panel, QWidget#settings, QScrollArea, QScrollArea > QWidget > QWidget {
    background:#141c2c; border:none; }
QFrame#panel { border:1px solid #273248; border-radius:10px; }
QWidget#previewArea { background:#090f1b; border-radius:7px; }
QLabel { background:transparent; border:none; }
QLabel#brand { color:#f4f8ff; font-family:'Segoe UI'; font-weight:700; font-size:23px; }
QLabel#tag { color:#94a8c7; font-size:12px; }
QLabel#muted { color:#9baecb; font-size:12px; }
QLabel#heading { color:#f2f5fb; font-size:15px; font-weight:700; }
QLabel#hero { font-size:19px; font-weight:700; color:#ebf2ff; }
QLabel#section { color:#afbdd4; font-size:12px; font-weight:600; }
QLabel#status { color:#c8d7ef; font-size:13px; }
QLabel#badge { color:#a1ece1; background:#163336; padding:4px 10px; border-radius:11px; font-size:12px; }
QFrame#rule { background:#29354c; border:0; max-height:1px; min-height:1px; }
QPushButton { background:#202d43; border:1px solid #33415a; border-radius:6px;
    color:#dbe7f9; padding:5px 10px; min-height:18px; font-weight:600; }
QPushButton:hover { background:#2b3e59; border-color:#526889; }
QPushButton:pressed { background:#1b263c; }
QPushButton#primary { background:#76e3cd; border:1px solid #76e3cd; color:#082b2b;
    font-size:14px; font-weight:700; padding:7px 15px; }
QPushButton#primary:hover { background:#9aeddd; border-color:#9aeddd; }
QPushButton#primary:pressed { background:#5ac9b3; }
QPushButton#stop { color:#ffc1bb; background:#492933; border-color:#864252; }
QPushButton#quiet, QPushButton#segment { background:transparent; border:1px solid transparent; color:#a9bbd5; padding:4px 8px; }
QPushButton#quiet:hover, QPushButton#segment:hover { background:#26364d; color:#eef3fc; }
QPushButton#segment:checked { background:#243e50; color:#95ebdc; border-color:#345367; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#quiet:disabled, QPushButton#segment:disabled {
    background:#192335; border-color:#223047; color:#71829e; }
QPushButton:focus, QComboBox:focus, QLineEdit:focus { border:1px solid #76e3cd; }
QLineEdit, QComboBox, QPlainTextEdit { background:#0e1625; border:1px solid #334159; border-radius:5px;
    color:#e3ebf6; padding:5px 8px; min-height:20px; selection-background-color:#375a78; }
QComboBox { padding-right:20px; }
QComboBox::drop-down { border:0; width:20px; }
QComboBox::down-arrow { image:none; }
QComboBox QAbstractItemView { background:#1a2639; color:#e3ebf6; selection-color:#f3f7ff; selection-background-color:#324861; outline:none; }
QComboBox:disabled, QLineEdit:disabled, QCheckBox:disabled { color:#7586a1; }
QCheckBox { spacing:8px; background:transparent; }
QCheckBox::indicator { width:15px; height:15px; background:#0e1625; border:1px solid #5c7292; border-radius:4px; }
QCheckBox::indicator:checked { background:#76e3cd; border-color:#76e3cd; }
QTabBar { background:transparent; }
QTabBar::tab { color:#9eafca; padding:8px 10px; border-bottom:2px solid transparent; font-weight:600; }
QTabBar::tab:selected { color:#8ee6d6; border-bottom:2px solid #76e3cd; }
QTabBar::tab:hover { background:#1a273d; }
QTableWidget { background:#101827; alternate-background-color:#121c2e; border:none;
    selection-background-color:#254056; selection-color:#f3f9ff; outline:none; gridline-color:transparent; }
QTableWidget::item { padding:0 7px; border:0; }
QHeaderView { background:#1a2538; border:none; }
QHeaderView::section { background:#1a2538; color:#a8bad4; padding:5px 7px; font-size:12px; border:0; }
QGraphicsView { border:0; background:#090f1b; }
QSplitter::handle { background:#0c111c; }
QSplitter::handle:hover { background:#324158; }
QProgressBar { background:#29364a; border:none; border-radius:3px; max-height:6px; min-height:6px; }
QProgressBar::chunk { background:#70dfcc; border-radius:3px; }
QScrollBar:vertical { background:#0f1726; width:10px; margin:0; }
QScrollBar:horizontal { background:#0f1726; height:10px; margin:0; }
QScrollBar::handle { background:#425470; border-radius:4px; min-height:22px; min-width:22px; }
QScrollBar::handle:hover { background:#607697; }
QScrollBar::add-line, QScrollBar::sub-line { height:0; width:0; }
QScrollBar::add-page, QScrollBar::sub-page { background:none; }
QToolTip { background:#202d43; color:#eff5ff; border:1px solid #405575; padding:5px; }
"""


def _label(text, kind='muted', wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(kind)
    widget.setWordWrap(wrap)
    if wrap:
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return widget


def _button(text, slot, kind='', tip=''):
    b = QPushButton(text)
    b.setObjectName(kind)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(slot)
    if tip:
        b.setToolTip(tip)
        b.setAccessibleName(tip)
    return b


def _row(*widgets, gap=6):
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(gap)
    for widget in widgets:
        if widget is None:
            layout.addStretch(1)
        else:
            layout.addWidget(widget)
    return layout


def _box(kind='panel', padding=12, gap=8):
    panel = QFrame()
    panel.setObjectName(kind)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(padding, padding, padding, padding)
    layout.setSpacing(gap)
    return panel, layout


def _rule():
    line = QFrame()
    line.setObjectName('rule')
    return line


def _app_icon():
    icon = QIcon(str(Path(__file__).with_name("StarWeave.ico")))
    return QIcon(_graphic()) if icon.isNull() else icon


def _graphic(large=False):
    """A small vector stack symbol with a reticle, drawn at double resolution."""
    width, height = (164, 86) if large else (38, 38)
    pix = QPixmap(width * 2, height * 2)
    pix.setDevicePixelRatio(2.)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(width * .5, height * .5)
    if large:
        p.setPen(QPen(QColor('#233550'), 1))
        p.drawEllipse(QRectF(-72, -31, 144, 62))
        for x, y in [(-72, 1), (54, -20), (68, 10), (-48, 23)]:
            p.setBrush(QColor('#6994cb'))
            p.drawEllipse(QPointF(x, y), 2.2, 2.2)
    size = 2.1 if large else 1.
    p.scale(size, size)
    for y, stroke in ((6, '#355671'), (1, '#6397b4'), (-4, '#8eedda')):
        shape = QPainterPath()
        shape.moveTo(-15, y)
        shape.lineTo(0, y-8)
        shape.lineTo(15, y)
        shape.lineTo(0, y+8)
        shape.closeSubpath()
        p.setBrush(QColor('#162d3f'))
        p.setPen(QPen(QColor(stroke), 1.35 if not large else .9))
        p.drawPath(shape)
    star = QPainterPath()
    star.moveTo(0, -10)
    for x, y in ((1.2,-5.2),(6,-4),(1.2,-2.8),(0,2),(-1.2,-2.8),(-6,-4),(-1.2,-5.2)):
        star.lineTo(x, y)
    star.closeSubpath()
    p.fillPath(star, QColor('#a5f5e5'))
    p.end()
    return pix


class Choice(QComboBox):
    def wheelEvent(self, event):
        # Scroll the sidebar without silently changing a processing setting.
        event.ignore()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor('#a6c5df'), 1.6))
        x, y = self.width()-15, self.height()//2
        p.drawLine(x-4,y-2,x,y+2)
        p.drawLine(x,y+2,x+4,y-2)
        p.end()


class Check(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.isChecked():
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor('#052e2c'), 1.8))
            y = self.height()//2
            p.drawLine(4,y,7,y+3)
            p.drawLine(7,y+3,13,y-3)
            p.end()


class Viewer(QGraphicsView):
    zoomChanged = Signal(float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setAcceptDrops(False)
        self.viewport().setAcceptDrops(False)
        self.item = self.scene().addPixmap(QPixmap())
        self.item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMinimumSize(180, 100)
        self.fitted = True

    def set_image(self, pix, preserve=False):
        same = preserve and self.item.pixmap().size() == pix.size()
        center = self.mapToScene(self.viewport().rect().center())
        self.item.setPixmap(pix)
        self.scene().setSceneRect(self.item.boundingRect())
        if same and not self.fitted:
            self.centerOn(center)
        else:
            self.fit()

    def fit(self):
        self.fitted = True
        if not self.item.pixmap().isNull():
            self.fitInView(self.item, Qt.AspectRatioMode.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11())

    def zoom(self, factor):
        if self.item.pixmap().isNull():
            return
        self.fitted = False
        old = self.transform().m11()
        scale = min(12., max(.025, old * factor)) / old
        self.scale(scale, scale)
        self.zoomChanged.emit(self.transform().m11())

    def actual_size(self):
        center = self.mapToScene(self.viewport().rect().center())
        self.fitted = False
        self.resetTransform()
        self.centerOn(center)
        self.zoomChanged.emit(1.)

    def wheelEvent(self, event):
        self.zoom(1.22 ** (event.angleDelta().y() / 120.))
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit()


def _read_preview(path):
    from .formats import read, calibrate
    from .display import preview8
    frame = read(path)
    pixels = preview8(calibrate(frame, None))
    h, w = pixels.shape[:2]
    return QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()


@dataclass(frozen=True)
class Repair:
    stack: Path
    reference: Path
    output: Path
    points: tuple


class Job(QThread):
    update = Signal(int, str, object)

    def __init__(self, *, preview=None, options=None):
        super().__init__()
        self.preview = preview
        self.options = options
        self.result = None
        self.result_summary = ''
        self.error = ''
        self.cancelled = False
        self.comparison = {}

    def _receive_preview(self, idx, pixels):
        h, w = pixels.shape[:2]
        if idx == 3:
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_Indexed8).copy()
            image.setColorTable([0, QColor('#ff603d').rgba()])
        else:
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
        if not image.isNull():
            self.comparison[idx] = image

    def run(self):
        try:
            if self.preview is not None:
                self.result = _read_preview(self.preview)
            elif isinstance(self.options, Repair):
                from .ridge import repair
                opt = self.options
                self.result = repair(opt.stack, opt.reference, opt.output, points=opt.points,
                                     progress=self._status, cancelled=self.isInterruptionRequested,
                                     preview_sink=self._receive_preview)
            else:
                self.options.preview_sink = self._receive_preview
                self.result = stack(self.options, progress=self._status,
                                    cancelled=self.isInterruptionRequested)
        except InterruptedError:
            self.cancelled = True
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
        finally:
            if self.options is not None and not isinstance(self.options, Repair):
                self.options.preview_sink = None

    def _status(self, percent, message, frame=None):
        self.update.emit(int(percent), str(message), dict(frame) if frame else None)


def _key(path):
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _initialize_fonts(window):
    if os.name == 'nt':
        # Qt's offscreen backend does not always enumerate system fonts.
        if 'Malgun Gothic' not in QFontDatabase.families():
            directory = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
            for name in ('malgun.ttf', 'malgunbd.ttf', 'segoeui.ttf', 'segoeuib.ttf'):
                QFontDatabase.addApplicationFont(str(directory/name))
        window.setFont(QFont('Malgun Gothic', 10))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        _initialize_fonts(self)
        self.background_window = None
        self.develop_window = None
        self.ridge_dialog = None
        self.ridge_points = ()
        self.ridge_source = None
        self.setWindowTitle(f'StarWeave {VERSION}  ·  천체사진 스태킹')
        self.setWindowIcon(_app_icon())
        self.setStyleSheet(STYLE)
        available = self.screen().availableGeometry()
        self.resize(min(1320, available.width()-28), min(850, available.height()-48))
        self.setMinimumSize(990, 650)
        self.setAcceptDrops(True)
        self.files = {role: [] for role in ROLES}
        self.metrics = {}
        self.job = None
        self.pending = None
        self.closing = False
        self.follow_progress = False
        self.result = None
        self.review_rows = []
        self.review_index = -1
        self.source_path = None
        self.source_image = None
        self.comparison = {}
        self.wanted = None
        self.current_view = None
        self.preview_timer = QTimer(self, interval=130, singleShot=True)
        self.preview_timer.timeout.connect(self._start_preview)
        self.events = QPlainTextEdit()
        self.events.setReadOnly(True)
        self.events.setMaximumBlockCount(3000)
        self.events.setPlaceholderText('스태킹을 시작하면 단계별 진행 상황과 오류가 표시됩니다.')
        self.log_dialog = QDialog(self)
        self.log_dialog.setWindowTitle('작업 기록')
        self.log_dialog.resize(740, 440)
        QVBoxLayout(self.log_dialog).addWidget(self.events)
        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(17, 10, 17, 12)
        outer.setSpacing(10)
        symbol = QLabel()
        symbol.setPixmap(_graphic())
        self.badge = _label('준비', 'badge')
        self.add_main = _button('＋  라이트 추가', lambda: self.choose(0), tip='촬영 원본을 선택합니다  Ctrl+O')
        self.bg_button = _button('배경 추출', self.open_background, tip='현재 스택 또는 별도의 선형 TIFF·FITS에서 광해를 줄입니다.')
        self.develop_button = _button('색 보정 · 측광 · 복원', self.open_develop,
                                      tip='선형 사진의 노이즈를 줄이고 별을 복원하거나 색과 밝기를 조절합니다.')
        outer.addLayout(_row(symbol, _label('StarWeave', 'brand'), _label(f'  {VERSION}', 'tag'),
                             None, self.badge, _button('MCP', self.show_mcp, 'quiet',
                                                       tip='로컬 연결 정보와 현재 사진의 요청 문장을 확인합니다.'),
                             _button('작업 기록', self.show_log, 'quiet'),
                             self.bg_button, self.develop_button, self.add_main, gap=8))
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(10)
        self.splitter.addWidget(self._build_viewer())
        self.splitter.addWidget(self._build_files())
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([455, 220])
        workspace = QHBoxLayout()
        workspace.setSpacing(12)
        workspace.addWidget(self.splitter, 1)
        workspace.addWidget(self._build_sidebar())
        outer.addLayout(workspace, 1)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        outer.addWidget(self.progress)
        self.status = _label('연속 촬영한 원본을 2장 이상 선택하세요.', 'status')
        self.status.setMinimumHeight(30)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.percent = _label('')
        self.review = _button('사진 검토', self._review_next, tip='제외된 사진, 품질 주의 사진, 궤적을 처리한 사진의 원본을 차례로 봅니다.')
        self.review.hide()
        self.open_output = _button('결과 폴더 열기', self.open_result)
        self.open_output.hide()
        footer = _row(self.status, self.percent, self.review, self.open_output, gap=10)
        footer.setStretch(0, 1)
        outer.addLayout(footer)
        QShortcut(QKeySequence.StandardKey.Open, self, activated=lambda: self.choose(0))
        remove_key = QShortcut(QKeySequence.StandardKey.Delete, self.table, activated=self.remove_selected)
        remove_key.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._sync_table()
        self._sync_reference()
        self._sync_state()

    def _build_viewer(self):
        panel, box = _box(padding=9, gap=7)
        self.view_buttons = []
        self.view_group = QButtonGroup(self)
        for i, name in enumerate(('선택 원본', '기준 사진', '스택 결과')):
            b = _button(name, lambda checked, idx=i: self._view(idx), 'segment')
            b.setCheckable(True)
            self.view_group.addButton(b, i)
            self.view_buttons.append(b)
        self.view_buttons[0].setChecked(True)
        self.viewer = Viewer()
        self.track_overlay = self.viewer.scene().addPixmap(QPixmap())
        self.track_overlay.setZValue(1)
        self.track_overlay.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.track_overlay.hide()
        self.show_tracks = _button('궤적 표시', self._toggle_tracks, 'segment',
                                  '제외한 위치를 주황색으로 표시합니다. 저장된 TIFF와 FITS에는 표시가 없습니다.')
        self.show_tracks.setCheckable(True)
        self.show_tracks.hide()
        self.maps_button = _button('합산 지도', self.show_maps, 'quiet')
        self.zoom_label = _label('—')
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.viewer.zoomChanged.connect(lambda z: self.zoom_label.setText(f'{z*100:.0f}%'))
        self.zoom_out = _button('−', lambda: self.viewer.zoom(1/1.25), 'quiet', '미리보기 축소')
        self.zoom_in = _button('＋', lambda: self.viewer.zoom(1.25), 'quiet', '미리보기 확대')
        self.fit_button = _button('화면 맞춤', self.viewer.fit, 'quiet', '전체 사진을 화면에 맞춥니다')
        self.actual_button = _button('1:1', self.viewer.actual_size, 'quiet', '실제 픽셀로 기준 사진과 스택 결과를 비교합니다')
        box.addLayout(_row(*self.view_buttons, self.show_tracks, self.maps_button, None, self.zoom_out, self.zoom_label, self.zoom_in,
                           self.actual_button, self.fit_button, gap=3))
        self.view_stack = QStackedWidget()
        empty, center = _box('previewArea', 7, 6)
        graphic = QLabel()
        graphic.setPixmap(_graphic(True))
        graphic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center.addStretch()
        center.addWidget(graphic)
        self.hero = _label('촬영한 사진을 여기에 놓으세요', 'hero')
        self.hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subhero = _label('같은 대상의 원본 2장 이상  ·  RAW, FITS, TIFF', 'muted', True)
        self.subhero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        center.addWidget(self.hero)
        center.addWidget(self.subhero)
        center.addSpacing(5)
        self.choose_main = _button('라이트 파일 선택', lambda: self.choose(0), 'primary')
        center.addWidget(self.choose_main, 0, Qt.AlignmentFlag.AlignHCenter)
        center.addStretch()
        self.view_stack.addWidget(empty)
        self.view_stack.addWidget(self.viewer)
        box.addWidget(self.view_stack, 1)
        self.caption = _label('사진을 선택하면 밝기를 자동 조절한 미리보기가 표시됩니다.')
        self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.caption)
        return panel

    def _build_files(self):
        panel, box = _box(padding=9, gap=5)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.setUsesScrollButtons(True)
        for name in NAMES:
            self.tabs.addTab(name)
        self.tabs.currentChanged.connect(self._sync_table)
        self.choose_tab = _button('＋ 추가', lambda: self.choose(self.tabs.currentIndex()))
        self.set_ref = _button('기준 지정', self.mark_reference, 'quiet')
        self.remove = _button('목록에서 빼기', self.remove_selected, 'quiet', '선택한 항목만 목록에서 제거합니다. 원본 파일은 유지됩니다.')
        box.addLayout(_row(self.tabs, None, self.choose_tab, self.set_ref, self.remove, gap=3))
        self.guide = _label('')
        self.guide.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        box.addWidget(self.guide)
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(['파일 이름', '별 수', 'FWHM', '일치', 'RMS', '가중치', '상태', '품질'])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(28)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAcceptDrops(False)
        self.table.viewport().setAcceptDrops(False)
        self.table.setMinimumHeight(116)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(50)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.moveSection(7, 1)  # Keep the quality score beside the filename.
        self.table.horizontalHeaderItem(0).setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for col, (size, tip) in enumerate(((62,'검출된 별 개수'), (62,'별의 반치폭, 픽셀 단위'), (58,'정렬에 일치한 별 수'),
                                           (55,'국소 보정 전 별의 정렬 오차, 픽셀 단위'), (74,'합산 시 각 사진의 가중치 비율'),
                                           (172,'처리 결과와 제외 사유. 항목에 마우스를 올리면 세부 정보가 보입니다.'),
                                           (60,'같은 촬영 묶음에서 비교한 품질 점수입니다. 100점에 가까울수록 좋습니다.')), 1):
            self.table.setColumnWidth(col, size)
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.verticalScrollBar().actionTriggered.connect(self._stop_following)
        box.addWidget(self.table, 1)
        return panel

    def _build_sidebar(self):
        sidebar, outer = _box(padding=10, gap=10)
        sidebar.setFixedWidth(295)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings, box = _box('settings', 4, 4)
        scroll.setWidget(settings)
        outer.addWidget(scroll, 1)
        box.addWidget(_label('스택 설정', 'heading'))
        self.mode = Choice()
        self.mode.addItems(['자동 판별', '하늘 전용', '풍경 + 하늘'])
        self.method = Choice()
        self.method.addItems(['자동 선택', '평균', '중앙값', '시그마 클리핑'])
        for title, combo, hints in (('사진 유형', self.mode, MODE_HINTS), ('합성 방식', self.method, METHOD_HINTS)):
            combo.setAccessibleName(title)
            box.addWidget(_label(title, 'section'))
            box.addWidget(combo)
            hint = _label(hints[0], 'muted', True)
            combo.currentIndexChanged.connect(lambda i, text=hint, choices=hints: text.setText(choices[i]))
            box.addWidget(hint)
        self.reference = Choice()
        self.reference.setAccessibleName('기준 사진')
        self.reference.setMaxVisibleItems(12)
        self.reference.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.reference.setMinimumContentsLength(7)
        self.reference.currentIndexChanged.connect(self._reference_changed)
        box.addWidget(_label('기준 사진', 'section'))
        box.addWidget(self.reference)
        self.ridge_button = _button('능선 확인·수정', self.edit_ridge,
                                    tip='기준 사진에서 하늘과 지면의 경계를 확인합니다. 적용하면 기준 사진이 고정됩니다.')
        self.repair_button = _button('기존 스택 복구', self.repair_stack,
                                     tip='이미 저장한 stack.fits에 기준 사진의 지면을 다시 입히고 새 폴더에 저장합니다.')
        box.addLayout(_row(self.ridge_button, self.repair_button, gap=4))
        self.ridge_hint = _label('', 'muted', True)
        box.addWidget(self.ridge_hint)
        self.objects_check = Check('나무·건물 고정')
        self.objects_check.setChecked(True)
        self.objects_check.setToolTip('능선을 찾거나 직접 지정하면 그 위의 나뭇가지와 건물 등을 감지해 기준 사진의 모양을 유지합니다.\n'
                                      '새로 스태킹한 뒤 ‘합산 지도 → 나무·건물 고정’에서 확인하세요.')
        self.objects_hint = _label('합산 지도에서 확인')
        box.addLayout(_row(self.objects_check, None, self.objects_hint))
        self._objects_preference = True
        self.objects_check.toggled.connect(self._remember_objects)
        self.mode.currentIndexChanged.connect(self._ridge_state)
        self.crop = Check('공통 영역만 자르기')
        self.crop.setToolTip('하늘의 촬영 범위가 겹치는 가장 큰 사각형을 남깁니다. 능선 부근은 합산 장수가 달라지고 지면은 기준 사진을 유지합니다.')
        box.addWidget(self.crop)
        self.screen_check = Check('품질 자동 선별')
        self.screen_check.setChecked(True)
        self.screen_check.setToolTip('비교할 사진이 4장 이상이면 품질이 유독 낮은 사진을 자동으로 제외합니다.\n끄고 다시 스태킹하면 품질로 제외한 사진도 시도합니다.\n별 검출이나 정렬에 실패한 사진은 계속 제외됩니다.')
        self.trails_check = Check('위성·항공기 궤적 제거')
        self.trails_check.setChecked(True)
        self.trails_check.setToolTip('정렬된 사진에서 일시적인 궤적이 있는 픽셀을 합산에서 제외합니다.\n풍경 사진의 지면은 기준 사진을 유지합니다.\n실제 유성도 사라질 수 있습니다. 유성을 남기려면 이 옵션을 끄고 합성 방식을 ‘평균’으로 바꾸세요.')
        box.addWidget(self.screen_check)
        box.addWidget(self.trails_check)
        box.addWidget(_label('궤적 제거는 정렬된 사진 3장부터 적용합니다. 유성을 남기려면 끄고 ‘평균’을 선택하세요.', 'muted', True))
        box.addWidget(_rule())
        box.addWidget(_label('보정 프레임  ·  선택 사항', 'section'))
        self.calib_buttons = []
        for i in range(1, 4):
            button = _button(NAMES[i], lambda checked, idx=i: self.choose(idx), tip=GUIDES[i])
            button.setStyleSheet('padding-left:3px; padding-right:3px;')
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            self.calib_buttons.append(button)
        box.addLayout(_row(*self.calib_buttons, gap=4))
        box.addWidget(_rule())
        self.destination = QLineEdit()
        self.destination.setAccessibleName('결과 저장 위치')
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        self.destination.setText(str((Path(folder) if folder else Path.home()) / 'StarWeave'))
        self.destination.setToolTip(self.destination.text())
        self.destination.textChanged.connect(self._destination_changed)
        self.browse = _button('변경', self.choose_destination)
        box.addWidget(_label('결과 저장 위치', 'section'))
        box.addLayout(_row(self.destination, self.browse))
        box.addWidget(_label('선형 16비트 TIFF와 실수형 FITS는 어둡게 보일 수 있습니다. 보기용 PNG도 저장합니다.', 'muted', True))
        box.addStretch()
        self.settings = settings
        self.start_button = _button('스태킹 시작', self.start, 'primary')
        self.start_button.setMinimumHeight(29)
        self.cancel_button = _button('작업 취소', self.cancel, 'stop')
        self.cancel_button.setMinimumHeight(29)
        self.cancel_button.hide()
        outer.addWidget(self.start_button)
        outer.addWidget(self.cancel_button)
        return sidebar

    @property
    def busy(self):
        return self.pending is not None or (self.job is not None and self.job.options is not None)

    def _message(self, message, *, log=True, error=False):
        self.status.setText(message)
        self.status.setToolTip(message)
        self.status.setStyleSheet('color:#ffab9f' if error else '')
        if log:
            self.events.appendPlainText(message)

    def show_mcp(self):
        from .mcp_jobs import default_paths
        dialog = QDialog(self)
        dialog.setWindowTitle('StarWeave MCP')
        dialog.resize(620, 395)
        layout = QVBoxLayout(dialog)
        layout.addWidget(_label('로컬 사진 처리  ·  표준 입출력 연결', 'title'))
        layout.addWidget(_label('MCP 서버는 PC별로 별도 설치와 등록이 필요합니다. 등록 후 Codex에서 아래 요청을 붙여 넣으세요. '
                                '결과는 새 폴더에 저장됩니다. 원본은 그대로 남습니다.', wrap=True))
        text = QPlainTextEdit()
        text.setReadOnly(True)
        files = self.files['lights']
        if self.result and self.result.get('fits'):
            prompt = f"StarWeave MCP로 {self.result['fits']} 파일의 하늘 배경을 추출하고 결과 경로를 알려줘."
        elif len(files) >= 2:
            prompt = 'StarWeave MCP로 아래 라이트들을 스태킹하고 완료한 뒤 결과 경로를 알려줘.\n' + '\n'.join(map(str,files))
        else:
            prompt = 'StarWeave MCP의 starweave_info를 실행해서 사용 가능한 사진 폴더를 알려줘.'
        text.setPlainText(prompt)
        layout.addWidget(text)
        paths = default_paths()
        layout.addWidget(_label('입력 가능 폴더  ·  ' + '  /  '.join(map(str,paths.roots)), wrap=True))
        layout.addWidget(_label('결과 폴더  ·  ' + str(paths.output), wrap=True))
        def copy():
            QApplication.clipboard().setText(text.toPlainText())
            button.setText('복사 완료')
        button = _button('요청 문장 복사', copy, 'primary')
        layout.addLayout(_row(None, button, _button('닫기',dialog.accept)))
        dialog.exec()

    def show_log(self):
        self.log_dialog.show()
        self.log_dialog.raise_()
        self.log_dialog.activateWindow()

    def _destination_changed(self, text):
        self.destination.setToolTip(text)
        self._sync_state()

    def choose_destination(self):
        where = QFileDialog.getExistingDirectory(self, '새 작업 폴더를 만들 위치', self.destination.text())
        if where:
            self.destination.setText(where)

    def open_result(self):
        if self.result and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result['directory']))):
            self._message('결과 폴더를 열 수 없습니다. ' + str(self.result['directory']), error=True)

    def show_maps(self):
        if self.busy:
            return
        path=(self.result or {}).get('fits')
        if not path:
            path,_=QFileDialog.getOpenFileName(self,'합산 장수와 제외 기록 보기',
                                                self.destination.text(),'StarWeave 스택 (stack.fits)')
        if path:
            from .stack_maps import show_maps
            show_maps(self,path)

    def open_background(self):
        if self.busy or self.closing:
            return
        if self.background_window is None:
            from .bg_gui import BackgroundWindow
            source = self.result.get('fits') if self.result else None
            window = BackgroundWindow(self, stack_path=source)
            self.background_window = window
            window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            window.setWindowModality(Qt.WindowModality.WindowModal)
            window.destination.setText(self.destination.text())
            window.destroyed.connect(self._background_closed)
            window.show()
            if source:
                window.load_file(source)
        else:
            self.background_window.raise_()
            self.background_window.activateWindow()

    def _background_closed(self):
        self.background_window = None
        if self.closing:
            QTimer.singleShot(0, self.close)

    def open_develop(self):
        if self.busy or self.closing:
            return
        if self.develop_window is not None:
            self.develop_window.raise_()
            self.develop_window.activateWindow()
            return
        from .develop_gui import DevelopWindow
        source = self.result.get('fits') if self.result else None
        dialog = DevelopWindow(self, stack_path=source)
        self.develop_window = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.destination.setText(self.destination.text())
        dialog.destroyed.connect(self._develop_closed)
        dialog.show()
        if source:
            dialog.load_file(source)

    def _develop_closed(self):
        self.develop_window = None
        if self.closing:
            QTimer.singleShot(0, self.close)

    def _review_next(self):
        if self.busy or not self.review_rows:
            return
        self.tabs.setCurrentIndex(0)
        self.review_index = (self.review_index + 1) % len(self.review_rows)
        row = self.review_rows[self.review_index]
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0), QAbstractItemView.ScrollHint.PositionAtCenter)
        self.review.setText(f'다음 검토  {self.review_index+1}/{len(self.review_rows)}'
                            if len(self.review_rows) > 1 else '원본 검토  1/1')
        if self.current_view != 0 or self.wanted != self.files['lights'][row]:
            self._request_preview(self.files['lights'][row])

    def _review_guide(self, selected):
        guide = '‘사진 검토’를 눌러 표시된 원본을 살펴보세요. 표의 상태에 마우스를 올리면 사유가 보입니다.'
        if len(selected) != 1:
            return guide
        path = self.files['lights'][selected[0].row()]
        record = self.metrics.get(_key(path), {})
        if record.get('trail_pixels'):
            return f"궤적 {record['trail_pixels']:,}픽셀 제외  ·  유성이라면 궤적 제거를 끄고 ‘평균’으로 다시 스태킹하세요."
        if record.get('screened_out'):
            warning = record.get('warning') or '품질 검토'
            return f"{warning}  ·  다시 시도하려면 ‘품질 자동 선별’을 끄고 스태킹하세요."
        if '지면 감지' in str(record.get('reason')):
            return '지면 감지 결과가 달라 제외했습니다. 지면이 없는 사진이라면 ‘하늘 전용’으로 다시 스태킹하세요.'
        if record.get('reason'):
            return '제외 사유  ·  ' + str(record['reason'])
        if record.get('warning'):
            return f"합성에 사용한 사진  ·  {record['warning']}  ·  필요하면 목록에서 빼고 다시 스태킹하세요."
        return guide

    def _sync_state(self):
        busy = self.busy
        lights = len(self.files['lights'])
        self.start_button.setVisible(not busy)
        self.start_button.setEnabled(lights >= 2 and bool(self.destination.text().strip()) and not busy)
        self.start_button.setText(f'{lights}장 스태킹 시작' if lights else '스태킹 시작')
        self.cancel_button.setVisible(busy)
        for control in (self.settings, self.choose_main, self.add_main, self.choose_tab,
                        self.bg_button, self.develop_button):
            control.setEnabled(not busy)
        selected = self.table.selectionModel().selectedRows()
        self.remove.setEnabled(not busy and bool(selected))
        self.set_ref.setVisible(self.tabs.currentIndex() == 0)
        self.set_ref.setEnabled(not busy and len(selected) == 1)
        idx = self.tabs.currentIndex()
        guide = GUIDES[idx]
        if idx == 0 and busy:
            guide = ('표를 스크롤하거나 행을 선택하면 처리 중인 사진으로 자동 이동하지 않습니다.'
                     if self.follow_progress else '작업 중에도 표를 스크롤하여 각 사진의 상태를 확인할 수 있습니다.')
        elif idx == 0 and self.review_rows:
            guide = self._review_guide(selected)
        elif idx == 0 and lights >= 2:
            guide = '사진을 선택해 원본을 확인하세요. 기준 사진은 자동으로 고르거나 직접 지정할 수 있습니다.'
        self.guide.setText(guide)
        self.guide.setToolTip(guide)
        self.review.setVisible(bool(self.review_rows) and not busy)
        self.open_output.setVisible(self.result is not None)
        self.view_buttons[0].setEnabled(bool(lights) and not busy)
        for b in self.view_buttons[1:]:
            b.setEnabled(self.result is not None and not busy)
        ready = self.view_stack.currentIndex() == 1
        self.actual_button.setVisible(self.current_view in self.comparison and ready)
        can_show = self.current_view == 2 and 3 in self.comparison and ready and not busy
        self.show_tracks.setVisible(can_show)
        self.maps_button.setEnabled(not busy)
        source = '현재 스택에서' if self.result else '기존 작업의 stack.fits를 골라'
        self.maps_button.setToolTip(source + ' 합산 장수, 제외된 픽셀과 나무·건물 고정 영역을 확인합니다.')
        self._ridge_state()
        self.track_overlay.setVisible(can_show and self.show_tracks.isChecked())
        for b in (self.zoom_in, self.zoom_out, self.fit_button):
            b.setEnabled(ready)

    def _sync_reference(self):
        selected = self.reference.currentData()
        self.reference.blockSignals(True)
        self.reference.clear()
        self.reference.addItem('자동 선택', None)
        for path in self.files['lights']:
            self.reference.addItem(path.name, str(path))
            self.reference.setItemData(self.reference.count()-1, str(path), Qt.ItemDataRole.ToolTipRole)
        self.reference.setCurrentIndex(max(0, self.reference.findData(selected)))
        self.reference.blockSignals(False)
        self.reference.setToolTip(self.reference.currentData() or '정렬에 사용할 기준 사진을 자동으로 고릅니다.')

    def _reference_changed(self, *_):
        self.reference.setToolTip(self.reference.currentData() or '정렬에 사용할 기준 사진을 자동으로 고릅니다.')
        self._ridge_state()
        if self.tabs.currentIndex() == 0:
            for row, path in enumerate(self.files['lights']):
                if row < self.table.rowCount():
                    self._paint_row(row, path)

    def mark_reference(self):
        selected = self.table.selectionModel().selectedRows()
        if not self.busy and len(selected) == 1 and self.tabs.currentIndex() == 0:
            self.reference.setCurrentIndex(selected[0].row()+1)
            self._message('다음 스택의 기준 사진  ·  ' + self.reference.currentText())

    def _remember_objects(self, checked):
        if self.mode.currentIndex() != 1:
            self._objects_preference = checked
            self.objects_hint.setVisible(checked)

    def _ridge_state(self, *_):
        sky_only = self.mode.currentIndex() == 1
        self.objects_check.setEnabled(not sky_only)
        self.objects_check.setChecked(not sky_only and self._objects_preference)
        self.objects_hint.setVisible(sky_only or self._objects_preference)
        self.objects_hint.setText('하늘 전용은 미적용' if sky_only else '합산 지도에서 확인')
        if self.mode.currentIndex() != 2 or self.ridge_source != self.reference.currentData():
            self.ridge_points = ()
            self.ridge_source = None
        self.ridge_button.setEnabled(bool(self.files['lights']) and self.mode.currentIndex() != 1)
        if self.ridge_source:
            detail = f'수동 {len(self.ridge_points)}점' if self.ridge_points else '자동'
            text = f'능선 확인 완료  ·  {detail}  ·  {Path(self.ridge_source).name}'
        else:
            text = '기준 사진이 자동이면 선택한 라이트에서 능선을 확인합니다.' if self.mode.currentIndex() == 2 else ''
        self.ridge_hint.setText(text)
        self.ridge_hint.setVisible(bool(text))

    def edit_ridge(self):
        if self.busy or self.closing or self.ridge_dialog or not self.files['lights']:
            return
        path = self.reference.currentData()
        if not path:
            rows = self.table.selectionModel().selectedRows()
            if self.current_view in (1, 2) and self.result:
                path = next((p for p in self.files['lights'] if str(p) == self.result.get('reference')), None)
            if not path:
                index = rows[0].row() if self.tabs.currentIndex() == 0 and len(rows) == 1 else 0
                path = self.files['lights'][index]
        self._open_ridge_dialog(Path(path))

    def repair_stack(self):
        if self.busy or self.closing or self.ridge_dialog:
            return
        if not self.destination.text().strip():
            self._message('복구 결과를 저장할 위치를 지정하세요.', error=True)
            return
        from .ridge_gui import choose_repair
        try:
            selected = choose_repair(self)
            if selected:
                self._open_ridge_dialog(*selected)
        except (ValueError, OSError, RuntimeError) as exc:
            self._message('기존 스택 복구  ·  ' + str(exc), error=True)

    def _open_ridge_dialog(self, path, stack_path=None):
        from .ridge_gui import RidgeDialog
        self.preview_timer.stop()
        points = self.ridge_points if str(path) == self.ridge_source else ()
        dialog = RidgeDialog(self, path, points, stack_path)
        self.ridge_dialog = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.finished.connect(self._ridge_finished)
        dialog.show()

    def _ridge_finished(self, code):
        dialog, self.ridge_dialog = self.ridge_dialog, None
        if self.closing:
            QTimer.singleShot(0, self.close)
            return
        if self.current_view == 0 and self.wanted is not None and self.wanted != self.source_path:
            self.preview_timer.start()
        if code != QDialog.DialogCode.Accepted:
            return
        if dialog.stack is not None:
            try:
                output = Path(self.destination.text().strip()).expanduser().absolute()
            except (ValueError, RuntimeError, OSError) as exc:
                self._message('저장 위치를 확인하세요. ' + str(exc), error=True)
                return
            self.pending = Repair(dialog.stack, dialog.path, output, dialog.points)
            self.preview_timer.stop()
            self.progress.setValue(0)
            self.percent.clear()
            self.badge.setText('복구 중')
            self.cancel_button.setEnabled(True)
            self.cancel_button.setText('작업 취소')
            self._message('기준 사진의 지면을 기존 스택에 적용합니다.')
            self._sync_state()
            if self.job is None:
                self._begin_stack()
            return
        index = self.reference.findData(str(dialog.path))
        if index > 0:
            self.mode.setCurrentIndex(2)
            self.reference.setCurrentIndex(index)
            self.ridge_source = str(dialog.path)
            self.ridge_points = dialog.points
            self._ridge_state()
            self._message('다음 스택에 적용  ·  ' + self.ridge_hint.text())

    def _show_tab(self, idx):
        if idx == self.tabs.currentIndex():
            self._sync_table()
        else:
            self.tabs.setCurrentIndex(idx)  # currentChanged rebuilds the table.

    def _sync_table(self, *_):
        idx = self.tabs.currentIndex()
        for i, role in enumerate(ROLES):
            count = len(self.files[role])
            self.tabs.setTabText(i, f'{NAMES[i]}  {count}')
            self.tabs.setTabToolTip(i, GUIDES[i])
            if i:
                self.calib_buttons[i-1].setText(f'{NAMES[i]} {count}' if count else f'＋ {NAMES[i]}')
        self.choose_tab.setToolTip(NAMES[idx] + ' 파일 추가')
        paths = self.files[ROLES[idx]]
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(0)
        self.table.setRowCount(len(paths))
        for col in (1, 2, 3, 4, 5, 7):
            self.table.setColumnHidden(col, idx != 0)
        self.visible_rows = {_key(path): row for row, path in enumerate(paths)}
        for row, path in enumerate(paths):
            self._paint_row(row, path)
        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(False)
        self._sync_state()

    def _paint_row(self, row, path):
        m = self.metrics.get(_key(path), {})
        ref = self.result.get('reference') if self.result else self.reference.currentData()
        name = ('★  ' if ref and _key(ref) == _key(path) else '') + path.name
        def numeric(key, digits):
            value = m.get(key)
            if value is None:
                return '—'
            try:
                if key == 'weight':
                    return f'{float(value):.{digits}%}'
                return f'{float(value):,.{digits}f}'
            except (TypeError, ValueError):
                return str(value)
        status = str(m.get('status') or '대기')
        reason = m.get('reason') or m.get('error')
        warning = str(m.get('warning') or '')
        trail = m.get('trail_pixels') or 0
        if trail:
            status += '  ·  궤적 제거'
        if reason and str(reason) not in status:
            status += '  ·  ' + str(reason)
        if warning and warning not in status:
            status += '  ·  ' + warning
        details = [status]
        if m.get('quality') is not None:
            details.append(f"상대 품질 {numeric('quality', 0)} / 100")
        if m.get('elongation') is not None:
            details.append(f"별의 장축 / 단축 비율 {numeric('elongation', 2)}배  ·  둥근 별일수록 1에 가깝습니다.")
        if m.get('screened_out'):
            details.append('품질로 제외한 사진을 다시 시도하려면 ‘품질 자동 선별’을 끄고 스태킹하세요.')
        if trail:
            details.append(f'사진 전체 대신 궤적에 해당하는 {trail:,}픽셀을 합산에서 제외했습니다.')
        tooltip = '\n'.join(details)
        values = (name, numeric('stars', 0), numeric('fwhm', 2), numeric('matches', 0),
                  numeric('rms', 2), numeric('weight', 2), status, numeric('quality', 0))
        for col, value in enumerate(values):
            cell = self.table.item(row, col)
            if cell is None:
                cell = QTableWidgetItem()
                self.table.setItem(row, col, cell)
            cell.setText(value)
            cell.setToolTip(str(path) if col == 0 else tooltip if col in (6, 7) else value)
            if col not in (0, 6):
                cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col in (6, 7):
                failed = any(word in status for word in ('실패', '제외', '오류', '불가', '취소'))
                color = '#9baecb' if status == '대기' or value == '—' else '#85dfca'
                if failed or warning or trail:
                    color = '#ffb49b' if failed else '#ffda92' if warning else '#92caff'
                cell.setForeground(QColor(color))

    def choose(self, idx):
        if self.busy:
            return
        patterns = ' '.join('*' + extension for extension in sorted(SUPPORTED))
        paths, _ = QFileDialog.getOpenFileNames(
            self, NAMES[idx]+' 추가', '', f'천체사진 ({patterns});;모든 파일 (*)')
        if paths:
            self.add_files(paths, idx)

    def dragEnterEvent(self, event):
        if not self.busy and event.mimeData().hasUrls() and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if self.busy:
            return
        # The viewer / empty state always accept lights. The table and its tabs
        # accept files in the active category, with the actual role made visible.
        point = self.splitter.widget(1).mapFrom(self, event.position().toPoint())
        role = self.tabs.currentIndex() if self.splitter.widget(1).rect().contains(point) else 0
        self.add_files([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()], role)
        event.acceptProposedAction()

    def add_files(self, paths, idx=0):
        if self.busy:
            return
        known = {_key(p) for group in self.files.values() for p in group}
        accepted = []
        ignored = 0
        for file in paths:
            path = Path(file).absolute()
            key = _key(path)
            reason = ''
            if key in known:
                reason = '이미 목록에 있는 파일'
            elif path.suffix.lower() not in SUPPORTED:
                reason = '지원하지 않는 형식'
            elif not path.is_file():
                reason = '일반 파일이 아님'
            if reason:
                ignored += 1
                self.events.appendPlainText(f'{path}  ·  {reason}')
                continue
            known.add(key)
            accepted.append(path)
        message = f'{NAMES[idx]} {len(accepted)}장 추가'
        if ignored:
            message += f'  ·  {ignored}개 건너뜀 (작업 기록 확인)'
        self._message(message, error=not accepted)
        if not accepted:
            return
        self._clear_result()
        group = self.files[ROLES[idx]]
        first = len(group)
        group.extend(accepted)
        self._sync_reference()
        self._show_tab(idx)
        self.table.selectRow(first)
        self.table.scrollToItem(self.table.item(first, 0))
        if idx != 0 and self.source_image is None and self.files['lights']:
            self._request_preview(self.files['lights'][0])
        self._sync_state()

    def remove_selected(self):
        if self.busy:
            return
        idx = self.tabs.currentIndex()
        group = self.files[ROLES[idx]]
        rows = sorted((r.row() for r in self.table.selectionModel().selectedRows()), reverse=True)
        if not rows:
            return
        self._clear_result()
        for row in rows:
            group.pop(row)
        self._sync_reference()
        self._sync_table()
        if group:
            self.table.selectRow(min(rows[-1], len(group)-1))
        if self.source_path not in self.files['lights']:
            self.source_path = self.source_image = None
            if not self.files['lights']:
                self.wanted = None
                self.viewer.item.setPixmap(QPixmap())
                self._empty()
        self._message(f'{NAMES[idx]} {len(rows)}장을 목록에서 뺐습니다.')
        self._sync_state()

    def _clear_result(self):
        self.result = None
        self.show_tracks.setChecked(False)
        self.track_overlay.hide()
        self.track_overlay.setPixmap(QPixmap())
        self.review_rows.clear()
        self.review_index = -1
        self.comparison.clear()
        self.metrics.clear()
        self.progress.setValue(0)
        self.percent.clear()
        self.badge.setText('준비')
        self.current_view = 0
        self.view_buttons[0].setChecked(True)
        if self.source_image is not None:
            self._show_source()

    def _stop_following(self, *_):
        if self.follow_progress and self.tabs.currentIndex() == 0:
            self.follow_progress = False
            self._sync_state()

    def _selected(self):
        self._stop_following()
        self._sync_state()
        if self.busy or self.tabs.currentIndex() != 0:
            return
        rows = self.table.selectionModel().selectedRows()
        if len(rows) == 1:
            self._request_preview(self.files['lights'][rows[0].row()])

    def _empty(self, title='촬영한 사진을 여기에 놓으세요', note='같은 대상의 원본 2장 이상  ·  RAW, FITS, TIFF'):
        self.view_stack.setCurrentIndex(0)
        self.hero.setText(title)
        self.subhero.setText(note)
        self.choose_main.setVisible(not self.files['lights'])
        self.caption.setText('사진을 선택하면 밝기를 자동 조절한 미리보기가 표시됩니다.')
        self.caption.setToolTip('')
        self.zoom_label.setText('—')
        self._sync_state()

    def _request_preview(self, path):
        self.wanted = path
        self.view_buttons[0].setChecked(True)
        self.current_view = 0
        if self.source_path == path and self.source_image is not None:
            self._show_source()
            return
        self._empty('원본 미리보기 준비 중', path.name)
        self.preview_timer.start()

    def _show_source(self):
        self.view_stack.setCurrentIndex(1)
        self.viewer.set_image(QPixmap.fromImage(self.source_image))
        self.caption.setText(self.source_path.name + '  ·  원본 미리보기  ·  화면용 자동 밝기')
        self.caption.setToolTip(str(self.source_path))
        self._sync_state()

    def _start_preview(self):
        if self.closing or self.job is not None or self.busy or self.ridge_dialog is not None or self.current_view != 0:
            return
        if self.wanted in self.files['lights'] and self.wanted != self.source_path:
            self._launch(Job(preview=self.wanted))

    def _toggle_tracks(self, checked):
        if checked and 3 in self.comparison and self.track_overlay.pixmap().isNull():
            self.track_overlay.setPixmap(QPixmap.fromImage(self.comparison[3]))
        self.track_overlay.setVisible(checked and self.current_view == 2)

    def _view(self, idx):
        if self.busy:
            return
        if idx == 0:
            rows = self.table.selectionModel().selectedRows()
            if self.tabs.currentIndex() == 0 and rows:
                self._request_preview(self.files['lights'][rows[0].row()])
            elif self.files['lights']:
                self._request_preview(self.files['lights'][0])
            return
        if not self.result:
            return
        keep = self.current_view in (1, 2)
        self.current_view = idx
        self.view_buttons[idx].setChecked(True)
        if idx in self.comparison:
            if isinstance(self.comparison[idx], QImage):
                self.comparison[idx] = QPixmap.fromImage(self.comparison[idx])
            pix = self.comparison[idx]
        else:
            pix = QPixmap(str(self.result['before' if idx == 1 else 'preview']))
        if pix.isNull():
            self._empty('미리보기를 열 수 없습니다.', '결과 폴더에서 파일을 확인하세요.')
            return
        self.view_stack.setCurrentIndex(1)
        self.viewer.set_image(pix, preserve=keep)
        reference = self.result.get('reference')
        actual = '실제 기준 사진' + (f'  {Path(reference).name}' if reference else '')
        label = actual if idx == 1 else self.result_summary
        self.caption.setText(label + '  ·  같은 밝기로 비교  ·  휠로 확대하고 드래그로 이동')
        detail = ('1:1을 누르면 실제 크기로 확인합니다. 두 화면은 확대 위치와 밝기를 공유합니다.'
                  if idx in self.comparison else '축소 미리보기입니다. 긴 변은 최대 1,800픽셀입니다.')
        self.caption.setToolTip((str(reference) if idx == 1 and reference else label) + '\n' + detail)
        self._sync_state()

    def _launch(self, job):
        self.job = job
        job.update.connect(self._progress)
        job.finished.connect(self._finished)
        job.start()

    def start(self):
        if self.busy or self.closing:
            return
        if len(self.files['lights']) < 2 or not self.destination.text().strip():
            self._message('라이트를 2장 이상 추가하고 저장 위치를 지정하세요.', error=True)
            return
        if self.method.currentIndex() == 3 and len(self.files['lights']) < 3:
            self._message('시그마 클리핑에 필요한 사진은 3장 이상입니다. 2장이면 자동 선택을 사용하세요.', error=True)
            return
        ref = self.reference.currentData()
        try:
            options = Options(
                **{name: list(paths) for name, paths in self.files.items()},
                output=Path(self.destination.text().strip()).expanduser().absolute(),
                reference=Path(ref) if ref else None,
                mode=('auto', 'sky', 'landscape')[self.mode.currentIndex()],
                method=('auto', 'mean', 'median', 'clip')[self.method.currentIndex()],
                crop=self.crop.isChecked(),
                screen=self.screen_check.isChecked(),
                trails=self.trails_check.isChecked(),
                ridge_points=self.ridge_points,
                protect_objects=self.mode.currentIndex() != 1 and self.objects_check.isChecked(),
            )
        except (RuntimeError, OSError, ValueError) as exc:
            self._message('설정을 확인하세요. ' + str(exc), error=True)
            return
        self._clear_result()
        self.preview_timer.stop()
        self.wanted = None
        self.pending = options
        self._show_tab(0)
        if self.source_image is None:
            self._empty('스태킹 진행 중', '아래 목록에서 각 사진의 정렬 결과를 확인할 수 있습니다.')
        self.events.clear()
        self.badge.setText('처리 중')
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText('작업 취소')
        self._message('스태킹을 준비하고 있습니다.')
        self._sync_state()
        if self.job is None:
            self._begin_stack()

    def _begin_stack(self):
        options, self.pending = self.pending, None
        self.follow_progress = not isinstance(options, Repair)
        self._launch(Job(options=options))
        self._sync_state()

    def _progress(self, percent, message, frame):
        if self.job is None or self.job.isInterruptionRequested():
            return
        percent = max(0, min(percent, 100))
        self.progress.setValue(percent)
        self.percent.setText(f'{percent}%')
        self._message(message, log=message != self.status.text())
        if frame and frame.get('path'):
            key = _key(frame['path'])
            self.metrics.setdefault(key, {}).update(frame)
            if key in self.visible_rows:
                row = self.visible_rows[key]
                self._paint_row(row, Path(frame['path']))
                if self.follow_progress and self.tabs.currentIndex() == 0:
                    self.table.scrollToItem(self.table.item(row, 0))

    def cancel(self):
        if self.pending is not None:
            repairing = isinstance(self.pending, Repair)
            self.pending = None
            self.badge.setText('취소됨')
            self._message('지면 복구를 취소했습니다.' if repairing else '스태킹 시작을 취소했습니다.')
            self._sync_state()
            if self.result is None and self.source_image is None and self.files['lights']:
                self._request_preview(self.files['lights'][0])
        elif self.job is not None:
            self.job.requestInterruption()
            self.cancel_button.setText('취소 중…')
            self.cancel_button.setEnabled(False)
            self._message('현재 처리가 끝나는 대로 작업을 중단합니다.')

    def _summarize(self, options):
        """Prefer the final report, even when the last per-frame event was skipped."""
        try:
            info = json.loads(Path(self.result['report']).read_text(encoding='utf-8'))
        except (OSError, KeyError, ValueError, TypeError):
            info = {}
        for record in info.get('frames', []):
            if record.get('path'):
                self.metrics.setdefault(_key(record['path']), {}).update(record)
        used, total = self.result['used'], self.result['total']
        self.result_summary = f'스택 결과  ·  {used}장 합성'
        if 'landscape' in info:
            self.result_summary += '  ·  풍경 + 하늘' if info['landscape'] else '  ·  하늘 전용'
        if len(info.get('bounds', [])) == 4:
            x0, y0, x1, y1 = info['bounds']
            self.result_summary += f'  ·  {x1-x0} × {y1-y0}'
        excluded, warnings, trails = [], [], []
        for row, path in enumerate(self.files['lights']):
            record = self.metrics.get(_key(path), {})
            if '제외' in str(record.get('status', '')):
                excluded.append(row)
            elif record.get('warning'):
                warnings.append(row)
            elif record.get('trail_pixels'):
                trails.append(row)
        self.review_rows = excluded + warnings + trails
        self.review.setText(f'사진 검토  {len(self.review_rows)}장')
        samples = [m['trail_pixels'] for m in self.metrics.values() if m.get('trail_pixels')]
        trail_frames = info.get('trail_frames', len(samples))
        trail_samples = info.get('trail_samples', sum(samples))
        if trail_frames:
            trail_text = f'궤적 제거 {trail_frames}장'
            self.events.appendPlainText(f'궤적에 해당하는 픽셀을 {trail_frames}장에서 총 {trail_samples:,}개 제외했습니다.')
        elif not options.trails:
            trail_text = '궤적 제거 꺼짐'
        elif used < 3:
            trail_text = '궤적 제거 생략 (정렬 3장 미만)'
        else:
            trail_text = '제거한 궤적 없음'
        summary = f'완료  ·  {total}장 중 {used}장 사용  ·  {total-used}장 제외  ·  {trail_text}'
        if warnings:
            summary += f'  ·  품질 주의 {len(warnings)}장'
        objects = info.get('foreground_pixels')
        if isinstance(objects, int) and objects > 0:
            self.events.appendPlainText(f'능선 위 {objects:,}픽셀을 기준 사진으로 고정했습니다. ‘합산 지도 → 나무·건물 고정’에서 확인하세요.')
            summary += '  ·  나무·건물 고정 → 합산 지도'
        elif objects == 0 and info.get('landscape') and options.protect_objects:
            summary += '  ·  능선 위 고정 대상 없음'
        self._message(summary)
        self.status.setToolTip(summary + '\n' + str(self.result['directory']))
        self.events.appendPlainText('저장 위치  ·  ' + str(self.result['directory']))

    def _finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        if self.closing:
            self.close()
            return
        if job.preview is not None:
            if self.pending is not None:
                if not isinstance(self.pending, Repair) and job.result is not None and job.preview in self.files['lights']:
                    self.source_image, self.source_path = job.result, job.preview
                    self._show_source()
                self._begin_stack()
                return
            if self.current_view == 0 and job.preview == self.wanted:
                if job.error:
                    self._empty('원본을 열 수 없습니다.', '작업 기록에서 자세한 오류를 확인하세요.')
                    self._message(f'{job.preview.name}  ·  {job.error}', error=True)
                    key = _key(job.preview)
                    self.metrics.setdefault(key, {}).update(status='읽기 오류  ·  ' + job.error)
                    if key in self.visible_rows:
                        self._paint_row(self.visible_rows[key], job.preview)
                else:
                    self.source_image, self.source_path = job.result, job.preview
                    self._show_source()
            elif self.current_view == 0:
                self._start_preview()
            return
        self.follow_progress = False
        if job.cancelled or job.error:
            for key, record in self.metrics.items():
                if record.get('status') == '분석 중':
                    record.update(status='취소됨' if job.cancelled else '실패', reason=job.error)
                    if key in self.visible_rows:
                        self._paint_row(self.visible_rows[key], Path(record['path']))
        repairing = isinstance(job.options, Repair)
        if job.cancelled:
            self.badge.setText('취소됨')
            self._message('작업이 취소되었습니다.')
        elif job.error:
            self.badge.setText('확인 필요')
            self._message(('지면 복구 실패  ·  ' if repairing else '스태킹 실패  ·  ') + job.error, error=True)
        else:
            if repairing:
                self._clear_result()
                self._sync_table()
            self.result = job.result
            if 1 in job.comparison and 2 in job.comparison:
                self.comparison = job.comparison
            if repairing:
                self.result_summary = f'지면 복구  ·  하늘 {self.result["used"]}장 합성'
                self._message('지면 복구 완료  ·  원래 스택을 유지하고 새 폴더에 저장했습니다.')
                self.events.appendPlainText('저장 위치  ·  ' + str(self.result['directory']))
            else:
                self._summarize(job.options)
            self._reference_changed()
            self.badge.setText('완료')
            self.progress.setValue(100)
            self.percent.setText('100%')
            if self.result.get('reference'):
                self.events.appendPlainText('실제 기준 사진  ·  ' + str(self.result['reference']))
            self._view(2)
        self._sync_state()
        if not self.result and self.source_image is None:
            self._empty('사진을 선택해 확인하세요.', '아래 목록에서 파일을 선택하면 원본이 표시됩니다.')

    def closeEvent(self, event):
        self.preview_timer.stop()
        self.pending = None
        if self.ridge_dialog is not None:
            self.closing = True
            self.ridge_dialog.reject()
            event.ignore()
            return
        if self.develop_window is not None:
            self.closing = True
            self.develop_window.close()
            event.ignore()
            return
        if self.background_window is not None:
            self.closing = True
            self.background_window.close()
            event.ignore()
            return
        if self.job is not None:
            self.closing = True
            self.job.requestInterruption()
            self._message('현재 작업을 안전하게 중단한 뒤 창을 닫습니다.')
            self.centralWidget().setEnabled(False)
            event.ignore()
        else:
            self.log_dialog.close()
            event.accept()


def run(argv=None):
    args = list(sys.argv if argv is None else argv)
    startup = next((arg for arg in args if arg in ('--background', '--develop', '--photometry', '--restore','--finish')), '')
    if startup:
        args.remove(startup)
    if sys.platform == 'win32' and QApplication.instance() is None:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StarWeave.Desktop")
    app = QApplication.instance() or QApplication(args)
    app.setApplicationName('StarWeave')
    app.setWindowIcon(_app_icon())
    app.setFont(QFont('Malgun Gothic', 10))
    if startup in ('--develop','--photometry','--restore','--finish'):
        from .develop_gui import DevelopWindow
        window = DevelopWindow(photometry=startup=='--photometry', restoration=startup=='--restore',
                               finishing=startup=='--finish')
    elif startup == '--background':
        from .bg_gui import BackgroundWindow
        window = BackgroundWindow()
    else:
        window = Window()
    window.show()
    if startup in ('--background','--develop'):
        requested = os.environ.pop('STARWEAVE_INPUT', '') or (args[1] if len(args)>1 else '')
        if requested and not requested.startswith('-'):
            window.load_file(requested)
    return app.exec()

