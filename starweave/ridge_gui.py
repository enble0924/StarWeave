"""Inspect a full-resolution landscape reference and edit its sky boundary."""
from pathlib import Path
import os

from PySide6.QtCore import QPointF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import QDialog, QFileDialog, QPushButton, QVBoxLayout

from . import display, formats, pipeline, ridge, terrain
from .gui import Check, Viewer, _button, _label, _row


def _local_hint(path):
    """Only offer a local file as the initial picker selection, never open it here."""
    if not path.is_absolute() or path.suffix.lower() not in formats.SUPPORTED:
        return False
    if os.name == 'nt':
        import ctypes
        if (len(path.drive) != 2 or not path.drive[0].isalpha()
                or ctypes.windll.kernel32.GetDriveTypeW(path.anchor) not in (2, 3, 6)):
            return False
    return path.is_file()


def choose_repair(parent):
    initial = (parent.result or {}).get('fits') or parent.destination.text()
    stack, _ = QFileDialog.getOpenFileName(
        parent, '복구할 풍경 스택 선택  ·  같은 폴더에 report.json이 필요합니다',
        str(initial), 'StarWeave 스택 (stack.fits)')
    if not stack:
        return
    stack = Path(stack)
    hint = ridge.reference_path(stack)
    # The report is not trusted to authorize a read, even if the image still exists.
    initial = hint if _local_hint(hint) else stack.parent
    chosen, _ = QFileDialog.getOpenFileName(
        parent, f'촬영 당시의 기준 원본 선택  ·  {hint.name}', str(initial),
        '촬영 원본 (' + ' '.join('*'+ext for ext in sorted(formats.SUPPORTED)) + ')')
    if not chosen:
        return
    path = Path(chosen)
    if path.name.casefold() != hint.name.casefold():
        raise ValueError(f'이 스택의 기준 사진은 {hint.name}입니다. 같은 원본을 선택하세요.')
    return path, stack


class ReferenceJob(QThread):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.frame = self.auto = None
        self.error = ''

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError()

    def run(self):
        try:
            data, _ = pipeline._load(self.path, None)
            self.check()
            self.auto = terrain.horizon(data, 'landscape')
            self.check()
            pixels = display.full_preview(data, display.limits(display.downsample(data)), self.check)
            h, w = pixels.shape[:2]
            self.frame = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class RidgeView(Viewer):
    """Click to add, drag the image to pan, drag an existing handle to move it."""
    edited = Signal()

    def __init__(self):
        super().__init__()
        self.points = ()
        self.history = []
        self.auto = self.boundary = None
        self.overlay = True
        self.press = self.drag = None
        self.line = QPolygonF()

    def load(self, frame, auto, points):
        self.set_image(QPixmap.fromImage(frame))
        self.w, self.h = frame.width(), frame.height()
        self.auto = auto
        self.set_points(points, remember=False)

    def set_points(self, points, remember=True):
        if remember and points != self.points:
            self.history.append(self.points)
            del self.history[:-100]
        self.points = tuple(points)
        self.boundary = ridge.refine(self.auto, (self.h, self.w), self.points if len(self.points) >= 2 else ())
        self.line = QPolygonF() if self.boundary is None else QPolygonF(
            [QPointF(i+.5, y+.5) for i, y in enumerate(self.boundary)])
        self.viewport().update()
        self.edited.emit()

    def undo(self):
        if self.history:
            self.set_points(self.history.pop(), remember=False)

    def _at(self, i):
        x, y = self.points[i]
        return QPointF(.5+x*(self.w-1), .5+y*(self.h-1))

    def _hit(self, pos):
        within = [((self.mapFromScene(self._at(i))-pos).manhattanLength(), i)
                  for i in range(len(self.points))]
        distance, idx = min(within, default=(100, None))
        return idx if distance <= 11 else None

    def _place(self, pos, index=None):
        point = self.mapToScene(pos)
        if index is None and not self.item.boundingRect().contains(point):
            return
        x = min(self.w-1, max(0, int(point.x()))) / max(1, self.w-1)
        y = min(self.h-1, max(0, int(point.y()))) / max(1, self.h-1)
        updated = list(self.points)
        if index is None:
            # A column can only have one horizon. A second click updates its height.
            updated = [p for p in updated if p[0] != x]
            updated.append((x, y))
        else:
            if any(p[0] == x and i != index for i, p in enumerate(updated)):
                return
            updated[index] = (x, y)
        self.set_points(tuple(updated), remember=index is None)

    def mousePressEvent(self, event):
        self.press = self.drag = None
        if self.overlay and not self.item.pixmap().isNull():
            pos = event.position().toPoint()
            i = self._hit(pos)
            if event.button() == Qt.MouseButton.RightButton:
                if i is not None:
                    self.set_points(self.points[:i] + self.points[i+1:])
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton:
                if i is not None:
                    self.drag = i
                    self.origin = pos
                    self.old = self.points
                    event.accept()
                    return
                self.press = pos
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self.drag is not None:
            if pos != self.origin or self.old != self.points:
                self._place(pos, self.drag)
            return
        if self.press is not None and (pos-self.press).manhattanLength() > 3:
            self.press = None
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        pos = event.position().toPoint()
        if self.drag is not None:
            if pos != self.origin:
                self._place(pos, self.drag)
            elif self.old != self.points:
                self.set_points(self.old, remember=False)
            self.drag = None
            if self.old != self.points:
                self.history.append(self.old)
                del self.history[:-100]
                self.edited.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if self.press is not None and (pos-self.press).manhattanLength() <= 3:
            self._place(pos)
        self.press = None

    def drawForeground(self, painter, rect):
        if not self.overlay or self.item.pixmap().isNull():
            return
        scale = self.transform().m11()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.boundary is not None:
            painter.setPen(QPen(QColor(0, 0, 0, 150), 3/scale))
            painter.drawPolyline(self.line)
            painter.setPen(QPen(QColor('#ffd478'), 1.55/scale))
            painter.drawPolyline(self.line)
        painter.setBrush(QColor('#76e3cd'))
        painter.setPen(QPen(QColor('#092332'), 1.5/scale))
        for i in range(len(self.points)):
            painter.drawEllipse(self._at(i), 4.8/scale, 4.8/scale)
        painter.restore()

    def one_to_one(self):
        center = self.mapToScene(self.viewport().rect().center())
        self.actual_size()
        if self.boundary is not None:
            x = min(self.w-1, max(0, int(center.x())))
            self.centerOn(x+.5, self.boundary[x]+.5)


class RidgeDialog(QDialog):
    def __init__(self, parent, path, points=(), stack=None):
        super().__init__(parent)
        self.path, self.stack = path, stack
        self.points = points
        self.closing = False
        self.setWindowTitle(('기존 스택 복구' if stack else '능선 확인·수정') + '  ·  ' + path.name)
        available = parent.screen().availableGeometry()
        self.resize(min(1180, available.width()-36), min(810, available.height()-60))
        self.view = RidgeView()
        self.view.edited.connect(self._updated)
        self.overlay = Check('능선 표시')
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self._overlay)
        self.undo = _button('실행 취소', self.view.undo, 'quiet', '최근 능선 편집 취소  Ctrl+Z')
        self.reset = _button('자동으로', lambda: self.view.set_points(()), 'quiet', '수동점을 지우고 자동 검출로 돌아갑니다.')
        self.zoom = _label('—')
        self.zoom.setMinimumWidth(40)
        self.view.zoomChanged.connect(lambda value: self.zoom.setText(f'{value:.0%}'))
        self.actual = _button('1:1', self.view.one_to_one, 'quiet', '사진 가운데의 능선을 원본 픽셀 크기로 확인합니다.')
        self.fit = _button('화면 맞춤', self.view.fit, 'quiet')
        self.note = _label('기준 원본에서 하늘과 지면을 찾는 중…', 'status', True)
        self.apply = _button('복구본 저장' if stack else '기준 사진으로 적용', self.accept, 'primary')
        self.cancel = _button('취소', self.reject, 'quiet')
        self.apply.setEnabled(False)
        self.view.setEnabled(False)
        for button in (self.undo, self.reset, self.overlay, self.actual, self.fit):
            button.setEnabled(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addLayout(_row(_label('기준 사진', 'heading'), self.overlay, self.undo, self.reset, None,
                               _button('−', lambda: self.view.zoom(.8), 'quiet'), self.zoom,
                               _button('＋', lambda: self.view.zoom(1.25), 'quiet'), self.actual, self.fit))
        if stack:
            text = f'원래 스택을 유지하고 지면을 복구합니다.  ·  새 폴더 위치  {parent.destination.text().strip()}'
        else:
            text = '적용하면 이 사진을 기준으로 고정하고 사진 유형을 ‘풍경 + 하늘’로 바꿉니다.'
            if any(parent.files[k] for k in ('darks', 'flats', 'biases')):
                text += ' 미리보기에는 보정 프레임을 적용하지 않습니다.'
        layout.addWidget(_label(text, 'muted', True))
        layout.addWidget(self.view, 1)
        layout.addWidget(_label('하늘과 맞닿는 가장 먼 능선을 확인하세요.   클릭으로 점 추가  ·  점 드래그로 수정  ·  우클릭으로 삭제  ·  휠 확대  ·  빈 곳 드래그로 이동', wrap=True))
        bar = _row(self.note, self.cancel, self.apply)
        bar.setStretch(0, 1)
        layout.addLayout(bar)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        QShortcut(QKeySequence.StandardKey.Undo, self, activated=self.view.undo)
        self.job = ReferenceJob(path)
        self.job.finished.connect(self._loaded)
        self.job.start()

    def _loaded(self):
        job, self.job = self.job, None
        job.deleteLater()
        if self.closing:
            super().reject()
            return
        if job.error or job.frame is None or job.frame.isNull():
            self.note.setText('기준 사진을 열 수 없습니다. ' + job.error)
            self.note.setStyleSheet('color:#ffab9f')
            return
        self.view.setEnabled(True)
        for button in (self.overlay, self.actual, self.fit):
            button.setEnabled(True)
        self.view.load(job.frame, job.auto, self.points)

    def _overlay(self, checked):
        self.view.overlay = checked
        self.view.viewport().update()

    def _updated(self):
        n = len(self.view.points)
        auto = self.view.auto is not None
        self.undo.setEnabled(bool(self.view.history))
        self.reset.setEnabled(bool(n))
        self.overlay.setChecked(True)
        self.apply.setEnabled(n >= 2 or (n == 0 and auto))
        if not auto:
            text = ('자동 검출이 어렵습니다. 양쪽 끝을 포함해 능선 전체에 점을 찍으세요.' if n < 2 else
                    f'수동 {n}점  ·  첫 점과 끝 점 바깥은 각 점의 높이로 이어집니다.')
        elif n == 1:
            text = '수정할 구간의 다른 쪽 끝에도 점을 찍으세요.'
        elif n >= 2:
            text = f'수동 {n}점  ·  양 끝점 사이를 수정하고 바깥은 자동선으로 부드럽게 연결합니다.'
        else:
            text = '자동 검출  ·  수정할 구간의 양 끝과 굴곡에 점을 찍으세요.'
        self.note.setText(text)

    def accept(self):
        if self.apply.isEnabled() and self.job is None:
            self.points = tuple(sorted(self.view.points))
            super().accept()

    def reject(self):
        if self.job is not None:
            self.closing = True
            self.job.requestInterruption()
            self.note.setText('미리보기 작업을 마치는 중…')
            return
        super().reject()
