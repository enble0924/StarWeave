"""Staged noise and PSF controls. A slider never starts a full-frame job."""
from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGridLayout, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from . import restoration as rst
from .gui import Check, _box, _button, _label, _row, _rule


def _ellipse(node, scale):
    """All symbols in one diagram share a scale. Image y increases downwards."""
    image = QPixmap(56, 56)
    image.setDevicePixelRatio(2.)
    image.fill(Qt.GlobalColor.transparent)
    pen = QPen(QColor('#83ecd7'), 1.5)
    if node['confidence'] < .5:
        pen.setColor(QColor('#ffbd81'))
        pen.setStyle(Qt.PenStyle.DashLine)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(pen)
    fill = pen.color()
    fill.setAlpha(44)
    painter.setBrush(fill)
    painter.translate(14.,14.)
    painter.rotate(node['angle'])
    painter.drawEllipse(QPointF(), scale*node['major'], scale*node['minor'])
    painter.end()
    return QIcon(image)


class PsfField(QWidget):
    """Clickable samples of the applied model in image order."""
    selected = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.data = self.center = None
        self.cells = []
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(3)
        box.addLayout(_row(_label('적용한 PSF  ·  장축 × 단축 (px)', 'section'),
                           None, _label('클릭해 1:1 보기')))
        self.grid = QGridLayout()
        self.grid.setSpacing(2)
        box.addLayout(self.grid)
        self.legend = _label('점선은 별이 부족해 전체 PSF를 더 반영한 곳입니다.', 'muted', True)
        self.legend.setStyleSheet('color:#ffbd81')
        box.addWidget(self.legend)
        self.setStyleSheet("""
            QToolButton { background:#101828; color:#bcd1ed; font-size:11px;
                border:1px solid #243046; border-radius:4px; padding:0; }
            QToolButton:hover, QToolButton:focus { background:#23374b; border-color:#74c6be; }
            QToolButton:checked { background:#1b3841; border-color:#76e3cd; color:#acffef; }
        """)
        self.hide()

    def mark(self, center):
        self.center = center
        for cell in self.cells:
            cell.setChecked(cell.position == center)

    def present(self, data):
        if data is self.data:
            return
        self.data = data
        for cell in self.cells:
            self.grid.removeWidget(cell)
            cell.hide()
            cell.deleteLater()
        self.cells.clear()
        if not data or not data['nodes']:
            self.hide()
            return
        nodes = sorted(data['nodes'], key=lambda n:(n['y'],n['x']))
        scale = 12./max(n['major'] for n in nodes)
        for i,node in enumerate(nodes):
            cell = QToolButton()
            cell.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            cell.setFixedHeight(47)
            cell.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            cell.setCursor(Qt.CursorShape.PointingHandCursor)
            cell.setCheckable(True)
            cell.setIconSize(QSize(28,28))
            cell.setIcon(_ellipse(node,scale))
            cell.setText(f"{node['major']:.1f} × {node['minor']:.1f}")
            cell.position = node['x'],node['y']
            tip = (f"가로 {node['x']:.0%} · 세로 {node['y']:.0%}  ·  클릭해 원본 크기로 보기\n"
                   f"FWHM {node['major']:.2f} × {node['minor']:.2f} px  ·  "
                   f"장축 방향 {node['angle']%180:.0f}° (오른쪽에서 시계 방향)")
            if node['confidence'] < .5:
                tip += '\n이 위치는 측정 근거가 약해 전체 PSF를 더 반영했습니다.'
            cell.setAccessibleName(tip)
            cell.setToolTip(tip)
            cell.clicked.connect(lambda _,pos=cell.position:self._select(pos))
            self.grid.addWidget(cell,*divmod(i,data['cols']))
            self.cells.append(cell)
        self.mark(self.center)
        self.legend.setVisible(any(n['confidence'] < .5 for n in nodes))
        self.show()

    def _select(self, pos):
        # Only a successfully rendered crop should move the selection.
        self.mark(self.center)
        self.selected.emit(pos)


class RestorationPanel(QWidget):
    requested = Signal(object)
    magnify = Signal()
    inspect = Signal(object)
    compare_changed = Signal(bool)

    def __init__(self, parameter):
        super().__init__()
        self.setObjectName('settings')
        self.active = None
        self.ready = self.rgb = self.nonlinear = self.dirty = False
        self.measured = {}
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.setSpacing(6)
        self.recommended = _button('권장값으로 복원', self._recommended, 'link',
                                   '원형 복원과 코마 보정을 끄고 노이즈 감소와 위치별 PSF 선명도 복원을 적용합니다.')
        self.round_only = _button('별 모양만 복원', self._round_only, 'link',
                                  '노이즈 감소와 선명도 복원을 끄고 별 원형 복원만 100%로 적용합니다.')
        box.addLayout(_row(self.recommended, self.round_only))
        self.apply = _button('설정 적용', lambda: self.requested.emit(self.values()), 'link')
        self.remove = _button('복원 해제', lambda: self.requested.emit(None), 'quiet',
                              '기존 색 보정과 히스토그램 설정을 유지하고 복원만 끕니다.')
        self.revert = _button('되돌리기', lambda: self.sync(self.active), 'quiet', '적용하지 않은 조절을 취소합니다.')
        box.addLayout(_row(self.apply, self.revert, self.remove, gap=3))
        self.status = _label('', 'muted', True)
        box.addWidget(self.status)
        box.addWidget(_rule())
        self.example = _button('대표 별 1:1', self._inspect, 'link',
                               '복원한 별을 원본 크기로 봅니다. 복원 전 보기로 비교하세요.')
        box.addLayout(_row(_label('별 원형 복원', 'heading'), None, self.example))
        self.roundness = parameter('늘어짐', 0, 100, 0, digits=0)
        self.roundness.spin.setAccessibleName('별 원형 복원 강도')
        self.roundness.slider.setAccessibleName('별 원형 복원 강도')
        self.roundness.setToolTip('추적 오차나 렌즈 수차로 늘어진 별을 둥글게 조절합니다. 0%는 원형 복원을 끕니다.')
        box.addWidget(self.roundness)
        self.coma = parameter('코마 보정', 0, 100, 0, digits=0)
        self.coma.spin.setAccessibleName('코마 보정 강도')
        self.coma.slider.setAccessibleName('코마 보정 강도')
        self.coma.setToolTip('삼각형이나 부채꼴로 퍼진 별의 빛을 둥글게 재분배합니다. 0%에서는 끕니다.\n'
                             '기존 복원을 유지하려면 이 강도를 조절한 뒤 ‘설정 적용’을 누르세요.')
        box.addWidget(self.coma)
        self.coma_only = _button('코마만 복원', self._coma_only, 'link',
                                 '다른 선형 복원 설정을 끄고 코마 보정만 100% 적용합니다.')
        box.addLayout(_row(_label('삼각형·부채꼴 꼬리 완화','muted'),None,self.coma_only))
        self.round_report = _label('', 'muted', True)
        self.round_report.setToolTip('복원한 별의 장축 길이를 단축 길이로 나눈 비율의 중앙값입니다. 1이면 원형입니다.')
        box.addWidget(self.round_report)
        self.coma_report = _label('', 'muted', True)
        self.coma_report.setToolTip('보정한 별의 꼬리가 한쪽 또는 세 방향으로 퍼진 정도의 중앙값입니다.\n'
                                    '0에 가까울수록 대칭에 가깝습니다. 포화되거나 겹친 별은 일부 보류합니다.')
        box.addWidget(self.coma_report)
        box.addWidget(_rule())
        box.addWidget(_label('노이즈 감소', 'heading'))
        self.luma = parameter('밝기', 0, 100, 55, digits=0)
        self.chroma = parameter('색상', 0, 100, 70, digits=0)
        box.addWidget(self.luma)
        box.addWidget(self.chroma)
        box.addWidget(_rule())
        self.auto_psf = Check('PSF 자동 측정')
        self.auto_psf.setToolTip('사진 속 별의 퍼짐을 측정합니다. 끄면 입력한 FWHM을 사진 전체에 적용합니다.')
        self.spatial = Check('위치별 PSF')
        self.spatial.setToolTip('중앙과 가장자리의 별 폭과 늘어진 방향을 따로 측정합니다. 끄면 사진 전체에 하나의 원형 PSF를 사용합니다.')
        box.addLayout(_row(_label('선명도 복원', 'heading'), None, self.auto_psf, self.spatial))
        self.detail = parameter('강도', 0, 100, 45, digits=0)
        self.fwhm = parameter('FWHM', 1, 12, 3, digits=2)
        self.iterations = parameter('반복 횟수', 1, 25, 8, digits=0)
        self.fwhm.spin.setSuffix(' px')
        self.fwhm.setToolTip('별 중심 밝기의 절반에서 잰 별의 폭입니다. 위치별 PSF에서는 대표 폭을 원본 픽셀로 표시합니다.')
        self.iterations.setToolTip('횟수가 많아지면 별 주변에 테두리나 노이즈가 생길 수 있습니다.')
        for control in (self.detail, self.fwhm, self.iterations):
            box.addWidget(control)
        for control in (self.luma, self.chroma, self.detail, self.iterations, self.fwhm, self.roundness, self.coma):
            if control is not self.fwhm:
                control.spin.setSingleStep(1)
            if control in (self.luma, self.chroma, self.detail, self.roundness, self.coma):
                control.spin.setSuffix(' %')
                control.slider.setPageStep(5)
            control.changed.connect(self._edit)
        self.auto_psf.toggled.connect(self._edit)
        self.spatial.toggled.connect(self._edit)
        self.field = PsfField()
        box.addWidget(self.field)
        box.addStretch()

        self.details, row = _box('settings', 0, 4)
        self.native = _button('원본 1:1', self.magnify.emit, 'link',
                              '중앙 부분을 원본 해상도로 봅니다. 사진을 두 번 클릭해 위치를 고를 수 있습니다.')
        self.compare = _button('복원 전 보기', self._compare, 'link',
                               '동일한 색과 밝기에서 복원 전후만 비교합니다. 저장할 이미지에는 영향을 주지 않습니다.')
        self.compare.setCheckable(True)
        self.metrics = _label('사진을 두 번 클릭하면 해당 부분을 원본 크기로 봅니다.', 'muted', True)
        line = _row(self.native, self.compare, self.metrics)
        line.setStretch(2, 1)
        row.addLayout(line)
        self.details.hide()
        self.sync(None)

    def _compare(self):
        self.compare_changed.emit(self.compare.isChecked())

    def _recommended(self):
        self.requested.emit(rst.Settings())

    def _round_only(self):
        self.requested.emit(rst.Settings(luma=0., chroma=0., strength=0., roundness=1.))

    def _coma_only(self):
        self.requested.emit(rst.Settings(luma=0., chroma=0., strength=0., coma=1.))

    def rounding(self):
        # Both the canvas and the 1:1 button use the same selected example.
        if not self.active:
            return {}
        tails = (self.measured.get('coma') or {}) if self.active.coma else {}
        regular = (self.measured.get('rounding') or {}) if self.active.roundness else {}
        return tails if tails.get('count') else regular or tails

    def _inspect(self):
        point = self.rounding().get('example')
        if point is not None:
            self.inspect.emit(point)

    def values(self):
        return rst.Settings(luma=self.luma.spin.value()/100, chroma=self.chroma.spin.value()/100,
                            strength=self.detail.spin.value()/100, iterations=int(self.iterations.spin.value()),
                            fwhm=0. if self.auto_psf.isChecked() else self.fwhm.spin.value(),
                            spatial=self.spatial.isChecked(), roundness=self.roundness.spin.value()/100,
                            coma=self.coma.spin.value()/100)

    def sync(self, settings, info=None):
        self.active = settings
        if info is not None:
            self.measured = info
        s = settings or rst.Settings()
        for control, value in ((self.luma, s.luma*100), (self.chroma, s.chroma*100),
                               (self.detail, s.strength*100), (self.iterations, s.iterations),
                               (self.roundness, s.roundness*100), (self.coma, s.coma*100),
                               (self.fwhm, s.fwhm or self.measured.get('fwhm') or 3.)):
            control.set_value(value)
        for control,value in ((self.auto_psf,not s.fwhm),(self.spatial,s.spatial)):
            control.blockSignals(True)
            control.setChecked(value)
            control.blockSignals(False)
        self.baseline = self.values()
        self._edit()

    def _edit(self):
        self.dirty = self.values() != self.baseline
        self._refresh()

    def _refresh(self):
        allowed = self.ready and not self.nonlinear
        for control in (self.luma, self.detail, self.recommended, self.round_only, self.roundness,
                        self.coma, self.coma_only):
            control.setEnabled(allowed)
        self.chroma.setEnabled(allowed and self.rgb)
        sharp = allowed and self.detail.spin.value() > 0
        self.fwhm.setEnabled(sharp and not self.auto_psf.isChecked())
        self.iterations.setEnabled(sharp)
        self.auto_psf.setEnabled(sharp)
        self.spatial.setEnabled(sharp and self.auto_psf.isChecked())
        useful = (sharp or self.roundness.spin.value()>0 or self.coma.spin.value()>0 or self.luma.spin.value()>0
                  or (self.rgb and self.chroma.spin.value()>0))
        self.apply.setEnabled(bool(allowed and useful and (self.dirty or self.active is None)))
        self.remove.setEnabled(self.ready and self.active is not None)
        self.revert.setEnabled(self.ready and self.dirty)
        self.native.setEnabled(self.ready)
        self.compare.setEnabled(self.ready and self.active is not None)
        self.field.present(self.measured.get('field') if self.active and self.measured.get('spatial') else None)
        self.field.setEnabled(self.ready)
        shape = self.rounding()
        self.example.setEnabled(bool(allowed and shape.get('count') and shape.get('example') is not None))
        tails = self.measured.get('coma') if self.active and self.active.coma else None
        self.coma_report.setVisible(bool(tails))
        if tails:
            count = tails.get('count', 0)
            report = f'코마 {count:,}개 보정' if count else '코마 보정 대상이 없습니다.'
            if count and tails.get('before') is not None and tails.get('after') is not None:
                report += f"  ·  비대칭 {tails['before']:.2f} → {tails['after']:.2f}"
            self.coma_report.setText(report)
            self.coma_report.setStyleSheet('color:#76e3cd' if count else 'color:#ffb49b')
        shape = self.measured.get('rounding') if self.active and self.active.roundness else {}
        self.round_report.setVisible(bool(shape))
        if shape:
            count = shape.get('count', 0)
            report = f'별 {count:,}개 복원' if count else '복원할 별을 찾지 못했습니다.'
            if count and shape.get('before') is not None and shape.get('after') is not None:
                report += f"  ·  추정 장단축비 {shape['before']:.2f} → {shape['after']:.2f}"
            self.round_report.setText(report)
            self.round_report.setStyleSheet('color:#76e3cd' if count else 'color:#ffb49b')
        warning = self.measured.get('warning') if self.active else ''
        warning = warning or self.rounding().get('warning')
        if self.nonlinear:
            text = '밝기 변환 이력이 있습니다. 복원에는 변환 전 선형 사진을 사용하세요.'
        elif not useful:
            text = '강도가 0입니다. 끄려면 ‘복원 해제’를 누르세요.'
        elif self.dirty:
            text = '변경한 값을 반영하려면 ‘설정 적용’을 누르세요.'
        elif warning:
            text = str(warning)
        elif self.active is not None:
            if self.measured.get('spatial'):
                text = '위치별 PSF 적용  ·  아래는 사진의 대표 위치입니다.'
            elif self.measured.get('deconvolved'):
                text = '사진 전체에 하나의 PSF를 적용했습니다.'
            elif self.active.roundness or self.active.coma:
                text = ('노이즈 감소도 적용했습니다.' if self.active.luma or (self.rgb and self.active.chroma)
                        else '‘대표 별 1:1’로 복원한 별을 확인하세요.' if self.rounding().get('example') is not None
                        else '사진을 두 번 클릭해 원본 크기로 확인하세요.')
            else:
                text = '노이즈 감소만 적용했습니다.'
        else:
            text = '권장값은 노이즈 감소와 선명도 복원에 적용됩니다.'
        self.status.setText(text)
        self.status.setStyleSheet('color:#ffb49b' if warning or self.nonlinear or self.dirty else '')

    def state(self, ready, rgb, nonlinear, native):
        self.ready, self.rgb, self.nonlinear = ready, rgb, nonlinear
        self.native.setText('전체 사진' if native else '원본 1:1')
        self._refresh()

    def show_before(self, before):
        self.compare.setChecked(before)
        self.compare.setText('복원 후 보기' if before else '복원 전 보기')
        info = self.measured
        if self.active is None:
            self.metrics.setText('사진을 두 번 클릭하면 해당 부분을 원본 크기로 봅니다.')
        else:
            items = ['복원 전' if before else '복원 후']
            if info.get('deconvolved'):
                items.append('위치별 PSF' if info.get('spatial') else '단일 PSF')
            if info.get('fwhm'):
                key = '대표 폭' if info.get('spatial') else 'FWHM'
                items.append(f"{key} {info['fwhm']:.2f} px")
            if info.get('stars'):
                items.append(f"별 {info['stars']}개")
            if self.active.roundness:
                items.append(f'별 원형 복원 {self.active.roundness:.0%}' if (info.get('rounding') or {}).get('count') else '원형 복원 보류')
            if self.active.coma:
                items.append(f'코마 보정 {self.active.coma:.0%}' if (info.get('coma') or {}).get('count') else '코마 보정 보류')
            elif not self.active.roundness and not info.get('deconvolved'):
                items.append('노이즈 감소만 적용')
            self.metrics.setText('  ·  '.join(items))
        noise = info.get('noise')
        self.metrics.setToolTip(f'입력 노이즈 추정치  {noise:.5g}' if noise is not None else '')
