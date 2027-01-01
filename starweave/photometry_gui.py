"""Photometry controls. Only the explicit run buttons can request catalogue access."""
from pathlib import Path
import math

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QLineEdit, QSizePolicy, QVBoxLayout, QWidget

from .gui import Check, Choice, _box, _button, _label, _row, _rule


class PhotometryPanel(QWidget):
    requested = Signal(bool)
    save_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName('settings')
        self.catalog = None
        self.measured = None
        box = QVBoxLayout(self)
        box.setContentsMargins(4, 4, 4, 4)
        box.setSpacing(6)
        box.addLayout(_row(_label('중심 좌표와 가로 시야', 'heading'), None,
                           _button('자동', self.clear_hint, 'quiet', '입력한 좌표를 비우고 자동 탐색합니다.')))
        self.ra = QLineEdit()
        self.dec = QLineEdit()
        self.fov = QLineEdit()
        for field, label, tip in ((self.ra, 'RA (°)', '중심 적경  ·  0도 이상 360도 미만'),
                                  (self.dec, 'Dec (°)', '중심 적위  ·  −90도부터 +90도'),
                                  (self.fov, '가로 시야 (°)', '사진 가로 방향의 전체 화각을 도 단위로 입력하세요.')):
            field.setPlaceholderText(label)
            field.setAccessibleName(label)
            field.setToolTip(tip)
            field.setMinimumWidth(35)
        box.addLayout(_row(self.ra, self.dec, self.fov, gap=4))
        box.addWidget(_label('비워 두면 자동 탐색합니다. 실패하면 대략적인 값 세 개를 도 단위로 입력하세요.', 'muted', True))
        box.addWidget(_rule())
        self.local = _button('NPZ 선택', self.choose_catalog, 'quiet',
                             '컴퓨터의 별 카탈로그를 사용합니다. SPCC에는 별별 스펙트럼이 필요합니다.')
        self.catalog_label = _label('로컬 카탈로그 · 캐시')
        self.catalog_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.clear_catalog = _button('×', lambda: self.set_catalog(None), 'quiet', '로컬 카탈로그 선택 해제')
        self.clear_catalog.hide()
        row = _row(self.catalog_label, self.local, self.clear_catalog, gap=3)
        row.setStretch(0, 1)
        box.addLayout(row)
        self.online = Check('Gaia 온라인 조회 허용  ·  ESA / Zenodo')
        self.online.setToolTip('ESA에는 하늘 좌표와 시야만 전송하고 Zenodo에서는 필요한 카탈로그 구간을 받습니다.')
        box.addWidget(self.online)
        box.addWidget(_label('허용 시 ESA에 하늘 좌표·시야만 보내고 Zenodo에서 별 목록을 받습니다. 사진과 촬영 위치는 보내지 않습니다.', 'muted', True))
        self.solve = _button('좌표 풀기', lambda: self.requested.emit(False), 'link',
                             '별의 위치를 대조해 사진의 하늘 좌표(WCS)를 계산합니다.')
        box.addWidget(self.solve)
        box.addWidget(_rule())
        self.profile = Choice()
        self.white = Choice()
        self.loaded = False
        for title, combo in (('RGB 응답', self.profile), ('백색 기준', self.white)):
            combo.setAccessibleName(title)
            combo.setSizeAdjustPolicy(Choice.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(6)
            combo.currentIndexChanged.connect(self._pending_profile)
            label = _label(title, 'section')
            label.setFixedWidth(61)
            box.addLayout(_row(label, combo))
        self.profile.setToolTip('카메라와 필터의 분광 응답에 가까운 항목을 선택하세요. 기본 RGB는 근사 모델입니다.')
        self.white.setToolTip('색 균형에서 무채색으로 표현할 기준 스펙트럼을 고릅니다.')
        self.calibrate = _button('SPCC 실행', lambda: self.requested.emit(True), 'link',
                                 '하늘 좌표와 별의 스펙트럼으로 RGB 배율을 구해 적용합니다.')
        self.calibrate_tip = self.calibrate.toolTip()
        self.history_warning = ''
        box.addWidget(self.calibrate)
        box.addStretch()

        # Keep the result alongside the photograph, even when the settings scroll.
        self.details, result = _box('settings', 0, 3)
        self.positions = _label('사진을 열고 좌표를 풀거나 SPCC를 바로 실행하세요.', 'section')
        self.calibration = _label('측광이 어려우면 색 보정 탭에서 자동·수동 배율을 사용하세요.', 'muted', True)
        self.positions.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        result.addWidget(self.positions)
        result.addWidget(self.calibration)
        self.apply = Check('SPCC 색 균형 적용')
        self.apply.setToolTip('끄면 색 보정 탭의 상대 별 색 균형 또는 수동 배율을 사용합니다.')
        self.overlay = _button('대조한 별 표시', self._overlay_caption, 'link')
        self.overlay.setCheckable(True)
        self.save_wcs = _button('좌표만 저장', self.save_requested.emit, 'link',
                                '현재 입력 사진에 좌표만 기록한 solved.fits와 대조한 별 목록을 새 폴더에 저장합니다. '
                                '색 보정과 히스토그램 조절은 적용하지 않습니다.')
        result.addLayout(_row(self.apply, None, self.overlay, self.save_wcs))
        self.details.hide()

    def _pending_profile(self):
        pending = self.measured and self.measured != (self.profile.currentData(), self.white.currentData())
        self.calibrate.setText('선택한 기준으로 SPCC 다시 실행' if pending else 'SPCC 실행')

    def _overlay_caption(self):
        self.overlay.setText('별 표시 끄기' if self.overlay.isChecked() else '대조한 별 표시')

    def load_profiles(self, camera=None):
        from . import spcc
        if not self.loaded:
            for combo, options in ((self.profile, spcc.profiles()), (self.white, spcc.whites())):
                for key, label in options.items():
                    combo.addItem(label, key)
                    combo.setItemData(combo.count()-1, label, Qt.ItemDataRole.ToolTipRole)
            self.loaded = True
        if camera:
            self.profile.setCurrentIndex(max(0,self.profile.findData(spcc.suggest_profile(camera))))

    def clear_hint(self):
        for field in (self.ra, self.dec, self.fov):
            field.clear()

    def set_history(self, nonlinear):
        self.history_warning = ('이미 밝기를 변환한 사진입니다. 좌표 풀기는 가능합니다. SPCC는 선형 원본에서 실행하세요.'
                                if nonlinear else '')
        steps = ', '.join(map(str,nonlinear)) if isinstance(nonlinear,(list,tuple)) else str(nonlinear or '')
        self.calibrate.setToolTip(f'{self.history_warning}\n처리 이력  ·  {steps}' if nonlinear else self.calibrate_tip)

    def reset(self):
        self.set_history(False)
        self.measured = None
        self._pending_profile()
        self.clear_hint()
        self.online.setChecked(False)
        self.set_catalog(None)
        self.overlay.setChecked(False)
        self._overlay_caption()
        self.profile.setCurrentIndex(0)
        self.white.setCurrentIndex(0)
        self.positions.setText('좌표 풀기와 SPCC는 버튼을 눌렀을 때만 실행합니다.')
        self.positions.setToolTip('')
        self.calibration.setText('측광이 어려우면 색 보정 탭에서 자동·수동 배율을 사용하세요.')
        self.calibration.setToolTip('')

    def choose_catalog(self):
        name, _ = QFileDialog.getOpenFileName(self, '로컬 별 카탈로그 선택', '', '별 카탈로그 (*.npz)')
        if name:
            self.set_catalog(Path(name))

    def set_catalog(self, path):
        self.catalog = Path(path) if path else None
        self.catalog_label.setText(self.catalog.name if self.catalog else '로컬 카탈로그 · 캐시')
        self.catalog_label.setToolTip(str(self.catalog) if self.catalog else '')
        self.clear_catalog.setVisible(bool(self.catalog))

    def request(self, calibrate):
        if calibrate and self.history_warning:
            raise ValueError(self.history_warning)
        values = [e.text().strip().replace('−', '-').replace('°', '') for e in (self.ra, self.dec, self.fov)]
        hint = None
        if any(values):
            try:
                ra, dec, width = map(float, values)
            except ValueError as exc:
                raise ValueError('적경, 적위, 가로 시야를 모두 숫자로 입력하거나 ‘자동’을 누르세요.') from exc
            if not (all(map(math.isfinite, (ra, dec, width))) and 0 <= ra < 360
                    and -90 <= dec <= 90 and .01 <= width < 155):
                raise ValueError('적경 0° 이상 360° 미만, 적위 ±90° 이내, 가로 시야 0.01° 이상 155° 미만으로 입력하세요.')
            hint = dict(ra=ra, dec=dec, fov=width)
        if self.catalog and not self.catalog.is_file():
            raise ValueError('선택한 카탈로그 파일을 찾을 수 없습니다. 다른 파일을 선택하거나 선택을 해제하세요.')
        return dict(calibrate=calibrate, online=self.online.isChecked(), hint=hint, catalog=self.catalog,
                    profile=self.profile.currentData(), white=self.white.currentData())

    def set_state(self, plan, ready, rgb, applied):
        solution = plan.solution if plan is not None else None
        measurement = plan.spcc if plan is not None else None
        self.solve.setEnabled(ready)
        self.calibrate.setEnabled(ready and rgb and not self.history_warning)
        self.apply.blockSignals(True)
        self.apply.setChecked(applied)
        self.apply.blockSignals(False)
        self.apply.setEnabled(ready and measurement is not None and rgb)
        self.overlay.setEnabled(ready and solution is not None)
        self.save_wcs.setEnabled(ready and solution is not None)

    def present(self, plan, rgb):
        solution, measure = plan.solution, plan.spcc
        warning = plan.info.get('spcc_warning') or self.history_warning or plan.info.get('wcs_warning')
        self.calibration.setStyleSheet('color:#ffb49b' if warning else '')
        self.measured = ((plan.info.get('spcc_profile'),plan.info.get('spcc_white')) if measure is not None else None)
        self._pending_profile()
        if solution is not None:
            info = solution.info
            text = (f"RA {info['ra']:.4f}°  ·  Dec {info['dec']:+.4f}°  ·  시야 {info['fov']:.3f}°"
                    f"  ·  {info['matches']}개 일치  ·  RMS {info['rms_px']:.2f} px")
            self.positions.setText(text)
            self.positions.setToolTip(text + '\n' + str(info.get('method', '')) +
                                      ('\n' + str(plan.info['wcs_warning']) if plan.info.get('wcs_warning') else ''))
        else:
            self.positions.setText('좌표를 풀거나 SPCC를 바로 실행하세요.')
            self.positions.setToolTip('')
            self.overlay.setChecked(False)
            self._overlay_caption()
        if measure is not None and not warning:
            info = measure.info
            gains = '    '.join(f'{c} {v:.3f}' for c,v in zip('RGB', measure.gains))
            text = f"SPCC  ·  별 {info['matches']}개  ·  {gains}"
            self.calibration.setText(text)
            tooltip = f"{info['profile']}  ·  {info['white']}\n{info['method']}"
            if 'scatter_mag' in info:
                tooltip += f"\n색 잔차 산포 {info['scatter_mag']:.3f} 등급"
            if 'held_out_before_mag' in info:
                tooltip += (f"\n검증용 별 {info['held_out']}개 · 중앙 색 오차 "
                            f"{info['held_out_before_mag']:.3f} → {info['held_out_median_mag']:.3f} 등급")
            self.calibration.setToolTip(text+'\n'+tooltip)
        else:
            text = warning or ('별의 스펙트럼으로 색을 조절하려면 SPCC를 실행하세요.'
                               if rgb else '흑백 사진은 하늘 좌표만 계산할 수 있습니다.')
            self.calibration.setText(text if len(text)<74 else text[:72]+'…')
            self.calibration.setToolTip(text)

    def restore_profile(self, plan):
        if plan.spcc is None:
            return
        for name, combo in (('spcc_profile', self.profile), ('spcc_white', self.white)):
            index = combo.findData(plan.info.get(name))
            if index >= 0:
                combo.setCurrentIndex(index)

    def points(self, plan, shape):
        match = plan.spcc or plan.solution
        if match is None:
            return None
        h,w = shape[:2]
        return (np.asarray(match.stars, dtype=float).reshape(-1,2)+.5)/[w,h]
