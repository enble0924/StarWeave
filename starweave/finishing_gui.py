"""Staged display controls and an editable monotone transfer curve."""
import numpy as np
from PySide6.QtCore import Qt, QPointF, Signal
from PySide6.QtGui import QPainter, QPainterPath, QColor, QPen
from PySide6.QtWidgets import QWidget, QVBoxLayout, QButtonGroup
from . import finishing as fin
from .gui import Check, _button, _label, _rule, _row


class Curve(QWidget):
    changed = Signal()
    def __init__(self):
        super().__init__()
        self.setFixedHeight(128)
        self.setAccessibleName('배경 밝기 곡선')
        self.setToolTip('왼쪽 클릭으로 점 추가 · 드래그로 이동 · 오른쪽 클릭으로 삭제')
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.points = fin.IDENTITY
        self.index = None

    def loc(self,x,y):
        return QPointF(9.+x*(self.width()-18),9.+(1.-y)*(self.height()-18))

    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(),QColor('#090f1c'))
        p.setPen(QPen(QColor('#25364d'),1))
        for t in np.linspace(0.,1.,5):
            p.drawLine(self.loc(0,t),self.loc(1,t))
            p.drawLine(self.loc(t,0),self.loc(t,1))
        p.setPen(QPen(QColor('#768ca9'),1,Qt.PenStyle.DashLine))
        p.drawLine(self.loc(0,0),self.loc(1,1))
        p.setPen(QPen(QColor('#71e4d1'),2))
        path=QPainterPath(self.loc(0,0))
        xs=np.linspace(0.,1.,256)
        for x,y in zip(xs,fin.curve_values(self.points,xs)):
            path.lineTo(self.loc(x,y))
        p.drawPath(path)
        for i,(x,y) in enumerate(self.points):
            p.setBrush(QColor('#ffca80' if i==self.index else '#12263a'))
            p.drawEllipse(self.loc(x,y),4.,4.)
        p.end()

    def position(self,e):
        return ((e.position().x()-9)/(self.width()-18),1.-(e.position().y()-9)/(self.height()-18))

    def mousePressEvent(self,e):
        p=list(self.points)
        i=min(range(len(p)),key=lambda j:(self.loc(*p[j])-e.position()).manhattanLength())
        hit=(self.loc(*p[i])-e.position()).manhattanLength()<=12.
        if hit and i in (0,len(p)-1):
            return
        if e.button()==Qt.MouseButton.RightButton:
            if hit:
                del p[i]
                self.points=tuple(p)
                self.changed.emit()
                self.update()
        elif e.button()==Qt.MouseButton.LeftButton:
            if not hit:
                x,y=self.position(e)
                if len(p)>=16 or not .01<x<.99 or min(abs(x-t[0]) for t in p)<.01:
                    return
                i=next(j for j,t in enumerate(p) if t[0]>x)
                p.insert(i,(x,y))
                self.points=tuple(p)
            self.index=i
            self.mouseMoveEvent(e)

    def mouseMoveEvent(self,e):
        i=self.index
        if i is None:
            return
        p=list(self.points)
        x,y=self.position(e)
        margin=min(.01,(p[i+1][0]-p[i-1][0])*.45)
        p[i]=(max(p[i-1][0]+margin,min(p[i+1][0]-margin,x)),max(p[i-1][1],min(p[i+1][1],y)))
        self.points=tuple(p)
        self.changed.emit()
        self.update()

    def mouseReleaseEvent(self,e):
        self.index=None
        self.update()


class FinishingPanel(QWidget):
    requested=Signal(object)
    preview_changed=Signal()
    show_layer=Signal(int)
    inspect=Signal(object)
    def __init__(self,Parameter):
        super().__init__()
        self.active=None
        self.color=self.available=self.ready=False
        self.dirty=False
        self.values={}
        self.layer=0
        self.examples={}
        self.native=False
        layout=QVBoxLayout(self)
        layout.setContentsMargins(3,2,4,4)
        layout.setSpacing(5)
        self.apply=_button('설정 적용',lambda:self.requested.emit(self.options()),'link')
        self.undo=_button('되돌리기',self.revert,'quiet')
        self.clear=_button('해제',lambda:self.requested.emit(None),'quiet')
        self.auto=_button('권장값 적용',lambda:self.requested.emit(fin.recommended(self.color,self.available)),'link')
        layout.addLayout(_row(self.auto,self.apply,self.undo,self.clear,gap=3))
        self.note=_label('','muted',True)
        layout.addWidget(self.note)
        self.status=_label('','muted',True)
        layout.addWidget(self.status)
        layers=QButtonGroup(self)
        self.buttons=[]
        for i,text in enumerate(('전체','배경만','별만')):
            b=_button(text,lambda _,k=i:self.select(k),'link')
            b.setCheckable(True)
            layers.addButton(b,i)
            self.buttons.append(b)
        self.buttons[0].setChecked(True)
        layout.addLayout(_row(*self.buttons))
        def add(key,title,value=0,maximum=100,minimum=0):
            v=Parameter(title,minimum,maximum,value,digits=0)
            v.spin.setSuffix(' %')
            v.spin.setSingleStep(1.)
            v.label.setFixedWidth(82)
            v.changed.connect(self.changed)
            layout.addWidget(v)
            self.values[key]=v
        layout.addWidget(_rule())
        add('camera','센서 → sRGB')
        self.sensor_hint=_label('','muted',True)
        layout.addWidget(self.sensor_hint)
        add('vignette','모서리 보정')
        self.values['vignette'].setToolTip('검증용 하늘 표본에서 편차가 줄어드는 경우에만 적용합니다.')
        self.separate=Check('별 분리  ·  FITS와 TIFF 레이어도 저장')
        self.separate.toggled.connect(self.changed)
        layout.addWidget(self.separate)
        self.jumps=[]
        for key,title in (('halo','후광 1:1'),('elongation','늘어진 별 1:1'),('full','전체 사진')):
            button=_button(title,lambda _,k=key:self.jump(k),'link')
            self.jumps.append(button)
        layout.addLayout(_row(*self.jumps,gap=4))
        add('halo','후광 분리',100)
        add('elongation','늘어진 별',100)
        self.values['halo'].setToolTip('포화된 중심과 주변 후광을 별 레이어에 포함할 강도입니다. 반사 성운이 약해지면 낮추세요.')
        self.values['elongation'].setToolTip('길게 늘어진 별과 비대칭 꼬리의 추가 분리 강도입니다. 별의 모양 자체는 바꾸지 않습니다.')
        add('stars','별 밝기',100,200)
        add('star_saturation','별 채도',100,200)
        layout.addWidget(_rule())
        self.target=_label('전체 곡선','section')
        self.curves=[fin.IDENTITY,fin.IDENTITY]
        self.curve_index=0
        self.switches=[]
        group=QButtonGroup(self)
        for i,title in enumerate(('밝기','채도')):
            btn=_button(title,lambda _,k=i:self.switch(k),'link')
            btn.setCheckable(True)
            group.addButton(btn,i)
            self.switches.append(btn)
        self.switches[0].setChecked(True)
        layout.addLayout(_row(self.target,None,*self.switches,_button('직선으로',self.reset_curve,'quiet'),gap=3))
        self.curve=Curve()
        self.curve.changed.connect(self.changed)
        layout.addWidget(self.curve)
        layout.addWidget(_label('클릭해 점 추가  ·  드래그 이동  ·  우클릭 삭제'))
        add('saturation','채도',100,200)
        add('green','녹색 억제')
        self.values['green'].setToolTip('SCNR · 밝기를 유지하고 적색과 청색의 평균을 넘는 녹색을 줄입니다.')
        add('local','국소 대비')
        self.values['local'].setToolTip('밝기 차이를 제한하는 국소 히스토그램 평활화입니다.')
        add('scale','영역 크기',12,50,3)
        self.values['scale'].setToolTip('사진의 긴 변에 대한 비율입니다. 작을수록 작은 구조에 반응합니다.')
        layout.addStretch(1)
        self.sync(None)

    def revert(self):
        self.sync(self.active)
        self.preview_changed.emit()
        self.select(0)

    def switch(self,i):
        self.curves[self.curve_index]=self.curve.points
        self.curve_index=i
        self.switches[i].setChecked(True)
        self.curve.index=None
        self.curve.points=self.curves[i]
        self.curve.setAccessibleName('채도 곡선' if i else '밝기 곡선')
        self.curve.update()

    def reset_curve(self):
        self.curve.points=fin.IDENTITY
        self.curve.update()
        self.changed()

    def select(self,i):
        self.layer=i
        self.buttons[i].setChecked(True)
        self.show_layer.emit(i)

    def jump(self,key):
        if key=='full':
            self.inspect.emit(None)
        elif key in self.examples:
            self.select(1)
            self.inspect.emit(self.examples[key])

    def options(self):
        values={k:v.spin.value()/100. for k,v in self.values.items()}
        values['scale']=int(self.values['scale'].spin.value())
        self.curves[self.curve_index]=self.curve.points
        return fin.Settings(separate=self.separate.isChecked(),curve=self.curves[0],sat_curve=self.curves[1],**values)

    def sync(self,value):
        self.active=value
        options=value or fin.Settings()
        for k,v in self.values.items():
            v.set_value(getattr(options,k)*(1 if k=='scale' else 100))
        self.separate.blockSignals(True)
        self.separate.setChecked(options.separate)
        self.separate.blockSignals(False)
        self.curves=[options.curve,options.sat_curve]
        self.curve.index=None
        self.curve.points=self.curves[self.curve_index]
        self.curve.update()
        self.layer=0
        self.buttons[0].setChecked(True)
        self.dirty=False
        self.refresh()

    def changed(self,*_):
        self.dirty=self.options()!=(self.active or fin.Settings())
        self.refresh()
        self.preview_changed.emit()

    def state(self,ready,color,spec,native=False):
        self.ready=ready
        self.native=native
        self.available=bool(spec)
        self.color=color
        self.sensor_hint.setText(('센서 응답  ·  '+spec[0].split(':',1)[-1]) if spec else
                                 '실측 센서로 SPCC를 실행하면 활성화됩니다.' if color else '흑백 사진에서는 밝기만 조절합니다.')
        self.refresh()

    def refresh(self):
        self.apply.setEnabled(self.ready and self.dirty)
        self.auto.setEnabled(self.ready)
        self.undo.setEnabled(self.ready and self.dirty)
        self.clear.setEnabled(self.ready and self.active is not None)
        self.values['camera'].setEnabled(self.available)
        sep=self.separate.isChecked()
        self.target.setText('배경 곡선' if sep else '전체 곡선')
        self.switches[1].setEnabled(self.color)
        if not self.color and self.curve_index==1:
            self.switch(0)
        self.values['stars'].setEnabled(sep)
        for key in ('halo','elongation'):
            self.values[key].setEnabled(sep)
            self.values[key].setVisible(sep)
        for btn,key in zip(self.jumps,('halo','elongation','full')):
            btn.setVisible(sep or self.native)
            btn.setEnabled(self.ready and (self.native if key=='full' else key in self.examples))
            btn.setToolTip('원본 크기로 분리한 배경을 확인합니다.' if key in self.examples else
                           '전체 화면으로 돌아갑니다.' if key=='full' else '현재 결과에서 확인할 대상이 없습니다.')
        self.values['star_saturation'].setEnabled(sep and self.color)
        self.values['saturation'].setEnabled(self.color)
        self.values['green'].setEnabled(self.color)
        for b in self.buttons[1:]:
            b.setEnabled(bool(self.active and self.active.separate))
        self.note.setText('실시간 미리보기  ·  저장 전 설정 적용을 누르세요.' if self.dirty else
                          '마무리 적용됨  ·  두 번 클릭해 원본 크기 보기' if self.active else
                          '슬라이더와 곡선은 움직이는 동안 미리 봅니다.')
        self.note.setStyleSheet('color:#ffca80' if self.dirty else '')

    def present(self,value,info):
        if value!=self.active:
            self.sync(value)
        parts=[]
        self.examples={}
        if 'separation' in info:
            result=info['separation']
            parts.append(f"기본 후보 {result['stars']:,}개")
            for key,title,stages in (('halo','후광·중심',('halos','cores')),('elongation','늘어짐',('elongated',))):
                count=sum(result.get(k,{}).get('count',0) for k in stages)
                parts.append(f'{title} {count:,}건')
                for stage in stages:
                    example=result.get(stage,{}).get('example')
                    if example is not None:
                        self.examples[key]=example
                        break
            if not value.halo and not value.elongation:
                parts.append('기본 분리만 적용')
            if result['stars']<8 and not self.examples:
                parts.append('별이 적게 검출됐습니다. 별만 보기로 확인하세요.')
        if 'vignette' in info:
            model=info['vignette']
            parts.append('모서리 보정 적용' if model['reliable'] else model['warning'])
        if 'camera_warning' in info:
            parts.append(info['camera_warning'])
        self.status.setText('  ·  '.join(parts))
        self.status.setVisible(bool(parts))
        self.refresh()
