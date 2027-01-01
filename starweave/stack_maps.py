"""Inspect the coverage, rejection and foreground maps saved by the stacker."""
from dataclasses import dataclass

import numpy as np
from astropy.io import fits
from PySide6.QtCore import Qt,Signal
from PySide6.QtGui import QImage,QPixmap,QPainterPath,QPen,QColor
from PySide6.QtWidgets import QDialog,QVBoxLayout,QButtonGroup,QMessageBox

from .gui import Viewer, Check, _button, _row, _label


@dataclass
class Maps:
    used: int
    coverage: np.ndarray
    rejected: np.ndarray
    trails: np.ndarray | None
    ridge: np.ndarray | None = None
    foreground: np.ndarray | None = None

    @classmethod
    def read(cls, hdus):
        head=hdus[0].header
        used=int(head.get('NCOMBINE',0))
        shape=hdus[0].shape[-2:]
        if not 1<=used<=2**31-1 or len(shape)!=2:
            raise ValueError('합산 장수 또는 영상 크기를 확인하세요.')
        def layer(key):
            if key not in hdus or hdus[key].shape!=shape or hdus[key].header.get('BITPIX')!=32:
                raise ValueError('합산 장수와 제외 기록이 있는 stack.fits를 선택하세요.')
            return hdus[key].data
        coverage=layer('COVERAGE')
        rejected=layer('REJECTED')
        trails=layer('TRAILS') if 'TRAILS' in hdus else None
        line=None
        if 'SKYLINE' in hdus and hdus['SKYLINE'].shape==(shape[1],):
            y=hdus['SKYLINE'].data
            if np.isfinite(y).all() and y.min()>=0 and y.max()<shape[0]:
                line=y
        # Coverage == 1 also occurs at the edges of the field and on the ground.
        # Only the dedicated mask identifies objects locked above the skyline.
        foreground=None
        if 'FOREGROUND' in hdus:
            mask=hdus['FOREGROUND']
            if (mask.shape==shape and mask.header.get('BITPIX')==8 and
                    mask.header.get('BSCALE',1)==1 and mask.header.get('BZERO',0)==0):
                data=mask.data
                if data.dtype==np.uint8 and data.size and data.max()<=1:
                    foreground=data
        return cls(used,coverage,rejected,trails,line,foreground)

    def counts(self,x,y):
        count=int(self.coverage[y,x])
        reject=int(self.rejected[y,x])
        trail=int(self.trails[y,x]) if self.trails is not None else 0
        return count,count-reject,reject,trail

    def render(self,index):
        # Native pixels ensure a single bad column is not lost to resampling.
        if index==3:
            if self.foreground is None:
                raise ValueError('이 스택에 나무·건물 고정 지도가 없습니다.')
            return self.foreground*254
        out=np.empty(self.coverage.shape,np.uint8)
        for top in range(0,len(out),192):
            sl=slice(top,top+192)
            c=self.coverage[sl].astype('f')
            r=self.rejected[sl]
            if index==0:
                v=np.sqrt(np.maximum(c-r,0)/self.used)
            else:
                n=r if index==1 else self.trails[sl]
                v=np.sqrt(n/np.maximum(c,1.))
            out[sl]=np.rint(np.clip(v,0.,1.)*253)+1
            out[sl][c<=0]=0
        return out


class MapViewer(Viewer):
    at=Signal(int,int)

    def mouseMoveEvent(self,event):
        super().mouseMoveEvent(event)
        p=self.mapToScene(event.position().toPoint())
        self.at.emit(int(np.floor(p.x())),int(np.floor(p.y())))


def _palette(index):
    colors=[(10,16,30),(28,93,116),(112,244,215)] if index in (0,3) else [
        (10,16,30),(178,63,65),(255,219,110)]
    ramp=np.array([np.interp(np.arange(256),[1,96,254],k) for k in zip(*colors)]).T
    ramp[0]=[0,0,0]
    return [QColor(*map(int,rgb)).rgb() for rgb in ramp]


class MapDialog(QDialog):
    def __init__(self,parent,maps):
        super().__init__(parent)
        self.maps=maps
        self.setWindowTitle('합산 지도  ·  StarWeave')
        self.resize(1024,705)
        layout=QVBoxLayout(self)
        tabs=QButtonGroup(self)
        controls=[]
        for i,title in enumerate(('사용 장수','제외 비율','궤적 제외','나무·건물 고정')):
            b=_button(title,lambda checked,k=i:self.show_map(k),'segment')
            b.setCheckable(True)
            if i==2:
                b.setEnabled(maps.trails is not None)
            elif i==3:
                b.setEnabled(maps.foreground is not None)
                b.setToolTip('능선 위에서 기준 사진으로 고정한 영역만 표시합니다.' if b.isEnabled() else
                             '이 파일에 고정 지도가 없습니다. 풍경 사진에서 ‘나무·건물 고정’을 켜고 새로 스태킹하세요.')
            controls.append(b)
            tabs.addButton(b,i)
        controls[0].setChecked(True)
        self.viewer=MapViewer()
        self.viewer.setMouseTracking(True)
        self.viewer.at.connect(self.inspect)
        self.overlay=Check('능선')
        self.overlay.setVisible(maps.ridge is not None)
        layout.addLayout(_row(*controls,None,self.overlay,
                              _button('1:1',self.viewer.actual_size),
                              _button('화면 맞춤',self.viewer.fit)))
        self.caption=_label('','status',True)
        layout.addWidget(self.caption)
        layout.addWidget(self.viewer,1)
        self.legend=_label('사진에 마우스를 올리면 해당 픽셀의 실제 장수가 표시됩니다.','badge')
        layout.addLayout(_row(self.legend,None,_button('닫기',self.accept)))
        self.show_map(0)
        if maps.ridge is not None:
            path=QPainterPath()
            path.moveTo(.5,float(maps.ridge[0])+.5)
            for x,y in enumerate(maps.ridge[1:],1):
                path.lineTo(x+.5,float(y)+.5)
            pen=QPen(QColor('#ffe89e'),1.35)
            pen.setCosmetic(True)
            marker=self.viewer.scene().addPath(path,pen)
            self.overlay.toggled.connect(marker.setVisible)
            self.overlay.setChecked(True)

    def show_map(self,index):
        data=self.maps.render(index)
        h,w=data.shape
        frame=QImage(data.data,w,h,w,QImage.Format.Format_Indexed8)
        frame.setColorTable(_palette(index))
        self.viewer.set_image(QPixmap.fromImage(frame),preserve=True)
        self.viewer.item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.caption.setText((
            f'민트색이 밝을수록 더 많은 사진을 사용했습니다. 최대 {self.maps.used}장입니다. 보호한 지면은 기준 사진 1장을 사용합니다.',
            '주황색이 밝을수록 유효한 사진 중 제외한 비율이 높습니다. 밝기 이상값과 궤적을 함께 셉니다.',
            '주황색이 밝을수록 궤적으로 제외된 비율이 높습니다. 이 장수는 전체 제외 장수에 포함됩니다.',
            '민트색은 능선 위에서 기준 사진으로 고정한 부분입니다. 능선 아래 지면은 표시하지 않습니다.'
        )[index]+'  휠로 확대하고 드래그로 이동하세요.')

    def inspect(self,x,y):
        h,w=self.maps.coverage.shape
        if 0<=x<w and 0<=y<h:
            n,used,removed,trail=self.maps.counts(x,y)
            locked=self.maps.foreground is not None and self.maps.foreground[y,x]
            suffix='   ·   나무·건물 고정' if locked else ''
            self.legend.setText(f'X {x:,}  Y {y:,}     유효 {n}장   ·   사용 {used}장   ·   제외 {removed}장   ·   궤적 {trail}장{suffix}')


def show_maps(parent,path):
    try:
        with fits.open(path,memmap=True,do_not_scale_image_data=True) as hdus:
            dlg=MapDialog(parent,Maps.read(hdus))
            try:
                dlg.exec()
            finally:
                dlg.maps=None
                dlg.deleteLater()
    except (OSError,ValueError,IndexError,TypeError,MemoryError) as exc:
        QMessageBox.warning(parent,'합산 지도를 열 수 없습니다',str(exc))
