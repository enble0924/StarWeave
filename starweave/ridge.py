"""Reference-coordinate skyline edits and non-destructive landscape recovery."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from astropy.io import fits

from . import __version__, terrain
from .bg_mask import _manual
from .products import write_products


def refine(auto, shape, points=()):
    """Replace the marked span and ease back to the detected path at both ends."""
    if points is None or not len(points):
        return auto
    h, w = shape[:2]
    hand = _manual((h,w), points)
    if auto is None:
        return hand
    x = np.asarray(points)[:,0] * (w-1)
    col = np.arange(w)
    # Preserve the rest of the automatic outline. Broad joins avoid cliff edges.
    dist = np.maximum(0.,np.maximum(x.min()-col, col-x.max()))
    t = np.minimum(1.,dist/max(6.,.018*w))
    return hand+(auto-hand)*(t*t*(3.-2.*t))


def _report(stack):
    p = Path(stack)
    sibling = p.with_name('report.json')
    if p.name.lower()!='stack.fits' or sibling.is_symlink() or not sibling.is_file():
        raise ValueError('기존 결과 폴더의 stack.fits와 report.json을 함께 두세요.')
    try:
        with sibling.open('rb') as src:
            raw = src.read((16<<20)+1)
        if len(raw)>16<<20:
            raise ValueError
        info = json.loads(raw.decode('utf-8-sig'))
        if (not isinstance(info,dict) or not isinstance(info['reference'],str)
                or not Path(info['reference']).name or not isinstance(info['reference_meta'],dict)
                or not isinstance(info['calibration'],dict)
                or not isinstance(info['frames'],list) or not isinstance(info['version'],str)
                or type(info['used']) is not int or type(info['total']) is not int
                or not 2<=info['used']<=info['total']==len(info['frames'])
                or len(info['bounds'])!=4 or not all(type(v) is int for v in info['bounds'])
                or not isinstance(info['method'],str)
                or not isinstance(info['shape'],list) or len(info['shape']) not in (2,3)
                or not all(type(v) is int and v>0 for v in info['shape'])
                or (info['total_exposure_s'] is not None and
                    (type(info['total_exposure_s']) not in (float,int)
                     or not np.isfinite(float(info['total_exposure_s']))))):
            raise ValueError
    except (KeyError,TypeError,ValueError,RecursionError,OverflowError) as exc:
        raise ValueError('기존 스택의 보고서를 확인할 수 없습니다.') from exc
    if 'foreground_repair' in info:
        raise ValueError('능선을 다시 수정하려면 처음 스태킹한 폴더의 stack.fits를 선택하세요.')
    if info.get('landscape') is not True:
        raise ValueError('풍경 + 하늘로 합친 StarWeave 스택만 복구할 수 있습니다.')
    if any(info['calibration'].get(k)!=[] for k in ('darks','flats','biases')):
        raise ValueError('다크·플랫·바이어스를 적용한 스택은 같은 보정 프레임으로 다시 스태킹하세요.')
    return info


def reference_path(stack_path):
    """A hint for the file picker only. The user supplies the actual reference."""
    return Path(_report(stack_path)['reference'])


def record_boundary(info, outline, points):
    """Store y in output coordinates, and controls relative to the original frame."""
    x0,y0,x1,y1 = info['bounds']
    info['ridge_y'] = np.clip(outline[x0:x1]-y0, 0., y1-y0-1.).tolist()
    info['ridge_points'] = [[float(x),float(y)] for x,y in points]
    info['ridge_source'] = 'reference edits' if len(points) else 'automatic'


def flag_shifted(frames, height):
    """Report a sustained disagreement with the group, without rejecting sky data."""
    if len(frames)<3:
        return
    outlines=np.array([f.ridge for f in frames])
    center=np.median(outlines,axis=0)
    delta=np.abs(outlines-center)
    tolerance=np.maximum(max(6.,height*.009),6*np.median(delta,axis=0))
    for frame,dist in zip(frames,delta):
        fraction=float((dist>tolerance).mean())
        frame.record['ridge_disagreement']=round(fraction,4)
        if fraction>=.08:
            reason=f'능선 위치 차이 {fraction:.0%} · 구도 확인'
            frame.record['warning']='  ·  '.join(filter(None,(frame.record.get('warning'),reason)))


def _read_arrays(stack, info, full_shape, check):
    x0,y0,x1,y1 = info['bounds']
    h,w = full_shape[:2]
    shape = (y1-y0,x1-x0,*full_shape[2:])
    if not (0<=x0<x1<=w and 0<=y0<y1<=h and list(shape)==info['shape']):
        raise ValueError('스택 크기와 기준 사진의 촬영 영역이 다릅니다.')
    with fits.open(stack, memmap=True, do_not_scale_image_data=True) as hdus:
        head = hdus[0].header
        if (head.get('CREATOR')!='StarWeave '+info['version'] or head.get('TERRAIN') is not True
                or head.get('NCOMBINE')!=info['used'] or head.get('COMBMETH')!=info.get('method')
                or head.get('BITPIX')!=-32 or 'BZERO' in head or 'BSCALE' in head):
            raise ValueError('기존 스택과 보고서가 일치하지 않습니다.')
        want = shape if len(shape)==2 else (3,*shape[:2])
        if hdus[0].shape!=want:
            raise ValueError('기준 사진과 스택의 채널 또는 크기가 다릅니다.')
        check()
        data = hdus[0].data
        if len(shape)==3:
            data = np.moveaxis(data,0,-1)
        final = np.array(data,dtype='f',order='C',copy=True)
        maps = []
        for name in ('COVERAGE','REJECTED','TRAILS'):
            check()
            if name=='TRAILS' and name not in hdus and not head.get('NTRAIL'):
                maps.append(None)
                continue
            if (name not in hdus or hdus[name].shape!=shape[:2] or hdus[name].header.get('BITPIX')!=32
                    or 'BSCALE' in hdus[name].header or 'BZERO' in hdus[name].header):
                raise ValueError('스택의 합산 장수 또는 제외 기록을 확인할 수 없습니다.')
            maps.append(hdus[name].data.astype(np.int32))
        coverage, rejected, trails = maps
        objects = None
        if 'FOREGROUND' in hdus or info.get('foreground_pixels'):
            if ('FOREGROUND' not in hdus or hdus['FOREGROUND'].shape != shape[:2]
                    or hdus['FOREGROUND'].header.get('BITPIX') != 8
                    or 'BSCALE' in hdus['FOREGROUND'].header or 'BZERO' in hdus['FOREGROUND'].header):
                raise ValueError('전경 고정 지도의 형식 또는 크기가 다릅니다.')
            values = hdus['FOREGROUND'].data
            objects = values.astype(bool)
            if (values.max() > 1 or int(objects.sum()) != info.get('foreground_pixels')
                    or np.any(coverage[objects] > 1) or np.any(rejected[objects])):
                raise ValueError('전경 고정 지도와 스택 기록이 일치하지 않습니다.')
        if (coverage.min()<0 or coverage.max()>info['used'] or rejected.min()<0
                or np.any(rejected>coverage) or int(rejected.sum())!=info.get('rejected_samples')
                or trails is not None and (trails.min()<0 or np.any(trails>rejected)
                                           or int(trails.sum())!=head.get('NTRAIL'))):
            raise ValueError('합산 지도와 스택 기록이 다릅니다. 같은 폴더의 원본을 선택하세요.')
    return final,coverage,rejected,trails,objects


def _verify_ground(reference, final, coverage):
    # Match pixels the original stack explicitly protected, not just a camera
    # model, filename or shape. Border gaps can also have coverage one.
    h,w = coverage.shape
    step = max(1, max(h,w)//900)
    sl = np.s_[h//2::step, w//10:w-w//10:step]
    a,b = reference[sl],final[sl]
    valid = np.isfinite(a) & np.isfinite(b)
    equal = np.isclose(a,b,rtol=1e-6,atol=1e-8)
    if a.ndim==3:
        valid=valid.all(2)
        equal=equal.all(2)
    use = (coverage[sl]==1) & valid
    if use.sum()<min(128,max(12,use.size//100)) or equal[use].mean()<.98:
        raise ValueError('기준 사진과 기존 스택의 지면 픽셀이 맞지 않습니다. 촬영 원본을 다시 선택하세요.')


def _put_ground(final, reference, line, coverage, rejected, trails, check):
    """A reference-only band protects the silhouette. No repeated sky warps."""
    h = len(reference)
    margin = max(4.,h*.005)
    pinned = 0
    restored = 0
    for top in range(max(0,int(line.min()-3*margin)), h, 128):
        check()
        sl = slice(top,top+128)
        rows = np.arange(top,min(top+128,h))[:,None]
        fixed = rows>=line[None,:]-margin
        a,b = final[sl],reference[sl]
        valid = np.isfinite(b)
        different = a!=b
        if b.ndim==3:
            valid=valid.all(2)
            different=different.any(2)
        pinned += int(fixed.sum())
        restored += int((fixed & different & valid).sum())
        terrain.mix_foreground(a,reference,line,top)
        coverage[sl][fixed]=valid[fixed]
        rejected[sl][fixed]=0
        if trails is not None:
            trails[sl][fixed]=0
    return pinned,restored


def repair(stack_path, reference_path, output, points=(), progress=None, cancelled=None,
           preview_sink=None):
    """Recover the original ground of an existing integration into a new folder."""
    from . import pipeline
    from .display import full_preview
    start = time.perf_counter()
    def check():
        if cancelled and cancelled():
            raise pipeline.Cancelled('지면 복구를 취소했습니다.')
    def notify(pct, message):
        check()
        if progress:
            progress(pct,message,None)
    notify(1,'기존 스택과 기준 사진 확인 중')
    stack = Path(stack_path).resolve()
    path = Path(reference_path).resolve()
    info = _report(stack)
    if path.name.casefold()!=Path(info['reference']).name.casefold():
        raise ValueError('기존 보고서에 기록된 기준 사진을 선택하세요.')
    notify(8,'기준 사진을 원래 밝기로 읽는 중')
    ref, meta = pipeline._load(path,None)
    pipeline._compatible(info['reference_meta'],meta)
    notify(20,'스택의 원래 합산 영역과 지면 대조 중')
    final,coverage,rejected,trails,objects = _read_arrays(stack,info,ref.shape,check)
    x0,y0,x1,y1 = info['bounds']
    original = ref[y0:y1,x0:x1]
    _verify_ground(original,final,coverage)
    notify(34,'기준 사진에서 하늘과 지면 경계 확인 중')
    line = refine(terrain.horizon(ref,'landscape'),ref.shape,points)
    if line is None:
        raise ValueError('능선을 찾지 못했습니다. 기준 사진에서 능선을 직접 지정하세요.')
    record_boundary(info,line,points)
    if objects is not None:
        objects &= np.arange(len(objects))[:,None] < np.asarray(info['ridge_y'])[None,:]
    notify(45,'하늘과 지면을 원본 좌표에서 연결하는 중')
    pinned,restored = _put_ground(final,original,np.asarray(info['ridge_y']),
                                  coverage,rejected,trails,check)
    info.update(version=__version__,reference=str(path),reference_meta=meta,
                foreground_repair=dict(source=str(stack), pinned_pixels=pinned,
                                       replaced_pixels=restored,
                                       seconds=round(time.perf_counter()-start,2)),
                trail_samples_in_output=int(trails.sum()) if trails is not None else 0)
    notify(60,'복구한 선형 FITS와 16비트 TIFF를 새 폴더에 저장 중')
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.starweave-',dir=output) as tmp:
        stage=Path(tmp)/'complete'
        stage.mkdir()
        write_products(stage,final,original,coverage,rejected,info,check,trails,objects)
        if preview_sink:
            notify(91,'원본과 복구 결과를 같은 밝기로 준비 중')
            levels=info['preview']['black'],info['preview']['white']
            try:
                for i,image in enumerate((original,final),1):
                    preview_sink(i,full_preview(image,levels,check))
                if info['trail_samples_in_output']:
                    preview_sink(3,(trails>0).astype('uint8'))
            except MemoryError:
                pass
        check()
        dest=output/datetime.now().strftime('StarWeave_Ridge_%Y%m%d_%H%M%S_%f')
        stage.rename(dest)
    if progress:
        progress(100,'기존 스택의 지면 복구 완료',None)
    return dict(directory=str(dest),preview=str(dest/'stack.png'),before=str(dest/'reference.png'),
                tiff=str(dest/'stack_16bit.tif'),fits=str(dest/'stack.fits'),report=str(dest/'report.json'),
                used=info['used'],total=info['total'],reference=str(path))
