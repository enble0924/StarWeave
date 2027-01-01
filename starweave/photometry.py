"""Optional astrometry and spectrophotometry on the un-stretched source."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

from . import develop, gaia, platesolve as plate, spcc


def _header(doc):
    meta=doc.meta.get('fits_peer',doc.meta)
    if meta.get('kind')!='fits' or 'path' not in meta:
        return None
    try:
        h=fits.getheader(meta['path'],meta.get('image_hdu',0))
        if not h.get('CTYPE1') or not h.get('CTYPE2'):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',FITSFixedWarning)
            w=WCS(h,naxis=2)
        if w.has_celestial and w.wcs.lng==0 and w.wcs.lat==1 and plate._model_ok(w,doc.image.shape[:2]):
            return w
    except (ValueError,TypeError,KeyError,IndexError,OSError,RuntimeError):
        pass
    return None


def _cone(hint,shape,solution=None,sky=None):
    ra,dec,fov=plate._hint(hint)
    h,w=shape[:2]
    if solution is None or fov<=23:
        radius=np.clip(fov*.63*np.hypot(h,w)/w,.02,35)
    else:
        # A wide landscape has no use for a cone dominated by the terrain.
        # Center the query on the median visible sky, well inside the image.
        if sky is not None:
            y,x=np.nonzero(sky[::16,::16])
            if len(x):
                xy=[[float(np.median(x)*16),float(np.median(y)*16)]]
                ra,dec=solution.wcs.all_pix2world(xy,0)[0]
        radius=np.clip(.38*fov,9.,16.)
    return tuple(float(v) for v in (ra%360.,dec,radius))


def _locate(doc,plan,sky,hint,custom,online,check,progress,calibrate):
    image=doc.image
    seed=None
    header=_header(doc)
    if hint is not None:
        plate._hint(hint)
    if (calibrate and plan.solution is not None and custom is None
            and (hint is None or hint==plan.info.get('wcs_hint'))):
        seed=plan.solution
    if seed is None and header is not None and hint is None:
        progress('FITS 좌표와 실제 별의 위치를 검증하는 중…')
        try:
            seed=plate.from_wcs(image,header,sky,check)
        except (ValueError,np.linalg.LinAlgError):
            pass
    if seed is None and (hint is None or (custom is None and hint['fov']>=8)):
        progress('로컬 별 패턴으로 중심 좌표와 시야를 찾는 중…')
        try:
            seed=plate.solve(image,sky=sky,hint=hint,check=check)
        except (ValueError,np.linalg.LinAlgError):
            if hint is None and header is None:
                raise
    if seed is None and header is not None and hint is None:
        a,b,width=plate._footprint(header,image.shape[:2])
        hint=dict(ra=a,dec=b,fov=width)
    if seed is None and hint is None:
        raise ValueError('적경, 적위, 가로 시야를 입력하고 다시 시도하세요.')
    cone=_cone(seed.info if seed else hint,image.shape,seed,sky)
    if custom is not None:
        choices=[(custom,'local NPZ')]
    else:
        choices=gaia.candidates(*cone)
    def match(cat):
        check()
        if seed:
            return plate.refine(image,seed,cat['ra'],cat['dec'],sky=sky,check=check)
        if header is not None:
            try:
                approx=plate.Solution(header,{},np.empty((0,2)))
                verified=plate.refine(image,approx,cat['ra'],cat['dec'],sky=sky,check=check)
                if plate._hint_matches(verified,hint):
                    return verified
            except (ValueError,np.linalg.LinAlgError):
                pass
        return plate.solve_catalog(image,cat['ra'],cat['dec'],hint,sky=sky,check=check)
    for index,(cat,label) in enumerate(choices):
        if index>=3:
            break
        if (seed is plan.solution and seed is not None and custom is None
                and label == plan.info.get('wcs_catalog')):
            return seed,cat,label,cone,None
        progress('별 목록과 대조하고 좌표 오차를 검증하는 중…')
        try:
            solution=match(cat)
            return solution,cat,label,cone,None
        except (ValueError,np.linalg.LinAlgError):
            if custom is not None and seed is None:
                raise
    warning=None
    if online and custom is None:
        try:
            progress('ESA Gaia DR3에서 별 위치를 조회하는 중…')
            cat=gaia.query(cone,check)
            solution=match(cat)
            return solution,cat,gaia._name(cone)+'.npz',cone,None
        except InterruptedError:
            raise
        except (ValueError,np.linalg.LinAlgError,OSError) as exc:
            warning=str(exc)
    if seed is None:
        if hint and hint['fov']<8:
            try:
                seed=plate.solve(image,sky=sky,hint=hint,check=check)
            except ValueError:
                pass
        if seed is None:
            raise ValueError(warning or '힌트와 별이 일치하지 않습니다. 좌표와 시야를 확인하고 로컬 목록이나 Gaia 조회를 사용하세요.')
    return seed,custom,'local NPZ' if custom is not None else None,cone,warning


def _spectra(image,solution,sky,positions,label,cone,online,warning,info,check,progress):
    reference=(label[:-4] if label else gaia._name(cone))+'_xp.npz'
    xp=next((c for c,name in gaia.candidates(*cone,xp=True) if name==reference),None)
    if xp is not None:
        # The same cone can serve several overlapping exposures or crops.
        if not online or positions is None:
            return xp,reference
        try:
            valid=spcc.candidate_indices(image,solution.wcs,xp['ra'],xp['dec'],sky=sky,check=check)
        except ValueError:
            valid=[]
        if len(valid)>=12:
            return xp,reference
    if not online or positions is None:
        raise ValueError(warning or '분광 자료가 없습니다. Gaia 온라인 조회를 허용하거나 XP 분광 NPZ를 선택하세요.')
    progress('사진에서 밝기와 위치를 측정할 수 있는 별을 고르는 중…')
    idx=spcc.candidate_indices(image,solution.wcs,positions['ra'],positions['dec'],sky=sky,check=check)
    extra,partial=gaia.spectra(positions,idx,check,progress)
    if partial:
        info['spcc_partial']=partial
    xp=gaia.merge_xp(xp,extra)
    check()
    gaia.put(tuple(map(float,label[:-4].split('_')[1:4])),xp)
    return xp,reference


def run(doc,plan,*,calibrate=False,online=False,hint=None,profile='',white='',catalog=None,
        check=lambda:None,progress=lambda text:None):
    """Return a new plan. No change to the caller's edit state or image."""
    check()
    sky=develop._sky(doc,doc.image.shape,.015)
    custom=gaia.read(Path(catalog)) if catalog else None
    result,positions,label,cone,warning=_locate(doc,plan,sky,hint,custom,online,check,progress,calibrate)
    check()
    info={k:v for k,v in plan.info.items() if not k.startswith(('spcc','wcs','solution'))}
    info.update(solution=result.info,wcs_catalog=label,wcs_frame='ICRS',wcs_hint=hint)
    if warning:
        info['wcs_warning']=warning
    updated=replace(plan,solution=result,spcc=None,info=info,cache={})
    if not calibrate:
        return updated
    profile=profile or spcc.suggest_profile(doc.meta.get('camera'))
    white=white or 'flat_fnu'
    info.update(spcc_profile=profile,spcc_white=white)
    try:
        if doc.meta.get('nonlinear_history'):
            raise ValueError('밝기 변환 이력이 있습니다. SPCC에는 변환 전의 선형 RGB가 필요합니다.')
        if doc.image.ndim!=3:
            raise ValueError('분광 색 보정에는 선형 RGB 사진이 필요합니다.')
        if custom is not None:
            if 'flux' not in custom:
                raise ValueError('로컬 목록에 XP 분광 자료가 없습니다. 분광 NPZ를 선택하세요.')
            xp=custom
            reference='local NPZ'
        else:
            xp,reference=_spectra(doc.image,result,sky,positions,label,cone,online,warning,
                                  info,check,progress)
        info.update(spcc_catalog=reference,spcc_source='local NPZ' if custom is not None else gaia.VERSION)
        check()
        progress('센서 감도와 XP 스펙트럼을 적분하고 별 색을 검증하는 중…')
        measured=spcc.fit(doc.image,result.wcs,xp,sky=sky,profile=profile,white=white,check=check)
        if measured.info['held_out_median']>measured.info['held_out_before']:
            info['spcc_rejected']=measured.info
            raise ValueError('검증용 별의 색 오차가 커져 SPCC 적용을 보류했습니다. 일반 색 보정을 사용하세요.')
        info['spcc']=measured.info
        updated.spcc=measured
    except InterruptedError:
        raise
    except (ValueError,np.linalg.LinAlgError,OSError) as exc:
        info['spcc_warning']=str(exc)
    check()
    return updated
