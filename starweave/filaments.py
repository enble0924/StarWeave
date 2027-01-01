"""Protect long curved emission ridges that break into apparent stellar peaks."""
from __future__ import annotations

import cv2
import numpy as np


def refine(image, starless, active, sigma, strength, check, progress):
    """Return coherent diffuse light to the sky without filling a straight trail.

    The size/curvature decision uses a coarser scale than point detection.
    Reject wide blobs and crowded regions. Compact peaks above the smooth
    ridge stay assigned to the star layer, even when they cross an arc.
    """
    check()
    h,w = active.shape
    result = dict(count=0, pixels=0)
    if not strength or min(h,w)<96 or max(h,w)<138:
        return result
    progress('굽은 성운 구조와 별의 궤적을 구분하는 중…')
    shape = (max(1,round(w/3)),max(1,round(h/3)))
    coarse = cv2.resize(image,shape,interpolation=cv2.INTER_AREA)
    if coarse.ndim==3:
        coarse = cv2.transform(coarse,np.array([[.25,.5,.25]],'f'))
    usable = cv2.resize(active.astype('f'),shape,interpolation=cv2.INTER_AREA)>.99999
    usable &= np.isfinite(coarse)
    coarse[~usable]=0.
    usable = cv2.erode(usable.view('u1'),np.ones((29,29),'u1'))!=0
    check()
    fine = cv2.GaussianBlur(coarse,(5,5),.72)
    high = fine-cv2.GaussianBlur(fine,(21,21),3.2)
    pick = usable & (high>max(8.*sigma,1.e-19))
    if not pick.any():
        return result
    _,labels,stats,_=cv2.connectedComponentsWithStats(pick.view('u1'))
    check()
    _,_,ww,hh,area=stats.T
    ids=np.flatnonzero((area>104)&(np.hypot(ww,hh)>46))
    ids=ids[ids!=0]
    if not len(ids):
        return result
    weight = np.zeros_like(high)
    for k in ids:
        check()
        x,y,bw,bh,n=stats[k]
        if n>14.*np.hypot(bw,bh):
            continue
        roi=np.s_[y:y+bh,x:x+bw]
        mask=labels[roi]==k
        xy=cv2.findNonZero(mask.view('u1'))
        narrow,long=sorted(cv2.minAreaRect(xy)[1])
        # Straight trails have a high rectangular filling factor even when
        # strongly elongated. Curvature creates a much wider, sparse envelope.
        if narrow<9. or n>narrow*long*.42:
            continue
        # Two crossing straight tracks can also have a sparse, wide
        # envelope. Exclude components dominated by long straight chords.
        lines=cv2.HoughLinesP(mask.view('u1'),1.,np.pi/180,38,
                              minLineLength=52,maxLineGap=2)
        if lines is not None:
            chords=np.zeros(mask.shape,'u1')
            for x1,y1,x2,y2 in lines.reshape(-1,4)[:80]:
                cv2.line(chords,(x1,y1),(x2,y2),1,7)
            if np.count_nonzero(mask & (chords!=0))>.55*n:
                continue
        vals=high[roi][mask]
        p50,p90=np.percentile(vals,[50,90])
        if p90<14.*sigma or p90>4.5*p50:
            continue
        weight[roi][mask]=p90
        result['count']+=1
    if not result['count']:
        return result
    check()
    outer=cv2.dilate(weight,np.ones((5,5),'u1'))
    # A crossing star has higher prominence or sharper curvature than the
    # rest of the filament. Do not restore its core or nearby wings.
    # A thin arc can be sharp across its normal, but remains bright along
    # its tangent. Test four directions in the smoothed image so a point
    # source on that arc is still visible independently of its brightness.
    padded=cv2.copyMakeBorder(fine,2,2,2,2,cv2.BORDER_REFLECT)
    hh,ww=fine.shape
    along=np.full_like(fine,-np.inf)
    for i,j in ((2,0),(0,2),(1,1),(1,-1)):
        pair=(padded[2+i:2+i+hh,2+j:2+j+ww]+padded[2-i:2-i+hh,2-j:2-j+ww])*.5
        np.maximum(along,pair,out=along)
    peaks=(high>1.45*outer) | ((fine-along>.26*outer) & (coarse-fine>.25*outer))
    stars=cv2.dilate((peaks & (outer>0)).view('u1'),np.ones((7,7),'u1'))
    soft=cv2.GaussianBlur(((outer>0)&(stars==0)).astype('f'),(5,5),.95)
    soft[~usable]=0.
    sx,sy=shape[0]/w,shape[1]/h
    x=(np.arange(w,dtype='f')+.5)*sx-.5
    for top in range(0,h,192):
        check()
        stop=min(h,top+192)
        y=(np.arange(top,stop,dtype='f')+.5)*sy-.5
        if not soft[max(0,int(y[0])-1):int(y[-1])+2].any():
            continue
        a=cv2.remap(soft,*np.meshgrid(x,y),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        block=np.s_[top:stop]
        changed=(a>0)&active[block]
        if not changed.any():
            continue
        src=image[block][changed]
        old=starless[block][changed]
        alpha=a[changed]*strength
        if image.ndim==3:
            alpha=alpha[:,None]
        starless[block][changed]=old+(src-old)*alpha
        result['pixels']+=int(np.count_nonzero(src!=old) if image.ndim==2 else np.count_nonzero((src!=old).any(1)))
    return result
