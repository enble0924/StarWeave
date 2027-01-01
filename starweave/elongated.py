"""Refine the footprint of a star whose light is not radially symmetric.

Measure the extent of connected, high-contrast isophotes, then extrapolate
the local sky across each feature. Keep the background noise in the wings.
"""
from __future__ import annotations

import cv2
import numpy as np


def _luma(a):
    if a.ndim == 2:
        return a
    return cv2.transform(a, np.array([[.25,.5,.25]], dtype='f'))


def _candidates(image,active,sigma,check):
    """Nested isophotes separate merged wings and recover tapered tails."""
    core=cv2.GaussianBlur(np.where(active,_luma(image),0.),(11,11),1.5)
    hp=cv2.blur(core,(55,55))
    np.subtract(core,hp,out=hp)
    del core
    hp[cv2.erode(active.view('u1'),np.ones((65,65),'u1'))==0]=0.
    sample=hp[::3,::3][active[::3,::3]]
    if not sample.size:
        return [],0.
    noise=max(.4*sigma,1.4826*float(np.median(abs(sample-np.median(sample)))),1.e-20)
    maximum=float(np.max(hp))
    level=max(4.*noise,maximum*.002)
    result=[]
    while level < maximum*.55:
        check()
        # The area lower bound excludes tiny fluctuations before fitting
        # oriented ellipses. External contours include the edge of flat cores.
        contours,_=cv2.findContours((hp>level).view('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for index,c in enumerate(contours):
            if not index%4096:
                check()
            x,y,w,h=cv2.boundingRect(c)
            if max(w,h)<12 or max(w,h)>218 or min(w,h)<3 or min(x,y)<2:
                continue
            if x+w>=hp.shape[1]-2 or y+h>=hp.shape[0]-2:
                continue
            area=cv2.contourArea(c)
            if not 26.<=area<=4200:
                continue
            mask=np.zeros((h,w),'u1')
            cv2.drawContours(mask,[c],0,1,-1,offset=(-x,-y))
            _,peak,_,(jx,jy)=cv2.minMaxLoc(hp[y:y+h,x:x+w],mask=mask)
            if peak<max(2.1*level,8.*noise):
                continue
            m=cv2.moments(c)
            mx,my=m['m10']/area,m['m01']/area
            u,v,z=m['mu20']/area,m['mu02']/area,m['mu11']/area
            d=np.hypot(u-v,2*z)
            minor,major=np.sqrt([max(.01,(u+v-d)*.5),(u+v+d)*.5])
            ratio=major/minor
            fill=area/(4*np.pi*major*minor)
            if not (1.1<=minor<=8.8 and 3.1<=major<=54 and fill>.82 and ratio>1.17):
                continue
            theta=.5*np.arctan2(2*z,u-v)
            cs,sn=np.cos(theta),np.sin(theta)
            dx,dy=x+jx-mx,y+jy-my
            shift=(dx*cs+dy*sn)/major
            off=abs(dy*cs-dx*sn)/minor
            if abs(shift)>1.95 or off>1.62:
                continue
            # Bright tails can be much dimmer than the head. Require an
            # actual compact peak, not a truncation of a long dust filament.
            if ratio<2. and minor<2.65 and abs(shift)<.85:
                continue
            result.append((x+jx,y+jy,mx,my,major,minor,cs,sn,shift,peak))
        if len(result)>8000:
            break
        level*=4.
    return result,noise


def _refine(image,base,active,c,noise,amount,broad):
    _,_,x,y,major,minor,cs,sn,shift,peak=c
    ratio=major/minor
    skew=abs(shift)>.8 and ratio>=1.55 and peak>12.*noise
    if ratio<2.1 and not skew and not (broad and minor>=2.5):
        return 0.
    if ratio<1.9 and peak<10.*noise:
        return 0.
    # The contour moments of a uniformly sampled ellipse equal one quarter
    # of the squared half-axis lengths. Add room for the low-intensity PSF.
    along=major*2.65+3.
    across=minor*2.55+2.
    if skew:
        along+=major*.55
        across+=minor*.65
    margin=1.55
    rx=int(np.ceil(margin*np.hypot(along*cs,across*sn)))+1
    ry=int(np.ceil(margin*np.hypot(along*sn,across*cs)))+1
    sl=np.s_[max(0,int(y)-ry):min(len(base),int(y)+ry+1),
             max(0,int(x)-rx):min(base.shape[1],int(x)+rx+1)]
    yy,xx=np.ogrid[sl]
    dx,dy=(xx-x).astype('f'),(yy-y).astype('f')
    u,v=(dx*np.float32(cs)+dy*np.float32(sn))/np.float32(along),(
        dy*np.float32(cs)-dx*np.float32(sn))/np.float32(across)
    r2=u*u+v*v
    mask=active[sl]
    inside=(r2<1.)&mask
    ring=(r2>=1.05)&(r2<2.25)&mask
    if ring.sum()<max(30,1.7*along*across):
        return 0.
    source=base[sl]
    # Avoid changing already well-separated point sources. Support must
    # include both sides of the profile to avoid crossing a terrain edge.
    lum=_luma(source)
    sample=lum[ring]
    middle=np.median(sample)
    scatter=1.4826*np.median(abs(sample-middle))
    if scatter>.4*peak:
        return 0.
    annulus=ring&(abs(lum-middle)<max(3.5*scatter,.012*peak))
    if min(np.count_nonzero(annulus&(v>.3)),np.count_nonzero(annulus&(v<-.3)))<8:
        return 0.
    # A bright shelf on one side or a dark trough in place of a peak
    # indicates terrain, a cloud edge or a gap between two sources.
    raw=_luma(image[sl])
    residual=raw-middle
    if any(abs(np.median(residual[side]))>.25*peak
           for side in (ring&(v>.3),ring&(v<-.3))):
        return 0.
    core=(r2<.5)&mask
    if not core.any():
        return 0.
    midpoint,top=np.percentile(residual[core],[50,85])
    if not -.08*peak<midpoint<.95*peak or top<.1*peak:
        return 0.
    if np.percentile(np.abs(residual[ring]),80)>.46*peak:
        return 0.
    # A connected contour through a cluster or a compact emission cloud
    # may contain multiple resolved stars. Their combined extent is not
    # the PSF of one source. Leave them to the compact-star pass.
    if minor>=2.5:
        smooth=cv2.GaussianBlur(np.where(mask,residual,0.),(7,7),1.)
        high=smooth-cv2.GaussianBlur(smooth,(15,15),2.5)
        peaks=inside&(high>.18*peak)&(smooth>.35*peak)
        peaks&=smooth>=cv2.dilate(smooth,np.ones((7,7),'u1'))
        if cv2.connectedComponents(peaks.view('u1'))[0]>3:
            return 0.
    signal=lum-middle
    # Ensure the remaining signal is coherent rather than a single noise
    # excursion. This also permits removal of over-subtracted, dark rims.
    sm=cv2.GaussianBlur(np.where(mask,signal,0.),(7,7),1.15)
    amp=float(np.percentile(abs(sm[core]),97))
    if amp<max(.023*peak,noise*1.6):
        return 0.
    # A flat, narrow track may already have a good compact-star solution.
    # Compare the integrated residual in the bright part with the input.
    bright=core&(residual>.33*peak)
    if np.count_nonzero(bright)<8:
        return 0.
    # A nearly uniform head and tail indicate a straight track. Coma
    # must be assessed more sensitively since its bright head may already
    # have vanished while most of the extended wing remains.
    median,maximum=np.percentile(residual[bright],[50,97])
    tolerance=.12 if median>.55*maximum else (.015 if skew and minor>1.95 else .05)
    if abs(sm[bright]).sum()<tolerance*residual[bright].sum():
        return 0.
    target=source[...,None] if source.ndim==2 else source
    data=target[annulus]
    coords=np.column_stack((np.ones(len(data)),u[annulus],v[annulus]))
    coeff,_,rank,singular=np.linalg.lstsq(coords,data,rcond=None)
    if rank<3 or singular[-1]<.05*singular[0]:
        return 0.
    fit=coeff.astype('f')
    est=fit[0]+u[...,None]*fit[1]+v[...,None]*fit[2]
    # Retain fine texture from the exposure. Reject sharp stellar edges
    # whose local energy exceeds that in the supporting sky annulus.
    original=image[sl]
    original=original[...,None] if original.ndim==2 else original
    data=np.where(mask[...,None],original,est)
    texture=data-cv2.GaussianBlur(data,(7,7),1.1).reshape(data.shape)
    spread=1.4826*np.median(abs(texture[annulus]),axis=0)
    spread=np.maximum(spread,1.e-6*peak)
    energy=np.mean(np.square(np.clip(texture/spread,-20.,20.)),axis=-1)
    excess=cv2.blur(energy,(5,5))
    est+=1.18*np.clip(texture,-3.*spread,3.*spread)/np.maximum(1.,.55*excess[...,None])
    # Keep the correction soft at the measured boundary.
    alpha=np.clip((1.-r2)*3.,0.,1.)
    alpha=amount*alpha*alpha*(3.-2.*alpha)
    target[inside]+=alpha[inside,None]*(est[inside]-target[inside])
    return amp


def refine(image,starless,active,sigma,strength,check=lambda:None,progress=lambda s:None):
    """Update only valid starless pixels and report shape diagnostics."""
    check()
    info=dict(count=0)
    if not strength or min(active.shape)<24 or not active.any():
        return info
    progress('늘어진 별의 방향과 날개를 측정하는 중…')
    candidates,noise=_candidates(image,active,sigma,check)
    broad=sum(c[5]>=3. and c[4]/c[5]<2. for c in candidates)>=max(8,.18*len(candidates))
    seen=set()
    best=0.
    for k,c in enumerate(sorted(candidates,key=lambda z:z[4]*z[5],reverse=True)):
        if not k%48:
            check()
        ix,iy=c[:2]
        if (ix,iy) in seen:
            continue
        seen.add((ix,iy))
        amp=_refine(image,starless,active,c,noise,strength,broad)
        if amp:
            info['count']+=1
            room=min(ix,iy,active.shape[1]-ix,active.shape[0]-iy)
            rank=amp*min(c[4]/c[5],6.)*min(1.,room/60)
            if rank>best:
                info['example']=[int(ix),int(iy)]
                best=rank
    check()
    return info
