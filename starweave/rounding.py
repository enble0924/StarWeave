"""A flux-conserving, native linear correction of isolated stellar PSFs.

Separate a small positive signal above a local inclined sky, and redistribute
only that signal. The centroid, direction, radial scale and halo falloff are
estimated for each detection. Never warp the sky or the coordinates of a
neighbour. Ambiguous fits are left in the input.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .separation import _light, _noise, _active


@dataclass(frozen=True)
class Result:
    image: np.ndarray
    info: dict


@lru_cache(maxsize=8)
def _grid(r):
    y,x=np.mgrid[-r:r+1,-r:r+1].reshape(2,-1)
    d=x*x+y*y
    return y,x,x.astype('f'),y.astype('f'),(d>=(.79*r)**2)&(d<=r*r)


def _peaks(lum,active,noise,check):
    """Local maxima of smoothed luminance, away from image and sky edges."""
    h,w=active.shape
    soft=cv2.GaussianBlur(np.where(active,lum,0.),(7,7),.85)
    contrast=soft-cv2.blur(soft,(31,31))
    cap=5.8*noise
    pts=[]
    # Bound both the work on noisy, crowded Milky Way frames and the
    # influence of any one quadrant on the number of reported examples.
    side=512
    for top in range(0,h,side):
        check()
        sl=slice(max(0,top-4),min(h,top+side+4))
        p=soft[sl]
        maxima=(p==cv2.dilate(p,np.ones((7,7),'u1')))&(contrast[sl]>cap)&active[sl]
        ys,xs=np.nonzero(maxima)
        ys+=sl.start
        keep=(ys>=max(11,top))&(ys<min(h-11,top+side))&(xs>=11)&(xs<w-11)
        ys,xs=ys[keep],xs[keep]
        if not len(xs):
            continue
        for left in range(0,w,side):
            k=np.flatnonzero((xs>=left)&(xs<left+side))
            if len(k)>480:
                k=k[np.argpartition(-contrast[ys[k],xs[k]],479)[:480]]
            if len(k):
                pts.append(np.column_stack((ys[k],xs[k])))
    if not pts:
        return np.empty((0,2),int),soft
    pts=np.vstack(pts)
    order=np.argsort(-contrast[pts[:,0],pts[:,1]],kind='stable')
    return pts[order],soft


def _moments(z,x,y):
    w=z/np.maximum(z.sum(1,keepdims=True),1.e-25)
    cx=(w*x).sum(1,keepdims=True)
    cy=(w*y).sum(1,keepdims=True)
    dx=x-cx
    dy=y-cy
    xx=(w*dx*dx).sum(1,keepdims=True)
    yy=(w*dy*dy).sum(1,keepdims=True)
    xy=(w*dx*dy).sum(1,keepdims=True)
    d=np.hypot(xx-yy,2*xy)
    a=np.sqrt(np.maximum(.04,.5*(xx+yy+d)))
    b=np.sqrt(np.maximum(.04,.5*(xx+yy-d)))
    angle=.5*np.arctan2(2*xy,xx-yy)
    return cx,cy,a,b,np.cos(angle),np.sin(angle)


def _radius(x,y,m):
    cx,cy,a,b,c,s=m
    u=x-cx
    v=y-cy
    return ((u*c+v*s)/a)**2+((v*c-u*s)/b)**2


def _ramp(z):
    z=np.clip(z,0.,1.)
    return z*z*(3.-2.*z)


def _plane(data,x,y,outer):
    # Opposing samples cancel the pedestal. Median slopes suppress faint
    # aperture companions and retain sky gradients in the source image.
    slopes=[]
    for axis in (x,y):
        k=outer&(axis>.58*axis.max())
        slopes.append(np.median((data[:,k]-data[:,::-1][:,k])/(2*axis[k]),axis=1,keepdims=True))
    field=slopes[0]*x+slopes[1]*y
    field+=np.median(data[:,outer]-field[:,outer],axis=1,keepdims=True)
    return field


def _target(signal,m,x,y,min_area):
    """Approximate the measured radial law by a Gaussian/Moffat mixture.

    Fit the tail weight from the energy in the outer isophotes, regularize
    undersampled kernels and avoid concentrating a trail into a hot pixel.
    """
    cx,cy,a,b,cs,sn=m
    r2=_radius(x,y,m)
    total=np.maximum(signal.sum(1,keepdims=True),1.e-25)
    tail=(signal*(r2>6.25)).sum(1,keepdims=True)/total
    mix=np.clip((tail-.044)*14.,0.,.8)
    scale=np.maximum(.84,b*(a/b)**.33)
    # Bound the new peak relative to the measured star. Preserve integrated
    # light even on long tracking errors without forcing a very narrow PSF.
    area=np.maximum(min_area,total/(1.85*signal.max(1,keepdims=True)))
    scale=np.maximum(scale,np.sqrt(area/(2*np.pi)))
    q=((x-cx)**2+(y-cy)**2)/(scale*scale)
    profile=((1.-mix)*np.exp(-.5*q)+mix*1.35*(1.+.23*q)**-3.6)
    profile*=_ramp((22.-q)/8.)
    profile/=profile.sum(1,keepdims=True)
    return profile


def _retain_wings(star,channels,weight,m,x,y,scatter,snr):
    """Keep the diffuse RGB pedestal under a bright core.

    Extrapolating a flat sky all the way to the peak leaves a dark annulus
    on bright stars with real scattered light. Sample beyond the narrow axis
    in each channel. Ignore low-SNR pedestals and bound the extrapolation
    by the actual signal at each pixel.
    """
    cx,cy,_,mi,_,_=m
    choose=(snr[:,0]>24.)&(mi[:,0]*5.1<x.max())
    if not choose.any():
        return
    rr=np.hypot(x-cx[choose],y-cy[choose])/mi[choose]
    ring=(rr>3.7)&(rr<5.1)
    # Add a fallback only for a sub-pixel annulus without usable samples.
    ring[~ring.any(1),0]=True
    samples=np.where(ring[...,None],channels[choose],np.nan)
    level=np.nanmedian(samples,axis=1,keepdims=True)
    pedestal=np.maximum(level-1.1*scatter[choose],0.)
    profile=np.minimum(1.5,(4.4/np.maximum(rr,.5))**2.2)
    profile*=np.clip((snr[choose]-24.)/50.,0.,1.)*weight[choose]
    star[choose]-=np.minimum(np.maximum(star[choose],0.)*.78,pedestal*profile[...,None])


def _patch(a,lum,soft,pts,r,noise,ceiling):
    """Return accepted patches plus indices needing a larger aperture."""
    iy,ix,x,y,ring=_grid(r)
    pos=(pts[:,0,None]+iy,pts[:,1,None]+ix)
    raw=lum[pos]
    plane=_plane(raw,x,y,ring)
    residual=raw-plane
    core=soft[pos]-plane
    peak=core[:,len(x)//2,None]
    sig=np.maximum(1.4826*np.median(abs(residual[:,ring]),1,keepdims=True),noise*1.45)
    # Grow long isophotes from a compact core. Sources intersecting the
    # aperture are remeasured at a larger radius, never stitched in pieces.
    z=np.maximum(core-np.maximum(peak*.15,1.9*sig),0.)
    z[:,x*x+y*y>r*r]=0.
    m=_moments(z,x,y)
    cx,cy,ma,mi,c,s=m
    edge=(core[:,(x*x+y*y)>(r-.6)**2].max(1,keepdims=True)>.16*peak)
    wide=(edge&(ma>2.25)&(ma/mi>1.35))|((r<19)&(ma>r*.28)&(ma/mi>1.2))
    wide&=(peak>sig*4.)&(mi<.31*r)
    explore=pts[wide[:,0]] if r<38 else np.empty((0,2),int)
    # Remove compact neighbours from the moment estimate and reject two
    # resolved maxima with a distinct brightness valley between them.
    u=x*c+y*s
    v=y*c-x*s
    support=(u/(3.5*ma+1.5))**2+(v/(3.4*mi+1.1))**2
    localmax=cv2.dilate(core.reshape(-1,2*r+1),np.ones((3,3),'u1')).reshape(core.shape)
    secondary=(localmax==core)&(core>.21*peak)&(x*x+y*y>2.6**2)&(support<1.1)&(abs(y)<r)
    # A flat trail can have several maxima. Test the saddle in the native
    # smoothed pixels rather than rejecting it for their number.
    multi=np.zeros(len(pts),bool)
    i,j=np.nonzero(secondary)
    if len(i):
        k=(iy[j]//2+r)*(2*r+1)+ix[j]//2+r
        bad=core[i,k]<.78*core[i,j]
        multi[i[bad]]=True
    ok=(peak>8.5*sig)&(ma>1.)&(mi>.57)&(mi<5.2)&(ma/mi>1.031)
    ok&=(np.hypot(cx,cy)<1.45*ma)&~multi[:,None]
    ok&=(~wide if r<38 else ma<11.)
    # The brightest trail in a frame may legitimately have many equal
    # maxima on one line. A saturated disk is flat across both axes.
    high_support=(raw>=ceiling-.004*abs(ceiling))&(support<1)
    thin=(ma>3.1*mi)&(mi<2.1)
    ok&=(high_support.sum(1,keepdims=True)<3)|thin
    if not ok.any():
        return explore,None
    subset=ok[:,0]
    pts=pts[subset]
    z=residual[subset]
    core=core[subset]
    peak=peak[subset]
    sig=sig[subset]
    m=tuple(i[subset] for i in m)
    seed_ratio=m[2]/m[3]
    # Refine eccentricity with progressively wider wings. Do not amplify
    # noise in faint isophotes. Smooth pixel weights avoid hard cutouts.
    for j in range(2):
        cx,cy,ma,mi,c,s=m
        radius=_radius(x,y,(cx,cy,ma+.30,mi+.19,c,s))
        level=(.06 if not j else .033) if r>15 else (.033 if not j else .014)
        limit=np.maximum(sig*1.6,peak*level)
        wing=_ramp((core-limit*.55)/(limit*.85))
        wing*=_ramp(((13. if not j else 15.)-radius)/6.)
        stellar=np.maximum(z,0.)*wing
        m=_moments(stellar,x,y)
    cx,cy,ma,mi,c,s=m
    snr=peak/sig
    ratio=ma/mi
    radius=_radius(x,y,m)
    # Real point sources must be centrally concentrated, have a bounded
    # minor axis, a complete support, and no strong neighbour in the wings.
    r2=x*x+y*y
    end=stellar[:,r2>=(r-1)**2].max(1,keepdims=True)
    concentration=(stellar*(radius<2.)).sum(1,keepdims=True)
    ok=(ratio>1.155+.60/np.maximum(snr,1.))&(mi>.56)&(mi<4.6)&(ma<13.)
    # A faint filament in the measurement annulus can imitate an elongated
    # star. Cross-check the central isophote before following a possible tail.
    inner=np.maximum(core-.36*peak,0.)
    inner[:,r2>36]=0.
    head=_moments(inner,x,y)
    inner_ratio=head[2]/head[3]
    ok&=(inner_ratio>1.067)|(r>15)
    ok&=(seed_ratio>1.05)|(ratio>1.32)
    ok&=(np.hypot(cx,cy)<2.15)|(ma/mi>2.5)
    touches=end>=np.maximum(.04*peak,sig*2.)
    if r<38:
        # A long star may fall below the initial isophote yet still
        # cross this aperture at a few percent of its peak.
        again=pts[(ok&touches&(ratio>1.4))[:,0]]
        if len(again):
            explore=np.vstack((explore,again))
    ok&=(ma>1.)&(ratio<17.)&~touches
    ok&=(concentration>.47*stellar.sum(1,keepdims=True))
    ok&=(np.hypot(cx,cy)<1.8*ma)&(stellar.sum(1,keepdims=True)>3.*peak)
    if not ok.any():
        return explore,None
    subset=ok[:,0]
    pts=pts[subset]
    m=tuple(i[subset] for i in m)
    stellar=stellar[subset]
    weight=wing[subset]
    inner_signal=np.maximum(z[subset]-.16*peak[subset],0.)*weight
    inner_axes=_moments(inner_signal,x,y)
    head_ratio=inner_axes[2]/inner_axes[3]
    # Follow the low-intensity side only for an asymmetric shoulder with
    # a compact head. The third moment determines the direction. Do not
    # use a symmetric expansion, which would also absorb adjacent dust.
    if r==11:
        cx,cy,ma,mi,c,s=m
        u=(x-cx)*c+(y-cy)*s
        v=(y-cy)*c-(x-cx)*s
        skew=(stellar*(u/ma)**3).sum(1,keepdims=True)/stellar.sum(1,keepdims=True)
        f=u*np.sign(skew)
        tail=_ramp((abs(skew)-.13)/.30)*_ramp((ma/mi-1.14)/.27)
        tail*=_ramp((1.47-inner_ratio[subset])/.24)
        tube=(v/(mi+.075*np.maximum(f,0.)))**2+(f/(ma*1.95))**2
        extension=_ramp((12.-tube)/6.)*_ramp((f-.4*ma)/ma)*tail
        extension*=_ramp((core[subset]-.6*sig[subset])/(.005*peak[subset]+sig[subset]))
        weight=np.maximum(weight,extension*_ramp((r-np.maximum(abs(x),abs(y)))/1.5))
        stellar=np.maximum(z[subset],0.)*weight
        m=_moments(stellar,x,y)
    pos=(pts[:,0,None]+iy,pts[:,1,None]+ix)
    samples=a[pos]
    if a.ndim==2:
        samples=samples[...,None]
    # RGB background and positive signal are measured independently. Use
    # the same geometric support and PSF for all three channels to avoid
    # introducing colour fringes. Normalize each channel independently.
    planes=np.stack([_plane(samples[:,:,k],x,y,ring) for k in range(samples.shape[2])],axis=2)
    channels=samples-planes
    # Retain measured high-frequency noise and fine texture in the wing.
    # Limit it by the noise outside the star, never by the peak signal.
    # Reflect independently inside each stamp. No light can seep from one
    # candidate into the next at batch boundaries.
    side=2*r+1
    def padded(data):
        stamps=data.reshape(len(data),side,side,-1)
        return np.pad(stamps,((0,0),(2,2),(0,0),(0,0)),mode='reflect').reshape(-1,side,data.shape[-1])
    def center(data):
        return data.reshape(len(samples),side+4,side,-1)[:,2:-2].reshape(samples.shape)
    blurred=center(cv2.GaussianBlur(padded(samples),(5,5),.86))
    fine=samples-blurred
    scatter=1.4826*np.median(abs(fine[:,ring]),axis=1,keepdims=True)
    energy=center(cv2.blur(padded(abs(fine)),(3,3)))
    tex=fine*np.minimum(1.15,scatter/np.maximum(energy,1.e-23))
    # Include negative noise too. Truncating every negative wing sample
    # would carve dark halos, especially in low-SNR color channels.
    star=(channels-tex)*weight[...,None]
    _retain_wings(star,channels,weight,m,x,y,scatter,snr[subset])
    per_channel=star.sum(1,keepdims=True,dtype='d')
    room=np.maximum(ceiling-np.median(planes[:,ring],axis=1),1.e-19)
    min_area=np.max(per_channel[:,0]/room,axis=1,keepdims=True)*1.1
    psf=_target(stellar,m,x,y,min_area)
    delta=psf[...,None]*per_channel-star
    # A flat channel that fills the core has no usable curvature.
    high=np.max(channels,1,keepdims=True)
    flat=((channels>.992*high)&(weight[...,None]>.5)).sum(1).max(1)
    clipped=((samples>=ceiling)&(weight[...,None]>.5)).sum(1).max(1)
    thin=(m[2][:,0]>3.1*m[3][:,0])&(m[3][:,0]<1.95)
    good=((flat<6)&(clipped<3))|thin
    good&=head_ratio[:,0]>1.105
    good&=(per_channel[:,0].min(1)>0)&(psf.max(1)>.002)
    # Reject a patch exceeding the input headroom instead of clipping
    # individual channels. Allow for signed backgrounds in calibrated FITS.
    good&=((samples+delta).max((1,2))<=ceiling+abs(ceiling)*1.e-6)
    corrected=delta[:,:,0] if a.ndim==2 else delta@np.array([.25,.5,.25])
    aperture=np.maximum(weight,_ramp(psf/(psf.max(1,keepdims=True)*.03)))
    measured=np.maximum(z[subset],0.)*aperture
    shape=_moments(measured,x,y)
    return explore,(pts[good],delta[good].astype('f'),z[subset][good],corrected[good],aperture[good],
                    (shape[2]/shape[3])[good,0],peak[subset][good,0])


def restore(image,sky=None,strength=1.,check=lambda:None,progress=lambda s:None):
    """Round isolated, elongated stars on a copy of the native image."""
    check()
    if (isinstance(strength,bool) or not isinstance(strength,(float,int,np.floating))
            or not 0.<=strength<=1.):
        raise ValueError('별 원형 복원 강도는 0~100% 사이로 설정하세요.')
    a=np.asarray(image,dtype='f')
    active=_active(a,sky)
    out=a.copy(order='C')
    h,w=active.shape
    info=dict(count=0,size=[w,h],noise=0.,before=None,after=None,warning='',
              strength=float(strength),method='local stellar moments and flux-normalized PSF transfer')
    if not strength or not active.any():
        return Result(out,info)
    progress('별 모양과 하늘 노이즈를 측정하는 중…')
    noise=float(_noise(a,active,check))
    info['noise']=noise
    lum=_light(a)
    ceiling=float(np.max(a,where=active if a.ndim==2 else active[...,None],initial=-np.inf))
    pts,soft=_peaks(lum,active,noise,check)
    info['candidates']=len(pts)
    occupied=np.zeros((h,w),'u1')
    best=0.
    before=[];after=[]
    for r in (11,21,38):
        if not len(pts):
            break
        check()
        usable=cv2.erode(active.view('u1'),np.ones((2*r+1,2*r+1),'u1'),
                         borderType=cv2.BORDER_CONSTANT,borderValue=0)
        pts=pts[usable[pts[:,0],pts[:,1]]!=0]
        bigger=[]
        step=max(12,150000//((2*r+1)**2))
        for start in range(0,len(pts),step):
            check()
            progress(f'별 원형 복원  ·  반경 {r} px  ·  {start*100//len(pts)}%')
            p=pts[start:start+step]
            p=p[occupied[p[:,0],p[:,1]]==0]
            if not len(p):
                continue
            expand,patch=_patch(a,lum,soft,p,r,noise,ceiling)
            if len(expand):
                bigger.append(expand)
            if patch is None:
                continue
            centers,delta,signal,dx,weight,ratio,peak=patch
            iy,ix,x,y,_=_grid(r)
            corrected=_moments(np.maximum(signal+strength*dx,0.)*weight,x,y)
            ratio2=(corrected[2]/corrected[3])[:,0]
            for i,(cy,cx) in enumerate(centers):
                if ratio2[i]>=ratio[i]-.001:
                    continue
                sl=np.s_[cy-r:cy+r+1,cx-r:cx+r+1]
                lock=occupied[sl].reshape(-1)
                if lock[len(x)//2] or np.any((lock!=0)&(weight[i]>.35)):
                    continue
                mask=weight[i]>.1
                occupied[cy+iy[mask],cx+ix[mask]]=1
                tile=out[sl]
                change=delta[i].reshape((*tile.shape[:2],-1))
                tile+=np.float32(strength)*(change[...,0] if a.ndim==2 else change)
                score=min(ratio[i],4.)*peak[i]**.45
                if score>best:
                    best=score
                    info['example']=[int(cx),int(cy)]
                before.append(ratio[i]);after.append(ratio2[i])
        pts=np.vstack(bigger) if bigger else []
    check()
    if before:
        info.update(count=len(before),before=float(np.median(before)),after=float(np.median(after)))
    else:
        info['warning']='신뢰할 수 있는 늘어진 별을 찾지 못해 별 모양을 유지했습니다.'
    for top in range(0,h,192):
        check()
        if not np.isfinite(out[top:top+192][active[top:top+192]]).all():
            raise ValueError('복원값이 표현 범위를 벗어났습니다.')
    return Result(out,info)
