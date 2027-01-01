"""Reconstruct sky below bright, flat-topped stars whose center lacks curvature."""
import cv2
import numpy as np


def _lum(a):
    if a.ndim == 2:
        return a
    return cv2.transform(a,np.array([[.25,.5,.25]],'f'))


def _plane(ring,u,v,mask):
    # Fit a color gradient in the outskirts. Iteratively trim companions
    # and isolated color defects, using one accepted sample set for all RGB.
    b=ring[mask]
    coords=np.column_stack((np.ones(len(b),'f'),u[mask],v[mask]))
    keep=np.ones(len(b),bool)
    for _ in range(3):
        beta=np.linalg.lstsq(coords[keep],b[keep],rcond=None)[0]
        resid=abs(b-coords@beta)
        error=resid if resid.ndim==1 else np.mean(resid,axis=1)
        cut=np.median(error)*3.8
        keep=error<=cut
        if keep.sum()<len(b)//2:
            break
    return beta


def _model(original,background,active,x,y,width,height,sigma,strength):
    # Centering on the plateau, even when the maximum is a cosmic ray,
    # avoids making false doubles from opposing sides of a bright star.
    r=max(width,height)*.5
    span=min(104,round(5*r+24),x,y,original.shape[1]-x-1,len(original)-y-1)
    if span<max(22,3*r+8):
        return 0.
    sl=np.s_[y-span:y+span+1,x-span:x+span+1]
    valid=active[sl]
    if not valid.all():
        return 0.
    a=original[sl]
    out=background[sl]
    lum=_lum(a)
    yy,xx=np.mgrid[-span:span+1,-span:span+1].astype('f')
    rad=np.hypot(xx,yy)
    peak=float(np.median(lum[rad<r*.6]))
    angle=np.linspace(0,2*np.pi,32,endpoint=False)
    rr=np.arange(1,span,dtype='f')
    iy=np.rint(np.sin(angle[:,None])*rr).astype('i')+span
    ix=np.rint(np.cos(angle[:,None])*rr).astype('i')+span
    profiles=cv2.GaussianBlur(lum,(5,5),1.)[iy,ix]
    outer=np.median(profiles[:,-7:],axis=1)
    flux=peak-np.median(outer)
    if flux<18*sigma:
        return 0.
    scaled=(profiles-outer[:,None])/flux
    # Require a compact, well bounded shoulder in most directions and a
    # return to local sky. Diffuse emission often fails the latter test.
    half=np.argmax(scaled<.50,axis=1)+1
    wing=np.argmax(scaled<.055,axis=1)+1
    # A smooth cloud may contain the brightest point in a frame. A broad
    # peak needs an actual clipped plateau followed by steep shoulders.
    if np.median(half)>12 and (np.median(half)>1.55*r or
            np.median(lum[rad<.35*r])-np.median(lum[(rad>.55*r)&(rad<.73*r)])>.048*flux):
        return 0.
    good=(wing>half)&(half>r*.59)&(wing<.72*span)&(wing<2.7*half+2)
    if good.sum()<24 or np.percentile(half,90)>np.percentile(half,10)*1.7+1:
        return 0.
    limit=min(.83*span,1.6*np.percentile(wing[good],85)+1)
    annulus=(rad>=limit)&(rad<span)
    baseline=np.median(lum[annulus])
    # Do not replace an extended cloud with a hole on the basis of a
    # single hot patch. Check whether the old residual is significant.
    test=rad<np.median(wing[good])
    rem=_lum(out)-baseline
    excess=np.percentile(rem[test],90)
    if excess<max(3.*sigma,.008*flux):
        return 0.
    coeff=_plane(out,xx,yy,annulus)
    surface=coeff[0]+xx[...,None]*coeff[1]+yy[...,None]*coeff[2] if a.ndim==3 else coeff[0]+xx*coeff[1]+yy*coeff[2]
    # Retain real fine structure where it is measurable. Limit the local
    # gain so a clipped plateau cannot amplify quantisation or make up
    # texture, and damp high-pass ridges from the sharp edge of the disk.
    fine=a-cv2.GaussianBlur(a,(0,0),1.15)
    scatter=np.median(abs(fine[annulus]),axis=0)*1.4826
    if np.max(scatter)>1.e-6*flux:
        local=cv2.GaussianBlur(abs(fine),(0,0),1.65)*1.2533
        scale=np.maximum(scatter,1.e-7*flux)
        detail=fine*np.minimum(1.18,scale/np.maximum(local,scale*.01))
        surface+=2.8*scatter*np.tanh(detail/(2.8*scale))
    # Fade into the existing interpolation well inside the estimated wing.
    t=np.clip((limit-rad)/(.43*limit),0.,1.)
    weight=strength*(t*t*(3.-2.*t))
    if a.ndim==3:
        weight=weight[...,None]
    out[:]=out+weight*(surface-out)
    return float(excess/flux)


def refine(image,starless,active,sigma,strength,check,progress):
    info={'count':0}
    if not strength or min(active.shape)<64:
        return info
    check()
    progress('넓게 포화된 별의 중심과 주변 밝기를 확인하는 중…')
    lum=_lum(image)
    small=lum[::4,::4][active[::4,::4]]
    if small.size<64:
        return info
    pedestal=np.median(small)
    high=np.max(lum,where=active,initial=-np.inf)
    if high-pedestal<=18.*sigma:
        return info
    mask=(lum>pedestal+.81*(high-pedestal)) & active
    del lum
    if mask.sum()<12:
        return info
    # Opening removes narrow stars and very long thin tracks; both are
    # handled by the other stages. Large nonstellar regions stay connected.
    mask=cv2.morphologyEx(mask.view('u1'),cv2.MORPH_OPEN,np.ones((3,3),'u1'))
    check()
    _,labels,stats,centers=cv2.connectedComponentsWithStats(mask)
    del labels
    best=0.
    for i in np.argsort(-stats[:,4])[:1025]:
        if not i:
            continue
        _,_,width,height,area=map(int,stats[i])
        if area<12:
            break
        if max(width,height)>54 or max(width,height)>min(width,height)*1.65 or area<.49*width*height:
            continue
        check()
        x,y=map(int,np.rint(centers[i]))
        score=_model(image,starless,active,x,y,width,height,sigma,strength)
        if score>0:
            info['count']+=1
            if score>best:
                best=score
                info['example']=[x,y]
    return info
