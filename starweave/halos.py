"""Measured residual wings of bright stars in linear sensor units.

Subtract only a common, centered component of the remaining light. Opposite
sectors cancel the local background slope. Off-center filaments, other stars
and masked land are excluded from support for a large correction.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def _lum(a):
    return a if a.ndim == 2 else cv2.transform(a, np.array([[.25,.5,.25]],'f'))


def _peaks(image,active,sigma,check):
    # The wider band retains maxima on a saturated plateau. Limit working
    # buffers even when the image is a large memory-mapped RGB array.
    h,w=active.shape
    candidates=[]
    for top in range(0,h,512):
        check()
        start=max(0,top-52)
        stop=min(h,top+564)
        ok=active[start:stop]
        lum=np.where(ok,_lum(image[start:stop]),0.)
        core=cv2.GaussianBlur(lum,(15,15),2.4)
        broad=cv2.blur(core,(51,51))
        feature=core-broad
        good=(feature>60.*sigma)&(core>=cv2.dilate(core,np.ones((19,19),'u1')))
        good &= cv2.erode(ok.view('u1'),np.ones((41,41),'u1'))>0
        good[:top-start]=False
        good[top-start+512:]=False
        # Tiny flat tops are counted once, even for heavily clipped stars.
        if good.any():
            _,_,_,centroids=cv2.connectedComponentsWithStats(good.view('u1'))
            x,y=np.rint(centroids[1:]).astype('i').T
        else:
            continue
        if y.size:
            candidates.append((feature[y,x],y+start,x))
    if not candidates:
        return []
    flux,y,x=(np.concatenate(q) for q in zip(*candidates))
    limit=min(320,max(48,round(h*w/108000)))
    idx=np.argsort(-flux)[:limit]
    return list(zip(y[idx],x[idx],flux[idx]))


def _pairs(a):
    return .5*(a[:,:a.shape[1]//2]+a[:,a.shape[1]//2:])


def _profile(src,back,sigma,peak):
    # Inner spacing resolves sharp rims left by compact-star interpolation.
    span=len(src)//2
    radii=np.arange(0,span-1,2,dtype='f')
    phi=np.arange(64)*np.pi/32
    y=span+np.rint(radii[:,None]*np.sin(phi)).astype('i')
    x=span+np.rint(radii[:,None]*np.cos(phi)).astype('i')
    raw=_lum(src)[y,x]
    center=raw[0,0]
    # Reject displaced peaks, extended ridges and broad stellar associations.
    at16=raw[8]
    inner=np.median(raw[:21],axis=1)
    edge=np.median(inner[-4:])
    contrast=center-edge
    if contrast<26.*sigma:
        return
    # Long, aligned spikes and trailed cores need a directional model.
    # Do not spread their residual flux into a circular subtraction.
    c=np.s_[span-8:span+9,span-8:span+9]
    core=np.maximum(_lum(src[c])-edge-.18*contrast,0.)
    moments=cv2.moments(core)
    trace=moments['mu20']+moments['mu02']
    asymmetry=np.hypot(moments['mu20']-moments['mu02'],2.*moments['mu11'])
    if trace>0 and asymmetry>.70*trace:
        return
    large=inner[3]-edge>.28*contrast
    if large:
        if (contrast<80.*sigma or inner[14]-edge>.20*contrast
                or np.sum(center-raw[13]>.53*contrast)<58
                or np.sum(center-at16>.29*contrast)<38
                or np.percentile(center-raw[11],8)<.25*contrast):
            return
        if inner[6]-edge>.36*contrast and inner[1]-edge<.98*contrast:
            return
        if np.median(_lum(back)[y[:2],x[:2]])-edge>.15*contrast:
            return
    elif (np.sum(center-raw[4]>.36*contrast)<58 or
          np.sum(center-raw[2]>.18*contrast)<56 or
          np.sum(center-at16>.56*contrast)<55):
        return
    soft=cv2.GaussianBlur(back,(9,9),1.7)
    if soft.ndim==2:
        soft=soft[...,None]
    u=soft[y,x].mean(axis=2)
    orig=_pairs(raw)
    pairs=_pairs(soft[y,x])
    levels=pairs.mean(axis=2)
    lum=np.median(levels,axis=1)
    # Estimate the outside level at a sequence of scales, then take the
    # strongest supported decline. Avoid chasing distant sky structure.
    best=0.
    # When the compact-star pass filled a circular support under a diffuse
    # halo, the remaining light can increase to a rim, then decline.
    cover=np.median(abs(raw-_lum(back)[y,x])>2.*sigma,axis=1)
    covered=int(np.argmax(cover<.76))
    for stop in (11,17,25,36,50,68,85):
        if stop>=len(radii):
            continue
        start=round(.79*stop)
        outer=np.median(levels[start:stop+1],axis=0)
        sky=np.median(outer)
        k=np.argmax(lum[1:max(4,min(36,int(.61*stop)))])+1
        neighbors=levels[max(0,k-1):k+2]
        diff=np.median(neighbors,axis=0)-outer
        amp=np.median(diff)
        scatter=1.4826*np.median(abs(diff-amp))
        if amp<max(1.1*sigma,1.25*scatter):
            continue
        if np.count_nonzero(diff>.19*amp)<24:
            continue
        if amp>.037*contrast:
            continue
        # A smooth rising or falling sky without a radial shoulder is
        # inadequate evidence. Test on raw light too, before interpolation.
        rawdrop=np.median(_pairs(raw)[start:stop+1],axis=0)
        rawdiff=_pairs(raw)[max(k,3)]-rawdrop
        if np.count_nonzero(rawdiff>0)<22:
            continue
        # Require a corroborating shoulder around the star. Very broad
        # profiles must also be seen in the original light at medium scale.
        innerlevel=np.median(lum[1:max(4,k+1)])-sky
        if innerlevel<.25*amp:
            continue
        shoulder=np.median(lum[int(.52*stop):start])-sky
        if stop>17 and (shoulder<.008*amp or shoulder>.80*amp):
            continue
        if stop>25 and (k<.33*stop or covered<.29*stop) and np.median(lum[2:max(6,k+2)])-np.median(lum[int(.5*stop):start])<.14*amp:
            continue
        # Measure asymmetry in *single* sectors after removing slope.
        rims=np.median(u[start:stop+1],axis=0)
        asym=rims-np.roll(rims,32)
        harmonics=np.stack([np.sin(phi),np.cos(phi)])
        tilt=(asym@harmonics.T)@harmonics/64.
        delta=np.median(u[max(0,k-1):k+2],axis=0)-rims+tilt*(1.-k/(.9*stop))
        if (delta>.18*amp).sum()<43:
            continue
        # Reject a change dominated by a diffuse outer source.
        a=np.median(orig[max(3,int(.33*stop)):max(5,int(.54*stop))],axis=0)
        far=np.median(orig[start:stop+1],axis=0)
        if np.median(a-far)<.14*amp:
            continue
        if stop>17 and (a>far).sum()<20:
            continue
        if stop>36:
            rr=max(0,int(.5*stop))
            if np.median(lum[rr:rr+3])-sky<.16*amp:
                continue
        # Broad corrections need a consistent decline in several directions,
        # not simply a lone star superposed on a rising nebular background.
        mismatch=np.median(abs(delta-np.median(delta)))
        # Angular variation in the outer sky is particularly harmful on
        # wide profiles. Tighten the tolerance with radius to limit the
        # integrated light a sloping cloud could lose to a chance alignment.
        rough=np.median(abs(rims-tilt-np.median(rims-tilt)))
        if stop>17 and max(mismatch,rough)>max(.085,7./stop)*amp:
            continue
        # Even symmetric outer rings may enclose an elongated cloud.
        # Inspect the quadrupole through the middle of the profile.
        if stop>36:
            mid=np.median(levels[round(.40*stop):round(.67*stop)],axis=0)
            angles=2.*phi[:len(mid)]
            m=mid-np.median(mid)
            quadrupole=np.hypot(m@np.cos(angles),m@np.sin(angles))*2./len(mid)
            if quadrupole>.20*amp:
                continue
        quality=(amp-.30*scatter)/(1.+.002*stop)
        if stop>25 and k<.35*stop and np.median(lum[int(.58*stop):start])-sky<.05*amp:
            quality*=.67
        if quality>best:
            best=quality
            choice=(stop,start,k,amp,scatter,mismatch)
    if best==0.:
        return
    stop,start,k,amp,scatter,mismatch=choice
    # Estimate each channel separately from robust diametric samples.
    p=np.median(pairs[:stop+1],axis=1)
    baseline=np.median(p[round(.90*stop):],axis=0)
    profile=p-baseline
    profile=gaussian_filter1d(profile,.84,axis=0,mode='nearest')
    profile=np.maximum(profile-.10*sigma,0.)
    # Limit chroma at faint annuli, avoiding a color imprint in neutral sky.
    radial=profile.mean(axis=1,keepdims=True)
    profile=np.minimum(profile,2.4*radial)
    if len(profile)>9:
        profile[0]=profile[1]
    # Taper toward the reference annulus. Do not extend an isolated bright
    # knot on a cloud into a second artificial ring.
    end=round(.85*stop)
    profile[end:]*=np.linspace(1.,0.,stop-end+1)[:,None]
    gain=np.clip(1.-.48*max(scatter,mismatch)/amp,.50,.98)
    return profile.astype('f'),gain,float(amp/sigma),covered


def _filled_core(source,tile,correction,covered,sigma,distance):
    """Reconcile a previous compact fill with the newly measured RGB wing.

    A radial subtraction alone leaves the old interpolated disk's colour
    gradient visible, most noticeably on bright stars with lateral colour.
    Constrain only the already-replaced center. Sample its new local sky
    outside the fill and preserve texture still measured in the source.
    """
    radius=len(tile)//2
    if covered<4 or radius<24:
        return correction
    support=min(.64*radius,2.55*covered)
    ring=(distance>.34*radius)&(distance<.48*radius)
    estimate=tile-correction
    # Estimate the local slope from opposite halves, insensitive to
    # additional bright stars in the wings. distance uses two-pixel bins.
    v,u=np.mgrid[-radius:radius+1,-radius:radius+1].astype('f')
    sky=np.median(estimate[ring],axis=0)
    model=sky
    for coord in [u,v]:
        right=ring&(coord>.32*radius)
        left=ring&(coord<-.32*radius)
        slope=(np.median(estimate[right],axis=0)-np.median(estimate[left],axis=0))/(2.*np.median(coord[right]))
        model=model+slope*(coord if tile.ndim==2 else coord[...,None])
    # Do not synthesize detail at saturation, or extend a nearby star.
    fine=source-cv2.GaussianBlur(source,(7,7),1.05)
    scatter=np.minimum(np.median(abs(fine[ring]),axis=0)*1.4826,3.*sigma)
    energy=cv2.GaussianBlur(abs(fine),(7,7),1.25)
    ratio=energy/np.maximum(scatter,sigma*.001)
    fine*=np.minimum(1.1,1./np.maximum(ratio,.01))/np.maximum(1.,ratio/5.)
    model+=np.clip(fine,-2.25*scatter,2.25*scatter)
    w=np.clip((1.-distance*2./support)*3.,0.,1.)
    # Keep transitions soft even for double stars with partly shared wings.
    w*=w*(3.-2.*w)
    if tile.ndim==3:
        w=w[...,None]
    return correction+.98*w*(estimate-model)


def refine(image,starless,active,sigma,strength,check=lambda:None,progress=lambda text:None):
    """Move residual halo light from the sky to the stellar layer in place."""
    check()
    if not 0.<=strength<=1.:
        raise ValueError('후광 분리 강도는 0~100% 사이여야 합니다.')
    out=dict(count=0,method='opposing annular sectors',candidates=0,largest_radius=0)
    if not strength or min(active.shape)<96:
        return out
    sigma=max(float(sigma),1.e-19)
    progress('밝은 별의 후광과 주변 하늘을 측정하는 중…')
    peaks=_peaks(image,active,sigma,check)
    h,w=active.shape
    out['candidates']=len(peaks)
    best=0.
    for i,(j,k,peak) in enumerate(peaks):
        if i%8==0:
            check()
        y,x=int(j),int(k)
        span=min(184,y,h-1-y,x,w-1-x)
        if span<42:
            continue
        crop=np.s_[y-span:y+span+1,x-span:x+span+1]
        valid=active[crop]
        if not valid.all():
            v,u=np.nonzero(~valid)
            span=int(np.maximum(abs(v-span),abs(u-span)).min())-1
            if span<42:
                continue
            crop=np.s_[y-span:y+span+1,x-span:x+span+1]
        result=_profile(image[crop],starless[crop],sigma,peak)
        if result is None:
            continue
        profile,gain,snr,covered=result
        radius=2*(len(profile)-1)
        axis=np.arange(-radius,radius+1,dtype='f')
        distance=np.minimum(np.hypot(axis,axis[:,None])*.5,len(profile)-1)
        left=np.minimum(distance.astype('i'),len(profile)-2)
        t=(distance-left.astype('f'))[...,None]
        correction=profile[left]*(1.-t)+profile[left+1]*t
        tile=starless[y-radius:y+radius+1,x-radius:x+radius+1]
        if tile.ndim==2:
            correction=correction[...,0]
        correction*=np.float32(gain)
        if snr>=3.5 and covered>=4:
            source=image[y-radius:y+radius+1,x-radius:x+radius+1]
            correction=_filled_core(source,tile,correction,covered,sigma,distance)
        tile-=correction*np.float32(strength)
        score=gain*snr**.25*min(radius,70)*peak**.58
        if score>best:
            out['example']=[x,y]
            best=score
        out['count']+=1
        out['largest_radius']=max(out['largest_radius'],radius)
    check()
    return out

