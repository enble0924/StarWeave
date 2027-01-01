"""Display finishing. Scientific linear products retain their original color basis."""
from dataclasses import dataclass, replace
import weakref
import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from . import camera_color, vignette
from .background import _smoothstep
from .display import downsample

IDENTITY = ((0.,0.),(1.,1.))


@dataclass(frozen=True)
class Settings:
    camera: float = 0.
    vignette: float = 0.
    separate: bool = False
    stars: float = 1.
    star_saturation: float = 1.
    saturation: float = 1.
    curve: tuple = IDENTITY
    sat_curve: tuple = IDENTITY
    local: float = 0.
    scale: int = 12  # percent of the long edge, not preview pixels
    green: float = 0.
    halo: float = 1.
    elongation: float = 1.


def settings_from_dict(data):
    # A 0.8 recipe replays its original separation until the user opts in.
    if isinstance(data,dict) and not {'halo','elongation'}.intersection(data):
        data=dict(data,halo=0.,elongation=0.)
    if isinstance(data,dict) and 'sat_curve' not in data:
        data=dict(data,sat_curve=IDENTITY)
    if not isinstance(data,dict) or set(data)!=set(Settings.__dataclass_fields__):
        raise ValueError
    def number(x,upper=1.):
        if isinstance(x,bool) or not isinstance(x,(float,int)) or not 0. <= x <= upper:
            raise ValueError
        return float(x)
    if not isinstance(data['separate'],bool) or type(data['scale']) is not int or not 3<=data['scale']<=50:
        raise ValueError
    for key in ('camera','vignette','green','local','stars','saturation','star_saturation','halo','elongation'):
        number(data[key],2. if key in ('stars','saturation','star_saturation') else 1.)
    values=dict(data)
    for key in ('curve','sat_curve'):
        p = data[key]
        if not isinstance(p,(list,tuple)) or not 2<=len(p)<=16:
            raise ValueError
        points = tuple((number(x), number(y)) for x,y in p)
        if (points[0]!=IDENTITY[0] or points[-1]!=IDENTITY[1] or
                any(b[0]-a[0]<.001 or b[1]<a[1] for a,b in zip(points,points[1:]))):
            raise ValueError
        values[key]=points
    return Settings(**values)


def recommended(color, sensor):
    return Settings(camera=.55 if color and sensor else 0.,vignette=.8,separate=True,
                    stars=.84,star_saturation=1.05 if color else 1.,saturation=1.2 if color else 1.,
                    green=.18 if color else 0.,local=.24,
                    curve=((0.,0.),(.15,.132),(.32,.327),(.58,.617),(1.,1.)))


def sensor(doc, settings):
    if doc is None or doc.image.ndim!=3 or doc.meta.get('nonlinear_history'):
        return None
    profile,white = (settings.spcc_profile,settings.spcc_white) if settings.use_spcc else (
        doc.provenance.get('camera_profile',''),doc.provenance.get('camera_white',''))
    return (profile,white) if white and profile.startswith(('osc:','csv:')) else None


def light(a):
    if a.ndim==2:
        return a
    return a[...,0]*.2126 + a[...,1]*.7152 + a[...,2]*.0722


def color_at_light(rgb, value, amount=1.):
    """Fit chroma along the same hue direction instead of clipping each channel."""
    diff = rgb-light(rgb)[...,None]
    hi = np.maximum(np.maximum(diff[...,0],diff[...,1]),diff[...,2])
    lo = np.minimum(np.minimum(diff[...,0],diff[...,1]),diff[...,2])
    gain = np.minimum(amount, (1.-value)/np.maximum(hi,1.e-8))
    gain = np.minimum(gain, value/np.maximum(-lo,1.e-8))
    return value[...,None] + gain[...,None]*diff


def suppress_green(a, strength):
    """SCNR, average neutral protection, with Rec.709 luma preservation."""
    if a.ndim==2 or not strength:
        return a
    b = a.copy()
    excess = np.maximum(a[...,1]-(a[...,0]+a[...,2])*.5,0.)
    b[...,1] -= strength*excess
    corrected = color_at_light(b,light(a))
    return np.where((excess>0)[...,None],corrected,a)


def curve_values(points,x):
    return PchipInterpolator(*zip(*points))(x).astype('f')


def _local_map(lum, valid, scale, check):
    """Clipped local CDFs with bilinear interpolation in position AND intensity.

    Build a single low-frequency correction field for both preview and all
    output strips. Unsupported cells blend toward the identity. Invalid and
    foreground samples never enter a histogram or a blur.
    """
    h,w = lum.shape
    step = max(16.,max(h,w)*scale/100.)
    nx,ny = max(1,round(w/step)),max(1,round(h/step))
    mask = valid.astype('f')
    blur = lambda z: cv2.GaussianBlur(z,(0,0),1.25)
    sm = blur(np.where(valid,lum,0.))/np.maximum(blur(mask),1.e-6)
    bins = 512
    u = np.clip(sm,0.,1.)*bins
    k = np.minimum(u.astype('i'),bins-1)
    fraction = u-k.astype('f')
    xp = np.arange(bins+1,dtype='f')/bins
    tiles = np.zeros((ny,nx,bins+1),'f')
    for i in range(ny):
        check()
        for j in range(nx):
            sl = np.s_[i*h//ny:(i+1)*h//ny,j*w//nx:(j+1)*w//nx]
            m = valid[sl]
            n = int(m.sum())
            if n < max(40,m.size*.25):
                continue
            hist = np.bincount(k[sl][m],minlength=bins)/n
            limited = np.minimum(hist,3./bins)
            # Redistribution is uniform. Center each local transfer about its
            # own median to avoid turning a sky gradient into a grid pattern.
            delta = np.r_[0.,np.cumsum(limited)]-limited.sum()*xp
            center = np.searchsorted(hist.cumsum(),.5)
            delta -= delta[center]
            tiles[i,j] = np.clip(delta,-.12,.12)*min(1.,n/(m.size*.75))
    def weights(length,count):
        pos = np.clip((np.arange(length,dtype='f')+.5)*(count/length)-.5,0,count-1)
        base = pos.astype('i')
        fac = pos-base.astype('f')
        return ((base,1.-fac),(np.minimum(base+1,count-1),fac))
    out = np.zeros((h,w),'f')
    for y,wy in weights(h,ny):
        for x,wx in weights(w,nx):
            check()
            a = tiles[y[:,None],x,k]
            b = tiles[y[:,None],x,k+1]
            out += wy[:,None]*wx*(a+(b-a)*fraction)
    return np.where(valid,out,0.)


def _resized(field,shape,top,n,left,width):
    if field.shape==shape[:2]:
        return field[top:top+n,left:left+width]
    h,w = shape[:2]
    x = (left+np.arange(width,dtype='f')+.5)*(field.shape[1]/w)-.5
    y = (top+np.arange(n,dtype='f')+.5)*(field.shape[0]/h)-.5
    return cv2.remap(field,*np.meshgrid(x,y),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def _local_sky_weight(support):
    """Fade the *correction* into the sky, without blurring image samples.

    Near a ridge, using the histogram's exclusion line as an on/off switch
    prints a second copy of the contour above the land. Measure distance
    to the excluded area in two dimensions, including overhanging objects.
    A zero slope at each end avoids a new edge farther up the sky. Only
    geometry matters here: a single bad detector pixel is not a mountain.
    """
    h, w = support.shape
    width = max(5., min(.05*h, .08*w))
    dist = cv2.distanceTransform(support.astype('uint8'), cv2.DIST_L2, 5)
    return _smoothstep((dist-1.)/width)


@dataclass
class Context:
    info: dict
    starless: np.ndarray | None = None
    sample: np.ndarray | None = None
    local: np.ndarray | None = None
    lut: np.ndarray | None = None
    sat_lut: np.ndarray | None = None


def _tone(linear,plan,s,ctx,top,shape,bits,*,left=0,whole=None):
    from . import develop as dev
    f = s.polish
    a = linear
    if ctx.info.get('vignette',{}).get('reliable'):
        a = vignette.apply(a,ctx.info['vignette'],f.vignette,top=top,shape=whole or shape,left=left)
    if 'camera' in ctx.info:
        pivot = plan.neutral_target if s.neutral else plan.estimate.background
        a = camera_color.apply(a,ctx.info['camera']['matrix'],f.camera,pivot)
    return dev._sky_tone(a,plan,s,top,shape,bits)


def prepare(doc,plan,s,check=lambda:None,progress=lambda s:None):
    """Cache native star separation independently of curves, gains and display."""
    from . import develop as dev, separation
    f = s.polish
    if plan.source is None or plan.source() is not doc.image:
        raise ValueError('다른 사진의 분석 정보입니다. 원본을 다시 여세요.')
    check()
    key = (s.restoration,s.protect)
    cache = plan.polish.copy() if plan.polish.get('source')==key else dict(source=key)
    ctx = Context({})
    src = dev.restored(doc,plan,s,check,progress)
    if f.camera:
        spec = sensor(doc,s)
        if spec:
            try:
                if cache.get('sensor') != spec:
                    cache['matrix'] = camera_color.derive(*spec)
                    cache['sensor'] = spec
                ctx.info['camera'] = cache['matrix']
            except ValueError as exc:
                ctx.info['camera_warning'] = str(exc)
        else:
            ctx.info['camera_warning'] = '실측 센서 응답으로 SPCC를 실행해야 색 변환을 적용할 수 있습니다.'
    if f.vignette:
        vkey = (dev.effective_gains(plan,s),s.neutral,tuple(plan.estimate.background))
        if cache.get('vkey')!=vkey:
            progress('모서리 밝기와 색 편차를 독립 표본으로 확인하는 중…')
            sky = dev._sky(doc,src.shape,.02) if s.protect else None
            cache['model'] = vignette.fit(dev.calibrate(src,plan,s,check),sky,check)
            cache['vkey'] = vkey
        ctx.info['vignette'] = cache['model']
    if f.separate:
        skey=(f.halo,f.elongation)
        if cache.get('separation_key')!=skey:
            sky = dev._sky(doc,src.shape,0.) if s.protect else None
            if 'compact' in cache:
                result=separation.refine(src,cache['compact'],cache['stars'],sky,check,progress,
                                         halo=f.halo,elongation=f.elongation)
            else:
                result=separation.split(src,sky,check,progress,halo=f.halo,elongation=f.elongation,
                                        retain_compact=True)
            check()
            base = result.starless
            cache.update(starless=base,small=downsample(base,1280),stars=result.info,
                         compact=result.compact,separation_key=skey)
            del result
        ctx.starless = cache['starless']
        ctx.sample = dev.calibrate(cache['small'],plan,s,check)
        ctx.info['separation'] = cache['stars']
    else:
        for k in ('starless','small','stars','compact','separation_key'):
            cache.pop(k,None)
    if f.curve!=IDENTITY:
        ctx.lut = curve_values(f.curve,np.linspace(0.,1.,65536))
    if f.sat_curve!=IDENTITY and src.ndim==3:
        ctx.sat_lut = curve_values(f.sat_curve,np.linspace(0.,1.,65536))
    if f.local:
        a = ctx.sample
        if a is None:
            sample = plan.sample if s.restoration is None else plan.restore['sample']
            a = dev.calibrate(sample,plan,s,check)
        lum = light(_tone(a,plan,s,ctx,0,a.shape,16))
        valid = np.isfinite(lum) & ((a!=0).any(2) if a.ndim==3 else (a!=0))
        support = None
        if s.protect and plan.ridge is not None:
            support = dev._distance(plan,a.shape,0,len(a))>.012*len(a)
            if plan.foreground is not None:
                support &= dev._foreground(plan,a.shape,0,len(a)) == 0
            valid &= support
        ctx.local = _local_map(lum, valid, f.scale, check)
        if support is not None:
            # One common field for live preview, 1:1 crops and TIFF strips.
            ctx.local *= _local_sky_weight(support)
    check()
    plan.polish = cache
    return ctx


def render(linear,base,plan,s,ctx,top,shape,bits,*,left=0,whole=None):
    """Return display values and optional sky contribution in the same domain."""
    from . import develop as dev
    f = s.polish
    full = _tone(linear,plan,s,ctx,top,shape,bits,left=left,whole=whole)
    back = _tone(base,plan,s,ctx,top,shape,bits,left=left,whole=whole) if base is not None else full
    sky = suppress_green(back,f.green)
    if ctx.lut is not None or ctx.sat_lut is not None or ctx.local is not None or (sky.ndim==3 and f.saturation!=1.):
        lum = light(sky)
        new = lum
        if ctx.local is not None:
            delta = _resized(ctx.local,whole or shape,top,len(linear),left,linear.shape[1])
            new = np.clip(lum+f.local*delta*_smoothstep(lum/.15)*_smoothstep((1.-lum)/.24),0.,1.)
        if ctx.lut is not None:
            new = np.interp(new,np.linspace(0.,1.,len(ctx.lut)),ctx.lut).astype('f')
        saturation = f.saturation
        if ctx.sat_lut is not None:
            high = np.maximum(np.maximum(sky[...,0],sky[...,1]),sky[...,2])
            low = np.minimum(np.minimum(sky[...,0],sky[...,1]),sky[...,2])
            sat = (high-low)/np.maximum(high,1.e-8)
            mapped = np.interp(sat,np.linspace(0.,1.,len(ctx.sat_lut)),ctx.sat_lut).astype('f')
            # The ratio is bounded near neutral so tiny noise isn't turned into false color.
            saturation *= np.minimum(mapped/np.maximum(sat,1.e-6),3.)
        sky = color_at_light(sky,new,saturation) if sky.ndim==3 else new
    if base is None:
        combined = sky
    elif f.stars==1. and (sky.ndim==2 or f.star_saturation==1.) and sky is back:
        combined = full
    else:
        residual = full-back
        if sky.ndim==3 and f.star_saturation!=1.:
            positive = np.maximum(residual,0.)
            residual = np.minimum(residual,0.)+color_at_light(positive,light(positive),f.star_saturation)
        combined = np.clip(sky+f.stars*residual,0.,1.)
    valid = (np.isfinite(linear).all(2)&(linear!=0).any(2) if linear.ndim==3
             else np.isfinite(linear)&(linear!=0))
    if (s.protect and plan.ridge is not None) or not valid.all():
        alpha = valid.astype('f')
        if s.protect and plan.ridge is not None:
            alpha *= _smoothstep(dev._distance(plan,shape,top,len(linear))/max(1.,shape[0]*.015))
            feather, _ = dev._tree_view(plan,shape,top,len(linear))
            if feather is not None and feather.any():
                trees = dev._foreground(plan,shape,top,len(linear),display=True)
                alpha *= 1.-dev._tree_display(trees,feather,full)
        if linear.ndim==3:
            alpha = alpha[...,None]
        ref = dev._sky_tone(linear,plan,s,top,shape,bits)
        def blend(a):
            return np.where(alpha<=0.,ref,np.where(alpha>=1.,a,ref+alpha*(a-ref)))
        combined = blend(combined)
        if base is not None:
            sky = blend(sky)
    # Signed halo differences live in the linear FITS residual. In Photoshop
    # the base absorbs negative terms so two unsigned layers add exactly.
    return combined, np.minimum(sky,combined) if base is not None else None


def detail(doc,plan,s,center,size,screen,check):
    """Native crop uses the same full-frame support and absolute coordinates as export."""
    from . import develop as dev
    s = dev.automatic(plan,s) if screen else s
    src = dev.restored(doc,plan,s,check)
    h,w = src.shape[:2]
    left,top = (max(0,min(n-size,round(float(p)*n-size/2))) for p,n in zip(center,(w,h)))
    sl = np.s_[top:top+size,left:left+size]
    local = dev._crop_plan(plan,left,size)
    def calibrated(a):
        return dev.calibrate(a[sl],local,s,check,top=top,shape=local.shape)
    def display(a):
        return np.rint(a/np.float32(257.)).astype('uint8')
    linear = calibrated(src)
    before = display(dev.finish(linear,local,s,top=top,shape=local.shape))
    if s.polish is None:
        return before,before,None,None
    ctx = prepare(doc,plan,s,check)
    base = calibrated(ctx.starless) if ctx.starless is not None else None
    result,sky = render(linear,base,local,s,ctx,top,local.shape,16,left=left,whole=src.shape)
    final = display(dev._encode(result,16))
    layer = display(dev._encode(sky,16)) if sky is not None else None
    return before,final,layer,None if layer is None else final-layer


def draft(doc,plan,s,screen,check,*,center=None):
    """Transient, reduced rendering for dragging only. No buffers returned to Plan."""
    from . import develop as dev
    from .background import _ridge_at
    if screen:
        s = dev.automatic(plan,s)
    if center is not None:
        # At 1:1 use a real unscaled crop. If native separation was already
        # measured, retain its surroundings for accurate layer inspection.
        f = s.polish
        if not f.separate or plan.polish.get('separation_key')==(f.halo,f.elongation):
            return detail(doc,plan,s,center,768,False,check)[1:]
        src = dev.restored(doc,plan,s,check)
        h,w = src.shape[:2]
        x,y = (max(0,min(n-768,round(float(p)*n-384))) for p,n in zip(center,(w,h)))
        sl = np.s_[y:y+768,x:x+768]
        proxy=replace(doc,image=src[sl],ridge=doc.ridge[x:x+768]-y if doc.ridge is not None else None,
                      foreground=doc.foreground[sl] if doc.foreground is not None else None)
        local=replace(plan,shape=proxy.image.shape,sample=proxy.image,ridge=proxy.ridge,
                      crop_origin=(x,y),
                      edge=plan.edge[x:x+768] if plan.edge is not None else None,
                      source=weakref.ref(proxy.image),restore={},polish={},cache={})
        return detail(proxy,local,replace(s,restoration=None),(.5,.5),768,False,check)[1:]
    src = plan.restore['sample'] if s.restoration is not None else plan.sample
    frame = downsample(src,448)
    ridge = None if plan.ridge is None else _ridge_at(plan.ridge,frame.shape,plan.shape)
    proxy = replace(doc,image=frame,ridge=ridge)
    opts = replace(s,restoration=None)
    cache = {}
    # Reuse the native separation at its measured scale. If the separation
    # itself was edited only the small proxy will be re-split during dragging.
    f = s.polish
    source = plan.polish
    if source.get('source') == (s.restoration,s.protect):
        cache = dict(source=(None,s.protect))
        for key in ('vkey','model','sensor','matrix'):
            if key in source:
                cache[key] = source[key]
        if f.separate and source.get('separation_key') == (f.halo,f.elongation):
            small = downsample(source['small'],448)
            cache.update(separation_key=source['separation_key'],starless=small,
                         small=small,stars=source['stars'])
    local = replace(plan,shape=frame.shape,sample=frame,ridge=ridge,
                    source=weakref.ref(frame),restore={},polish=cache,cache={})
    check()
    ctx = prepare(proxy,local,opts,check)
    calibrated = dev.calibrate(frame,local,opts,check)
    out,base = render(calibrated,ctx.sample,local,opts,ctx,0,frame.shape,8)
    check()
    def display(a):
        # Preserve the canvas coordinates, zoom and pan across frame changes.
        return cv2.resize(dev._encode(a,8),src.shape[1::-1],interpolation=cv2.INTER_LINEAR)
    full = display(out)
    sky = None if base is None else display(base)
    return full,sky,None if sky is None else full-sky
