"""Find transient straight tracks on a registered sky, without altering originals.

Only the exposure crossed by a track loses samples.  No interpolation or
inpainting is used. A majority image protects persistent stars and structures.
"""
from __future__ import annotations

import cv2
import numpy as np


def _thumbnail(frame, size):
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        # Equal weighting also admits red or blue navigation lights.
        small = cv2.transform(small, np.full((1, 3), 1/3, np.float32))
    return small


def _background(frames):
    """Bound peak memory while evaluating the temporal median with missing data."""
    h, w = frames[0].shape
    output = np.empty((h, w), np.float32)
    for top in range(0, h, 96):
        sl = slice(top, top+96)
        a = np.stack([f[sl] for f in frames], axis=-1)
        n = np.isfinite(a).sum(axis=-1)
        a.sort(axis=-1)
        # Lower of the two middle values for an even count. A single bright
        # outlier cannot contaminate the model near incomplete footprints.
        m = np.take_along_axis(a, (np.maximum(n-1, 0)//2)[..., None], axis=-1)[..., 0]
        output[sl] = np.where(n >= 2, m, np.nan)
    return output


def _verify(response, line, frame, sky):
    """Verify repeated positive excursions relative to both flanks of a track."""
    h, w = response.shape
    x0, y0, x1, y1 = map(int, line)
    length = np.hypot(x1-x0,y1-y0)
    steps = max(2, round(length))
    s = np.arange(steps)/steps
    t = np.arange(-10,11)[:,None]
    x = np.rint(x0+(x1-x0)*s - t*(y1-y0)/length).astype(np.int32)
    y = np.rint(y0+(y1-y0)*s + t*(x1-x0)/length).astype(np.int32)
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(axis=0)
    if inside.sum() < .75*steps:
        return None
    patch = response[y[:,inside],x[:,inside]]
    core = patch[9:12].max(axis=0)
    flanks = np.maximum(np.median(patch[:4],axis=0), np.median(patch[-4:],axis=0))
    support = (core > 3.) & (core-flanks > 3.)
    # Require spatially distributed support, also allowing regular blinking.
    if support.mean() < .24 or sum(a.mean() > .13 for a in np.array_split(support,6)) < 5:
        return None
    if np.median(core - flanks) < 1.65 and np.mean(core > 6.) < .22:
        return None
    # A moving building edge or a dark branch leaves a positive residual on
    # one side. Require an actual bright ridge in the source, and a relatively
    # smooth temporal background across the same cross sections. This also
    # suppresses diffraction spikes and structure in bright extended objects.
    xx, yy = x[:,inside][:,support], y[:,inside][:,support]
    source, common = frame[yy,xx], sky[yy,xx]
    brightness = source[9:12].max(axis=0)
    contrast = brightness - np.maximum(np.median(source[:5],axis=0),np.median(source[-5:],axis=0))
    variation = np.percentile(common,90,axis=0) - np.percentile(common,10,axis=0)
    positive = brightness - np.median(common[8:13],axis=0)
    if np.mean((contrast > 1.1*variation) & (positive > variation)) < .63:
        return None
    # Reject a shift of a high-contrast wall, branches, or a fixed aerial:
    # both sides should be roughly the same sky. Compare perpendicular profiles
    # beyond the immediate line to avoid a second parallel edge at its side.
    broad = np.arange(-24,25)[:,None]
    bx = np.rint(x0+(x1-x0)*s - broad*(y1-y0)/length).astype(np.int32)
    by = np.rint(y0+(y1-y0)*s + broad*(x1-x0)/length).astype(np.int32)
    inside = ((bx >= 0) & (bx < w) & (by >= 0) & (by < h)).all(axis=0)
    if inside.mean() < .58:
        return None
    strip = sky[by[:,inside],bx[:,inside]]
    level = np.median(strip,axis=1)
    if not np.isfinite(level).all():
        return None
    wide_range = np.percentile(level,96)-np.percentile(level,4)
    if wide_range > .6*np.median(positive):
        return None
    connected = np.median(patch[:,support],axis=1) > 1.4
    active = np.flatnonzero(connected)
    if not active.size or connected[:3].all() or connected[-3:].all():
        return None
    half_width = int(np.clip(max(10-active[0], active[-1]-10)+2, 3, 9))
    return (x0,y0,x1,y1,half_width)


def _segments(frame, sky, usable):
    h, w = sky.shape
    valid = np.isfinite(frame) & np.isfinite(sky) & usable
    if valid.sum() < 1024:
        return []
    difference = np.where(valid, frame - sky, 0.).astype(np.float32)
    # Remove only large-scale change for detection, never from the stack.
    difference -= np.median(difference[valid][::5])
    difference[~valid] = 0.
    narrow = cv2.GaussianBlur(difference,(5,5),.85)
    wide = cv2.GaussianBlur(difference,(25,25),4.)
    response = narrow-wide
    safe = cv2.erode(valid.astype(np.uint8),np.ones((19,19),np.uint8)).astype(bool)
    sample = response[::3,::3][safe[::3,::3]]
    if len(sample) < 128:
        return []
    center = np.median(sample)
    scale = max(1e-12, float(np.median(abs(sample-center)))*1.4826,
                float(np.median(abs(sky[valid][::13])))*1e-7)
    response -= center
    response /= scale
    response[~safe] = 0.
    # Bound candidate density on rich fields and avoid unrestricted Hough
    # voting for every star when alignment or transparency is poor.
    threshold = max(3.7,float(np.percentile(sample,99.55)-center)/scale)
    seeds = (response > threshold).astype(np.uint8)
    min_length = max(40, round(.065*max(h,w)))
    if seeds.sum() < min_length*.4:
        return []
    lines = cv2.HoughLinesP(seeds, 1, np.pi/720, threshold=max(18,int(min_length*.39)),
                            minLineLength=int(min_length*.75),maxLineGap=max(7,int(min_length*.18)))
    if lines is None:
        return []
    found = []
    covered = np.zeros_like(seeds)
    lines = lines.reshape(-1,4)  # OpenCV 4 and 5 return different shapes.
    for i in np.argsort(-np.hypot(lines[:,2]-lines[:,0],lines[:,3]-lines[:,1]))[:180]:
        x0,y0,x1,y1 = map(int,lines[i])
        if np.hypot(x1-x0,y1-y0) < min_length:
            continue
        if covered[y0,x0] and covered[y1,x1] and covered[(y0+y1)//2,(x0+x1)//2]:
            continue
        candidate = _verify(response,lines[i],frame,sky)
        if candidate:
            found.append(candidate)
            cv2.line(covered,(x0,y0),(x1,y1),1,2*candidate[-1]+1)
    # An implausible area is more likely to be widespread registration
    # failure or a changing horizon than a group of transient objects.
    if covered.sum() > .055 * valid.sum():
        return []
    # A thicket of short, intersecting edges is typical of wind-blown
    # foliage. Long single paths and parallel aircraft lights remain valid.
    if len(found) > 3:
        packed = np.asarray(found)
        angle = np.arctan2(packed[:,3]-packed[:,1],packed[:,2]-packed[:,0])
        if abs(np.mean(np.exp(2j*angle))) < .97:
            found = [item for item in found if np.hypot(item[0]-item[2],item[1]-item[3]) > 2.2*min_length]
    return found


def detect(cache, reference, ridge, n, tick):
    """Return short lists of line endpoints and radii in full image coordinates."""
    if n < 3:
        return [[] for _ in range(n)]
    h,w = reference.shape[:2]
    factor = max(1.,max(h,w)/2000)
    sw, sh = round(w/factor),round(h/factor)
    sx, sy = w/sw, h/sh
    usable = np.ones((sh,sw),bool)
    if ridge is not None:
        sky_edge = np.interp((np.arange(sw)+.5)*sx-.5, np.arange(w), ridge)
        usable = (np.arange(sh)[:,None]+.5)*sy < sky_edge - max(12.,.017*h)
    ids = np.linspace(0,n-1,min(n,11)).round().astype(int).tolist()
    previews = {}
    tracks = []
    with cache.open('rb') as handle:
        def load(i):
            if not i:
                return _thumbnail(reference,(sw,sh))
            frame = np.memmap(handle, mode='r', dtype=np.float32, shape=reference.shape,
                              offset=(i-1)*reference.nbytes)
            try:
                return _thumbnail(frame,(sw,sh))
            finally:
                frame._mmap.close()

        for k, i in enumerate(ids):
            tick(.27*k/len(ids))
            previews[i] = load(i)
        sky = _background(list(previews.values()))
        for i in range(n):
            tick(.27+.73*i/n)
            source = previews.pop(i) if i in previews else load(i)
            lines = _segments(source, sky, usable)
            tracks.append([[round((x0+.5)*sx-.5),round((y0+.5)*sy-.5),
                            round((x1+.5)*sx-.5),round((y1+.5)*sy-.5),round(radius*factor)]
                           for x0,y0,x1,y1,radius in lines])
    return _unique(tracks)


def _unique(tracks):
    """Do not erase a repeated structure observed in adjacent exposures."""
    if sum(map(bool,tracks)) < 2:
        return tracks
    def same(a, b):
        x,y,u,v,r = a
        dx,dy = u-x,v-y
        norm = max(1.,np.hypot(dx,dy))
        dx,dy = dx/norm,dy/norm
        j,k,l,m,s = b
        if abs((j-l)*dy-(k-m)*dx) > .12*np.hypot(j-l,k-m):
            return False
        # Test coincidence of the two centerlines over a real overlap,
        # not end-to-end motion across the field.
        if abs((j+l-2*x)*dy-(k+m-2*y)*dx) > 2*(r+s):
            return False
        low,high = sorted(((j-x)*dx+(k-y)*dy,(l-x)*dx+(m-y)*dy))
        return min(norm,high)-max(0.,low) > .45*min(norm,high-low)
    return [[a for a in items if not any(same(a,b) for j,other in enumerate(tracks)
                                         if i != j for b in other)]
            for i,items in enumerate(tracks)]


def band(tracks, top, bottom, width, ridge, height):
    """Rasterize sparse corridors only where a row band intersects a track."""
    mask = None
    for i, lines in enumerate(tracks):
        for x0,y0,x1,y1,r in lines:
            if min(y0,y1)-r-2 >= bottom or max(y0,y1)+r+2 < top:
                continue
            if mask is None:
                mask = np.zeros((len(tracks), bottom-top,width),np.uint8)
            cv2.line(mask[i],(x0,y0-top),(x1,y1-top),1,2*r)
    if mask is not None:
        if ridge is not None:
            mask &= (np.arange(top,bottom)[:,None] < ridge[None,:] - max(12.,.017*height))
        return mask.view(bool)
    return None
