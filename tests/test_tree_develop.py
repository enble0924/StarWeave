"""A landscape's overhanging branches survive linear and display edits."""
from dataclasses import replace

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from astropy.wcs import WCS

from starweave import background as bg, background_io as bio, develop as d
from starweave import develop_io as io, finishing, restoration
from starweave.platesolve import Solution


def scene(mono=False, width=384):
    y, x = np.mgrid[:289, :width]
    rng = np.random.default_rng(811)
    a = rng.normal(100., 1., x.shape) + .08*y + .01*x
    tree = ((x < 160) & (abs(y+.6*x-110) < 4)) | ((x < 100) & (abs(y+.17*x-42) < 1))
    tree |= (x < 27) & (y < 220) & (y >= 37)
    a[tree | (y >= 220)] *= .26
    for xc, yc in [(71, 60), (271, 100), (82, 126)]:
        a += 320*np.exp(-((x-xc)**2+(y-yc)**2)/3.)
    if not mono:
        a = a[...,None]*[.92,1.15,.8]
    return d.Document(a.astype('f'), {}, np.full(width, 220.), foreground=tree)


@pytest.mark.parametrize('mono', [False, True])
def test_tree_not_sky_in_samples_edits_bands_and_detail(mono):
    doc = scene(mono)
    a, trees = doc.image, doc.foreground
    p = d.prepare(doc)
    sky = d._sky(doc,a.shape,0.)
    assert not np.any(sky[trees]) and sky[60,71]
    assert not np.any(p.region[trees])
    assert np.shares_memory(d._foreground(p, a.shape, 16, 25), trees)
    s = d.automatic(p,d.Settings(gains=(1.11,.91,1.03),auto_color=False,
                    restoration=restoration.Settings(strength=.25,fwhm=2.6,iterations=2),
                    polish=finishing.recommended(not mono,False)))
    restored = d.restored(doc,p,s)
    np.testing.assert_array_equal(restored[trees],a[trees])
    b = d.calibrate(restored,p,s)
    np.testing.assert_array_equal(b[trees],a[trees])
    np.testing.assert_array_equal(b[220:],a[220:])
    if not mono:
        assert not np.array_equal(b[60,71],a[60,71])
        unprotected = d.calibrate(a,p,replace(s,protect=False))
        assert not np.array_equal(unprotected[trees],a[trees])
    else:
        assert not np.array_equal(d.finish(a,p,s)[trees],
                                  d.finish(a,p,replace(s,protect=False))[trees])
    full = d.finish(b,p,s)
    np.testing.assert_array_equal(full[trees],bg.stretch(a,p.ground,bits=16)[trees])
    strips = np.concatenate([d.finish(b[i:i+29],p,s,top=i,shape=a.shape)
                             for i in range(0,len(a),29)])
    np.testing.assert_array_equal(strips,full)
    preview = d.preview(doc,p,s)
    assert np.all(preview.hist_out.sum(1) == sky.sum())
    np.testing.assert_array_equal(preview.after[trees],preview.before[trees])
    assert not preview.stars[trees].any()
    sl = np.s_[17:113,43:139]
    center = (91/a.shape[1],65/len(a))
    _,detail = d.detail(doc,p,s,center,96)
    np.testing.assert_array_equal(detail, d.finish(b,p,s,bits=8)[sl])
    _,after,_,stars = finishing.detail(doc,p,s,center,96,False,lambda:None)
    assert not stars[trees[sl]].any()
    ctx = finishing.prepare(doc,p,s)
    base = d.calibrate(ctx.starless,p,s)
    rendered = finishing.render(b,base,p,s,ctx,0,a.shape,16)[0]
    np.testing.assert_array_equal(after, np.rint(d._encode(rendered[sl],16)/257.).astype('uint8'))


def test_stack_background_verified_tiffs_and_linear_layers(tmp_path):
    doc = scene()
    image, tree = doc.image, doc.foreground
    primary = fits.PrimaryHDU(np.moveaxis(image,-1,0))
    primary.header.update(TERRAIN=True,CREATOR='StarWeave 0.13.0')
    line = fits.ImageHDU(doc.ridge,name='SKYLINE')
    line.header['SWORIGIN'] = 0
    path = tmp_path/'stack.fits'
    fits.HDUList([primary,line,fits.ImageHDU(tree.astype('u1'),name='FOREGROUND')]).writeto(path)
    stack = io.load_file(path)
    np.testing.assert_array_equal(stack.foreground,tree)
    s = bg.Settings(mode='landscape',ridge=((0.,220/288),(1.,220/288)))
    m = bg.fit(stack.image,s,foreground=stack.foreground)
    relayed = io.from_background(stack.image,stack.meta,m,s)
    assert relayed.foreground is m.foreground
    assert 'foreground_gain' in relayed.provenance
    folder = bio.save_result(tmp_path,stack.image,stack.meta,m,s,(0.,500.))
    for name in ('corrected.fits','corrected_16bit.tif'):
        recovered = io.load_file(folder/name)
        np.testing.assert_array_equal(recovered.foreground,tree)
        np.testing.assert_array_equal(recovered.ridge,relayed.ridge)
        assert recovered.provenance['foreground_gain'] == m.info['foreground_gain']
    p = d.prepare(relayed)
    opts = d.automatic(p,d.Settings(gains=(1.1,.94,.85),polish=finishing.recommended(True,False)))
    out = io.save_result(tmp_path,relayed,p,opts)
    for name in ('calibrated.fits','calibrated_16bit.tif'):
        recovered = io.load_file(out/name)
        np.testing.assert_array_equal(recovered.foreground,tree)
        np.testing.assert_array_equal(recovered.ridge,relayed.ridge)
        assert recovered.provenance['foreground_gain'] == m.info['foreground_gain']
    for name in ('calibrated','starless','stars'):
        with fits.open(out/(name+'.fits')) as hdus:
            assert [h.name for h in hdus].count('FOREGROUND') == 1
            np.testing.assert_array_equal(hdus['FOREGROUND'].data,tree)
            native = np.moveaxis(hdus[0].data,0,-1)
            np.testing.assert_array_equal(native[tree],0. if name=='stars' else image[tree])
    final = tifffile.imread(out/'final_16bit.tif')
    before = bg.presentation(relayed.image,m,(0.,500.),bits=16)
    np.testing.assert_array_equal(final[tree], before[tree])
    assert not tifffile.imread(out/'stars_16bit.tif')[tree].any()
    xy = np.arange(32,dtype=float).reshape(-1,2)+40.
    p.solution = Solution(WCS(naxis=2),dict(matches=len(xy),rms_px=.12),xy)
    solved = io.load_file(io.save_wcs(tmp_path,relayed,p)/'solved.fits')
    assert solved.provenance['foreground_gain'] == m.info['foreground_gain']
    np.testing.assert_array_equal(solved.foreground,tree)
    np.testing.assert_array_equal(solved.ridge,relayed.ridge)


def test_resized_preview_and_live_draft_preserve_branches():
    doc = scene(width=1560)
    p = d.prepare(doc)
    s = d.automatic(p,d.Settings(gains=(.8,1.2,1.1),polish=finishing.Settings(green=.8)))
    v = d.preview(doc,p,s)
    mask = bg.foreground_at(doc.foreground,p.sample.shape)
    assert np.any(mask == 1) and np.any((mask>0) & (mask<1))
    np.testing.assert_array_equal(v.before[mask==1], v.after[mask==1])
    assert not p.region[mask>0].any()
    draft = finishing.draft(doc,p,s,False,lambda:None)[0]
    assert draft.shape == v.after.shape
    np.testing.assert_allclose(draft[90,7],v.after[90,7],atol=3)
    doc.provenance['foreground_gain'] = np.linspace(.5,2.,32*32).reshape(32,32).tolist()
    p = d.prepare(doc)
    s = replace(s,polish=finishing.Settings(separate=True,halo=0.,elongation=0.))
    # Select a crop which excludes the outer trunk but includes a thin twig.
    left = 48
    crop = np.s_[:,left:left+768]
    tree = doc.foreground[crop]
    assert tree.any()
    draft,_,stars = finishing.draft(doc,p,s,False,lambda:None,center=((left+384)/1560,.5))
    assert not stars[tree].any()
    expected = d.finish(doc.image,p,s)[crop]
    np.testing.assert_array_equal(draft[tree],np.rint(expected[tree]/257.).astype('uint8'))
    with pytest.raises(ValueError,match='마스크'):
        d.prepare(replace(doc,foreground=doc.foreground[:,:-1]))
