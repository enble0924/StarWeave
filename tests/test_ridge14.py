"""Finishing should never stamp the histogram exclusion line into the sky."""
from dataclasses import replace

import numpy as np
import pytest

from starweave import develop as dev, finishing as fin


def test_distance_fade_is_smooth_and_preserves_distant_sky():
    support = np.ones((512, 640), bool)
    support[385:] = False
    support[55:201, :44] = False  # branch protruding from the side
    w = fin._local_sky_weight(support)
    assert w.dtype == np.float32
    np.testing.assert_array_equal(w[~support], 0.)
    np.testing.assert_array_equal(w[:340, 180:], 1.)
    assert np.max(np.abs(np.diff(w[:, 320]))) < .065
    assert np.max(np.abs(np.diff(w[130]))) < .065
    assert np.max(abs(np.diff(w[:, 320], n=2))) < .012
    assert np.all(np.diff(w[:, 320]) <= 0)
    assert np.all(np.diff(w[130]) >= 0)
    assert np.all(fin._local_sky_weight(np.ones_like(support)) == 1.)
    assert not np.any(fin._local_sky_weight(~np.ones_like(support)))


@pytest.mark.parametrize("inverted", (False, True))
def test_real_finishing_uses_soft_support_and_reuses_it_for_strips(monkeypatch, inverted):
    h,w = 400,512
    y,x = np.mgrid[:h,:w]
    line = (85 if inverted else 300)+19*np.sin(.033*x[0])
    d = (line-y)*(-1 if inverted else 1)
    tree = np.zeros((h,w), bool)
    tree[160:220, :35] = True
    rng = np.random.default_rng(152)
    a = np.where((d<=0)|tree,1200.,4900.) + rng.normal(0, 12, (h,w))
    a[150,330] = np.nan
    doc = dev.Document(a.astype('f'), {}, line, inverted, foreground=tree)
    p = dev.prepare(doc)
    s = dev.automatic(p, dev.Settings(polish=fin.Settings(local=1.)))
    seen = []
    def constant_local(lum, valid, scale, check):
        # Worst case: a strongly nonzero correction right at the last valid row.
        seen.append(valid.copy())
        return valid.astype('f') * -.12
    monkeypatch.setattr(fin, '_local_map', constant_local)
    ctx = fin.prepare(doc,p,s)
    limit = .012*h
    assert not seen[0][d<=limit].any() and not seen[0][tree].any()
    assert np.all(ctx.local[d<=limit] == 0.)
    assert np.max(abs(ctx.local[(d>limit)&(d<limit+1.)])) < 1.e-7
    assert np.all(ctx.local[tree] == 0.)
    # A lone invalid detector pixel must not create its own broad halo.
    assert ctx.local[150,330] == 0.
    np.testing.assert_allclose(ctx.local[150,331:335], -.12)
    assert np.max(abs(np.diff(ctx.local[:,215]))) < .012
    def band(top,n):
        return fin.render(doc.image[top:top+n],None,p,s,ctx,top,doc.image.shape,16)[0]
    full = band(0,h)
    strips = np.concatenate([band(top,47) for top in range(0,h,47)])
    np.testing.assert_array_equal(full,strips)
    base = dev._sky_tone(doc.image,p,s,0,doc.image.shape,16)
    protected = (d<=0)|tree
    np.testing.assert_array_equal(full[protected], base[protected])
    no_mask = fin.prepare(doc,p,replace(s,protect=False))
    np.testing.assert_array_equal(no_mask.local, seen[-1].astype('f')*-.12)
