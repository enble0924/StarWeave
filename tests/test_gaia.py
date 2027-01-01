"""Gaia transport, cache and rejection tests. No live survey access."""
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from starweave import gaia, develop, photometry, spcc


def _cat(start=0, n=16):
    num=np.arange(start,start+n)
    return dict(ra=130.+num*.021,dec=20.+num*.015,mag=7.+num*.1,
                source_id=(5<<57)+(101<<43)+num,
                flux=np.full((n,343),4.e-17),wavelength=gaia.WAVE.copy())


@pytest.fixture
def cache(monkeypatch,tmp_path):
    monkeypatch.setenv('STARWEAVE_GAIA_DIR',str(tmp_path))
    return tmp_path


def test_query_and_cache_wrap(cache,monkeypatch):
    def read(url,check):
        parsed=urlsplit(url)
        assert parsed.hostname=='gea.esac.esa.int'
        assert '359.98000,-62.00000,1.50000' in parse_qs(parsed.query)['QUERY'][0]
        return ('source_id,ra,dec,phot_g_mean_mag\n'+
                ''.join(f'{(5<<57)+i},359.9,-62.,{18-i}\n' for i in range(15))).encode()
    monkeypatch.setattr(gaia,'_request',read)
    result=gaia.query((359.98,-62.,1.5),lambda:None)
    assert np.all(np.diff(result['mag'])>=0)
    cat,name=next(gaia.candidates(.1,-61.99,1.5))
    assert name=='dr3_359.98000_-62.00000_1.50000.npz'
    assert cat['source_id'][0]==(5<<57)+14
    with pytest.raises(ValueError):
        gaia.parse_table(b'<html>bad</html>')


@pytest.mark.parametrize('bad',[dict(ra=np.zeros(12)),dict(dec=np.full(16,-128,dtype='i1')),
                              dict(wavelength=gaia.WAVE+2),dict(flux=np.ones((16,344))),
                              dict(source_id=np.ones(16,dtype='i8')),dict(flux=np.full((16,343),np.nan)),
                              dict(mag=np.array([object()]))])
def test_reject_invalid_catalog(cache,bad):
    np.savez(cache/'bad.npz',**{**_cat(),**bad})
    with pytest.raises(ValueError,match='NPZ'):
        gaia.read(cache/'bad.npz')


def test_xp_decode_byte_ranges_and_disambiguation(cache,monkeypatch):
    cat=_cat()
    data=np.zeros(16,dtype=gaia.RECORD)
    data['ex']=16
    data['flux']=.4
    data['ra']=np.rint(cat['ra']*2147483647/360.)
    data['dec']=np.rint(cat['dec']*2147483647/360.)
    data['mag']=np.rint(cat['mag']*1000.)
    # Two ambiguous stars must not be identified by file order.
    data[0]=data[1]
    head=bytearray(gaia.OFFSET)
    prefix=b'Siril Gaia DR3 photometric extract'
    head[:len(prefix)]=prefix
    head[48:54]=bytes([3,8,2,1,1,5])
    np.frombuffer(head,dtype='<u4',offset=128)[101:]=16
    calls=[]
    def request(url,check,bounds):
        calls.append(url)
        assert url==gaia.XP.format(5)
        if bounds==(0,gaia.OFFSET-1):
            return bytes(head)
        assert bounds==(gaia.OFFSET,gaia.OFFSET+data.nbytes-1)
        return data[::-1].tobytes()
    monkeypatch.setattr(gaia,'_request',request)
    monkeypatch.setattr(gaia.time,'sleep',lambda s:None)
    for _ in range(2):
        xp,reason=gaia.spectra(cat,range(16),lambda:None,lambda s:None)
        assert reason is None
        np.testing.assert_array_equal(xp['source_id'],cat['source_id'][2:])
        np.testing.assert_allclose(xp['flux'],4.e-17,rtol=.001)
    assert len(calls)==2


def test_merge_and_supplement_partial_sky(cache,monkeypatch):
    first=_cat()
    cone=(130.,20.,.62)
    gaia.put(cone,first)
    mock=SimpleNamespace(wcs=None)
    monkeypatch.setattr(spcc,'candidate_indices',lambda *a,**kw:np.array([2,3]))
    monkeypatch.setattr(gaia,'spectra',lambda *args:(_cat(8),None))
    for online,n in [(False,16),(True,24),(False,24)]:
        xp,label=photometry._spectra(None,mock,None,_cat(),gaia._name(cone)+'.npz',
                                     cone,online,None,{},lambda:None,lambda _:None)
        assert label.endswith('_xp.npz') and len(xp['source_id'])==n


def test_cancel_and_deny_unbounded_download(monkeypatch):
    class Response:
        status=200
        def __enter__(self):
            return self
        def __exit__(self,*args):
            pass
        def read(self,*args):
            pytest.fail('Range ignored by the server, must not read the file')
    def cancel():
        raise InterruptedError
    monkeypatch.setattr(gaia,'urlopen',lambda *a,**kw:Response())
    with pytest.raises(InterruptedError):
        gaia._request(gaia.TAP,cancel)
    with pytest.raises(ValueError,match='범위'):
        gaia._request(gaia.XP.format(1),lambda:None,(0,10))


def test_reject_worse_held_out_preserves_wcs_and_input(monkeypatch,tmp_path):
    from test_spcc import _field
    image,wcs,catalog,_,_=_field(monkeypatch,tmp_path)
    np.savez(tmp_path/'local.npz',**catalog)
    doc=develop.Document(image,{})
    plan=develop.prepare(doc)
    solution=SimpleNamespace(info={'matches':60},wcs=wcs)
    def local(*a):
        return solution,catalog,'local NPZ',None,None
    monkeypatch.setattr(photometry,'_locate',local)
    monkeypatch.setattr(gaia,'_request',lambda *a:pytest.fail('local NPZ must stay offline'))
    estimate=spcc.Result((1.2,1.,.9),np.zeros((17,2)),dict(held_out_median=.14,held_out_before=.11))
    monkeypatch.setattr(spcc,'fit',lambda *args,**kwargs:estimate)
    new=photometry.run(doc,plan,calibrate=True,online=True,catalog=tmp_path/'local.npz')
    assert new.solution is solution and new.spcc is None
    assert '보류' in new.info['spcc_warning'] and 'spcc_rejected' in new.info
    assert plan.solution is None and 'spcc_rejected' not in plan.info
    nonlinear=replace(doc,meta={'nonlinear_history':['Histogram']})
    again=photometry.run(nonlinear,new,calibrate=True)
    assert again.solution is solution and '선형' in again.info['spcc_warning']
    assert 'spcc_rejected' not in again.info
