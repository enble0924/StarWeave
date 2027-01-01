"""Gaia DR3 position cones and sampled spectra, with an offline-first field cache.

Positions are ICRS at reference epoch J2016.0. The optional online path
requests coordinates and radius from ESA. Zenodo receives only byte ranges
for public HEALpix cells. See https://doi.org/10.5281/zenodo.17988559
and the record layout at https://doi.org/10.5281/zenodo.14697486.
"""
from __future__ import annotations
import csv
import io
import os
import time
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import numpy as np

WAVE = np.arange(336.,1021.,2.)
TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
XP = 'https://zenodo.org/records/17988559/files/siril_cat1_healpix8_xpsamp_{}.dat'
OFFSET = 128 + 4 * 16384
RECORD = np.dtype([('ra','<i4'),('dec','<i4'),('pmra','<i2'),('pmdec','<i2'),
                   ('mag','<i2'),('ex','i1'),('flux','<f2',343)])
VERSION = 'Gaia DR3 J2016.0 / XP Zenodo 17988559'


def root():
    local = Path(os.getenv('LOCALAPPDATA',Path.home()/'.cache'))
    return Path(os.getenv('STARWEAVE_GAIA_DIR',local/'StarWeave'/'GaiaDR3'))


def _save(path, write):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        name = Path(tmp.name)
        try:
            write(tmp)
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def _request(url, check, bounds=None):
    headers = {'User-Agent':'StarWeave/0.5 (Gaia DR3 catalog reader)'}
    size = 3500000
    if bounds:
        a,b = bounds
        size = b-a+1
        headers['Range'] = f'bytes={a}-{b}'
    check()
    try:
        with urlopen(Request(url,headers=headers),timeout=15 if bounds else 38) as f:
            if bounds and (f.status!=206 or not f.getheader('Content-Range','').startswith(f'bytes {a}-{b}/')):
                raise ValueError('분광 서버에서 요청한 범위를 받지 못했습니다.')
            data = bytearray()
            while len(data)<=size:
                check()
                block=f.read(min(65536,size+1-len(data)))
                if not block:
                    break
                data.extend(block)
    except InterruptedError:
        raise
    except HTTPError as exc:
        if exc.code==416 and bounds:
            return b''
        raise ValueError(f'카탈로그 서버가 요청을 처리하지 못했습니다 (HTTP {exc.code}). 잠시 후 다시 시도하세요.') from exc
    except OSError as exc:
        raise ValueError('카탈로그 연결이 지연되거나 중단됐습니다. 로컬 목록을 선택하거나 다시 시도하세요.') from exc
    check()
    if len(data)>size or (bounds and len(data)!=size):
        raise ValueError('카탈로그 응답 길이를 확인할 수 없습니다.')
    return bytes(data)


def parse_table(raw):
    try:
        table = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
        rows = [(int(row['source_id']),float(row['ra']),float(row['dec']),float(row['phot_g_mean_mag']))
                for row in table]
        if len(rows)<12:
            raise ValueError
        c = dict(zip(('source_id','ra','dec','mag'),map(np.asarray,zip(*rows))))
        return _checked(c)
    except (KeyError,TypeError,ValueError,csv.Error,OverflowError) as exc:
        raise ValueError('Gaia에서 유효한 별 좌표를 충분히 받지 못했습니다.') from exc


def _checked(values):
    c = {}
    for k in ('ra','dec','source_id','mag','flux','wavelength'):
        if k in values:
            a=np.asarray(values[k])
            if a.dtype.kind not in 'iuf':
                raise ValueError
            c[k]=a
    n=len(c['ra'])
    if not 12<=n<=100000 or any(c[k].shape!=(n,) for k in ('ra','dec')):
        raise ValueError
    if not (np.isfinite(c['ra']).all() and (c['ra']>=0).all() and (c['ra']<360).all()
            and (abs(c['dec'].astype(float))<=90).all()):
        raise ValueError
    if 'source_id' not in c:
        c['source_id']=np.arange(n)
    ids = c['source_id']
    if ids.dtype.kind not in 'iu' or ids.shape!=(n,) or len(np.unique(ids))!=n:
        raise ValueError
    if 'flux' in c:
        if (c['flux'].shape!=(n,343) or not np.array_equal(c.get('wavelength'),WAVE)
                or not np.isfinite(c['flux']).all()):
            raise ValueError
    if 'mag' in c:
        if c['mag'].shape!=(n,) or not np.isfinite(c['mag']).all():
            raise ValueError
        order=np.argsort(c['mag'],kind='stable')
        c={k:a[order] if k!='wavelength' else a for k,a in c.items()}
    return c


def merge_xp(previous,current):
    if previous is None:
        return current
    keep=~np.isin(previous['source_id'],current['source_id'])
    merged={k:np.concatenate((previous[k][keep],current[k]))
            for k in ('source_id','ra','dec','mag','flux')}
    return _checked(dict(merged,wavelength=WAVE.copy()))


def read(path):
    try:
        with zipfile.ZipFile(path) as z:
            if len(z.infolist())>20 or sum(x.file_size for x in z.infolist())>160_000_000:
                raise ValueError
        with np.load(path,allow_pickle=False) as z:
            return _checked(z)
    except (OSError,zipfile.BadZipFile,ValueError,TypeError,KeyError,OverflowError,EOFError) as exc:
        raise ValueError('카탈로그 NPZ의 적경·적위, 별 번호 또는 XP 분광 배열 형식을 확인하세요.') from exc


def _name(cone):
    return 'dr3_'+'_'.join(f'{v:.5f}' for v in cone)


def put(cone,catalog):
    name=_name(cone)+('_xp' if 'flux' in catalog else '')+'.npz'
    _save(root()/name,lambda f:np.savez_compressed(f,**catalog))


def candidates(ra,dec,radius,*,xp=False):
    """Rank nearby cache entries by angular separation and scale, including RA wrap."""
    ranked={}
    for directory in (Path(__file__).parent.parent/'catalogs',root()):
        for p in directory.glob('dr3_*.npz'):
            if p.stem.endswith('_xp')!=xp:
                continue
            try:
                a,b,r=map(float,p.stem.split('_')[1:4])
                if not 0<r<90 or not abs(b)<=90 or not 0<=a<360:
                    continue
                t,u=np.radians([b,dec])
                cosine=np.sin(t)*np.sin(u)+np.cos(t)*np.cos(u)*np.cos(np.radians(a-ra))
                sep=np.degrees(np.arccos(np.clip(cosine,-1,1)))
                if sep>r+radius or not .18<r/radius<5.5:
                    continue
                ranked[p.name]=(sep/max(r,radius)+abs(np.log(r/radius))*.48,p)
            except (ValueError,OverflowError):
                continue
    for _,p in sorted(ranked.values()):
        try:
            yield read(p),p.name
        except ValueError:
            continue


def query(cone,check):
    ra,dec,radius=map(float,cone)
    if not 0<=ra<360 or not -90<=dec<=90 or not .005<=radius<=46:
        raise ValueError('Gaia 조회 범위를 확인하세요.')
    # Bound both the magnitude range and row count, also for dense wide fields.
    limit=min(16.,max(7.2,14.7-5.*np.log10(radius)))
    q=(f"SELECT TOP 8000 source_id,ra,dec,phot_g_mean_mag,pmra,pmdec FROM gaiadr3.gaia_source "
       f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra:.5f},{dec:.5f},{radius:.5f})) "
       f"AND phot_g_mean_mag < {limit:.2f} AND has_xp_sampled='true' ORDER BY phot_g_mean_mag ASC")
    url=TAP+'?'+urlencode(dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q))
    c=parse_table(_request(url,check))
    put(cone,c)
    return c


def _part(chunk,start,end,check):
    path=root()/'cells'/f'{chunk}-{start}-{end}'
    if path.is_file() and path.stat().st_size==end-start+1:
        return path.read_bytes()
    # One request at a time. On an HTTP rate limit, stop immediately.
    for _ in range(4):
        check()
        time.sleep(.15)
    data=_request(XP.format(chunk),check,(start,end))
    if data:
        _save(path,lambda f:f.write(data))
    return data


def _cell(chunk,index,check):
    if not 0<=chunk<48 or not 0<=index<16384:
        raise ValueError('Gaia 별 번호가 올바르지 않습니다.')
    head=_part(chunk,0,OFFSET-1,check)
    if not head:
        return None
    if not head.startswith(b'Siril Gaia DR3 photometric extract') or head[48:54]!=bytes([3,8,2,1,1,chunk]):
        raise ValueError('Gaia XP 카탈로그 버전 또는 구간이 일치하지 않습니다.')
    ends=np.frombuffer(head,dtype='<u4',offset=128)
    first=int(ends[index-1]) if index else 0
    last=int(ends[index])
    if not 0<=first<last<=16384*127 or last-first>127:
        return None
    buf=_part(chunk,OFFSET+first*RECORD.itemsize,OFFSET+last*RECORD.itemsize-1,check)
    if not buf:
        return None
    return np.frombuffer(buf,dtype=RECORD)


def spectra(catalog,indices,check,progress,limit=48):
    """Join DR3 ID-derived cells to XP records by unique angular position and G.

    The compact table omits source IDs. Do not infer identity from row order.
    """
    ids,ra,dec,mag=(catalog[k] for k in ('source_id','ra','dec','mag'))
    cells={}
    for i in indices:
        cell=int(ids[i])>>43
        cells.setdefault((cell>>14,cell&16383),[]).append(i)
    matches={}
    reason=None
    for n,((chunk,index),rows) in enumerate(cells.items()):
        if n>=70 or len(matches)>=limit:
            break
        check()
        progress(f'Gaia XP 분광 표본 확인 중  ·  일치 {len(matches)}개 / 목표 {limit}개')
        try:
            data=_cell(chunk,index,check)
        except ValueError as exc:
            reason=str(exc)
            break
        if data is None:
            continue
        a=data['ra']*(360./2147483647)
        b=data['dec']*(360./2147483647)
        for i in rows:
            sep=np.hypot(((a-ra[i]+180.)%360.-180.)*np.cos(np.deg2rad(dec[i])),b-dec[i])*3600.
            hit=np.flatnonzero((sep<.35)&(abs(data['mag']*.001-mag[i])<.015))
            if len(hit)==1:
                j=int(hit[0])
                exponent=int(data['ex'][j])
                if 0<=exponent<=35:
                    flux=data['flux'][j].astype(float)*10.**(-exponent)
                    if np.isfinite(flux).all():
                        matches[i]=flux
    if len(matches)<12:
        raise ValueError(reason or f'분광 자료와 정확히 일치한 별이 {len(matches)}개입니다. 12개 이상 필요합니다.')
    chosen=list(matches)
    xp={k:catalog[k][chosen] for k in ('source_id','ra','dec','mag')}
    xp.update(flux=np.array(list(matches.values())),wavelength=WAVE.copy())
    return _checked(xp),reason
