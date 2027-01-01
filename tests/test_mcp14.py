"""Local access boundary, job semantics and SDK calls for the StarWeave tools."""
import asyncio
import json
from pathlib import Path
import time
import threading
import numpy as np
import pytest
import tifffile
from scipy.ndimage import gaussian_filter

from starweave import mcp_jobs as jobs


def test_input_boundaries_and_results(tmp_path):
    home=tmp_path/'사진'
    home.mkdir()
    light=home/'별.nef'
    light.touch()
    outside=tmp_path/'outside.tif'
    outside.touch()
    paths=jobs.Paths((home,),tmp_path/'result')
    assert paths.check(str(light),raw=True)==light
    assert paths.files(str(home),0,7)['files']==['별.nef']
    for path in [str(outside),'../사진/별.nef',str(home/'..'/'outside.tif'),
                 str(home/'raw.csv'),str(light)+':fake.nef',r'\\example.invalid\photo\a.nef']:
        with pytest.raises(ValueError):
            paths.check(path,raw=True)
    with pytest.raises(ValueError):
        paths.check(light)
    assert not paths.output.exists()
    paths.destination().mkdir()
    peer=paths.output/'stack.fits'
    peer.touch()
    assert paths.check(peer)==peer


def _wait(queue,job_id):
    until=time.monotonic()+12
    while time.monotonic()<until:
        value=queue.status(job_id)
        if value['state']!='running':
            return value
        time.sleep(.03)
    raise AssertionError('job stalled')


def test_jobs_cancel_and_failure():
    started=threading.Event()
    def wait(job):
        job.progress('work',10)
        started.set()
        job.stop.wait(timeout=4)
        job.check()
        return {}
    queue=jobs.Queue()
    key=queue.start('job',wait)['job_id']
    assert started.wait(2) and queue.status()['percent']==10
    with pytest.raises(ValueError):
        queue.start('busy',wait)
    queue.status(key,cancel=True)
    assert _wait(queue,key)['state']=='cancelled'
    broken=queue.start('broken',lambda job:1/0)
    assert _wait(queue,broken['job_id'])['state']=='failed'
    with pytest.raises(ValueError):
        queue.status('invalid',cancel=True)


def _lights(tmp_path):
    rng=np.random.default_rng(45191)
    sky=np.zeros((320,468),np.float32)
    sky[rng.integers(20,294,175),rng.integers(22,439,175)]=rng.uniform(520,850,175)
    sky+=gaussian_filter(sky,1.05)*10
    files=[]
    for i in range(2):
        path=tmp_path/f'라이트{i}.tif'
        a=200+np.roll(sky,3*i,axis=0)+np.linspace(0,15,468)+rng.normal(0,.25,sky.shape)
        tifffile.imwrite(path,a.astype('f'))
        files.append(str(path))
    return files


def test_processing_and_exact_edit(tmp_path):
    source=tmp_path/'source'
    source.mkdir()
    paths=jobs.Paths((source,),tmp_path/'out')
    files=_lights(source)
    original=Path(files[0]).read_bytes()
    result=jobs.stack(jobs.Job('stack'),paths=paths,lights=files,mode='sky',reference=files[0],
                      method='mean',screen=False,trails=False)
    path=result['files']['stack.fits']
    assert result['used']==2
    kw=dict(paths=paths,path=path,mode='sky')
    points=jobs.background(jobs.Job('samples'),analyze=True,**kw)
    assert len(points['samples'])==points['sample_count']>30
    with pytest.raises(ValueError):
        jobs.background(jobs.Job('bad'),remove=[0],**kw)
    saved=jobs.background(jobs.Job('remove'),remove=[4],add=[(.385,.56)],**kw)
    data=json.loads(Path(saved['files']['report.json']).read_text('utf8'))
    assert data['model']['removed_samples']==1 and data['model']['user_samples']==1
    expected={(x,y) for i,x,y in points['samples'] if i!=4}
    assert {(round(x,8),round(y,8)) for x,y in data['samples']} == expected|{(.385,.56)}
    out=jobs.develop(jobs.Job('color'),paths=paths,path=saved['files']['corrected.fits'])
    tif=tifffile.imread(out['files']['final_16bit.tif'])
    assert tif.dtype==np.uint16 and tif.shape==(320,468,3)
    assert original==Path(files[0]).read_bytes()


def test_tools_and_paging(tmp_path):
    pytest.importorskip('mcp')
    from starweave.mcp_server import create_server
    paths=jobs.Paths((tmp_path,),tmp_path/'result')
    queue=jobs.Queue()
    server=create_server(paths,queue)
    async def verify():
        found={tool.name for tool in await server.list_tools()}
        assert found=={'starweave_'+k for k in ('files','info','stack','samples','background',
                                                'solve','develop','status','cancel')}
        async def call(tool,**params):
            response=await server.call_tool('starweave_'+tool,params)
            return json.loads(response[0].text)
        assert (await call('info'))['network'] is False
        filename=_lights(tmp_path)[0]
        response=await call('samples',path=filename,mode='sky')
        key=response['job_id']
        assert _wait(queue,key)['state']=='done'
        page=await call('status',job_id=key,offset=4,limit=3)
        assert [entry[0] for entry in page['result']['samples']]==[5,6,7]
        assert (await call('status',offset=0,limit=1))['result']['samples'][0][0]==1
        out=await call('develop',path=filename,restore={'coma':.6})
        assert _wait(queue,out['job_id'])['state']=='done'
        with pytest.raises(Exception,match='coma'):
            await call('develop',path=filename,restore={'coma':2.0})
    asyncio.run(verify())
