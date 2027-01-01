"""Local StarWeave operations shared by MCP tools. No GUI, network or shell."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread
import os
import stat
import time
import uuid

from . import __version__


def default_paths():
    pictures = Path.home() / 'Pictures' / 'StarWeave'
    extra = os.getenv('STARWEAVE_INPUT_ROOTS', '')
    sources = [Path(p) for p in extra.split(os.pathsep) if p] if extra else [pictures]
    return Paths(tuple(p for p in sources if p.is_absolute()), pictures / 'MCP')


@dataclass(frozen=True)
class Paths:
    roots: tuple[Path, ...]
    output: Path

    def info(self):
        roots = [str(p) for p in self.roots]
        return dict(version=__version__, transport='stdio', sources=roots,
                    result_directory=str(self.output), network=False, parallel_jobs=1)

    def check(self, filename, *, folder=False, raw=False):
        from .formats import SUPPORTED
        p = Path(filename)
        if (not p.is_absolute() or str(p).startswith(('\\\\','//'))
                or ':' in str(p)[len(p.anchor):] or '..' in p.parts):
            raise ValueError('허용한 로컬 폴더 안의 절대 경로를 지정하세요.')
        # Check both before and after resolving symlinks / directory junctions.
        roots = (*self.roots,self.output)
        root = next((r for r in roots if p.is_relative_to(r)),None)
        if root is None:
            raise ValueError('허용된 입력 폴더를 starweave_info에서 확인하세요.')
        if not folder:
            suffixes = SUPPORTED if raw else {'.fit','.fits','.fts','.tif','.tiff'}
            if p.suffix.lower() not in suffixes:
                raise ValueError('지원하는 사진 파일을 지정하세요.')
        # On read-only removable drives GetFinalPathNameByHandle can fail
        # even for readable files. Verify every component with lstat first.
        for element in (p, *p.parents):
            st = element.lstat()
            if (stat.S_ISLNK(st.st_mode) or
                    getattr(st,'st_file_attributes',0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError('연결 경로 대신 실제 사진 폴더를 지정하세요.')
            if element==root:
                break
        resolved = p.resolve()
        if (str(resolved).startswith(('\\\\','//')) or
                not resolved.is_relative_to(root.resolve())):
            raise ValueError('허용 범위를 벗어난 링크입니다.')
        if folder:
            if not resolved.is_dir():
                raise ValueError('사진 폴더를 지정하세요.')
        elif not resolved.is_file() or resolved.suffix.lower() not in suffixes:
            raise ValueError('사진 파일을 확인하세요.')
        return resolved

    def destination(self):
        if self.output.resolve() != self.output.absolute():
            raise ValueError('MCP 저장 폴더에 연결 경로를 사용할 수 없습니다.')
        return self.output

    def files(self, directory, offset, limit):
        from .formats import SUPPORTED
        root = self.check(directory,folder=True)
        names = sorted((p.name for p in root.iterdir() if p.suffix.lower() in SUPPORTED
                        and not p.is_symlink() and p.is_file()),key=str.casefold)
        return dict(folder=str(root), total=len(names), files=names[offset:offset+limit])


class Job:
    def __init__(self, action):
        self.id = uuid.uuid4().hex
        self.stop = Event()
        self.lock = Lock()
        self.started = time.monotonic()
        self.data = dict(action=action, job_id=self.id, state='running', message='작업 준비 중')

    def check(self):
        if self.stop.is_set():
            raise InterruptedError('취소 요청에 따라 작업을 멈췄습니다.')

    def progress(self, message, percent=None):
        self.check()
        with self.lock:
            self.data['message'] = str(message)
            if percent is not None:
                self.data['percent'] = int(percent)

    def snapshot(self):
        with self.lock:
            info = self.data.copy()
        info.setdefault('seconds',round(time.monotonic()-self.started,1))
        return info

    def run(self, fn, args):
        try:
            self.check()
            result = fn(self, **args)
            final = dict(state='done',message='완료',percent=100,result=result)
        except InterruptedError:
            final = dict(state='cancelled',message='취소됨')
        except Exception as exc:
            final = dict(state='failed',message=str(exc)[:800] or type(exc).__name__)
        with self.lock:
            self.data.pop('percent',None)
            self.data.update(final,seconds=round(time.monotonic()-self.started,1))


class Queue:
    """One native-scale job at a time. Status requests never block on image work."""
    def __init__(self):
        self.lock = Lock()
        self.jobs = {}

    def start(self, action, fn, **args):
        with self.lock:
            if any(job.snapshot()['state']=='running' for job in self.jobs.values()):
                raise ValueError('작업 중입니다. starweave_status에서 먼저 확인하세요.')
            while len(self.jobs) >= 16:
                self.jobs.pop(next(iter(self.jobs)))
            job = Job(action)
            self.jobs[job.id] = job
            thread = Thread(target=job.run,args=(fn,args),daemon=False,name='StarWeave')
            thread.start()
            return job.snapshot()

    def status(self, job_id=None, *, cancel=False):
        with self.lock:
            if job_id is None and self.jobs:
                job_id = next(reversed(self.jobs))
            if job_id not in self.jobs:
                raise ValueError('이 연결에서 시작한 작업 ID를 확인하세요.')
            job = self.jobs[job_id]
            if cancel:
                job.stop.set()
            result = job.snapshot()
            if cancel and result['state']=='running':
                result['message'] = '취소 요청됨'
            return result

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                job.stop.set()


def _products(folder):
    folder = Path(folder)
    return dict(directory=str(folder), files={p.name:str(p) for p in folder.iterdir()
                                             if p.is_file() and p.suffix.lower() in
                                             {'.fits','.png','.tif','.json','.wcs','.csv'}})


def stack(job, *, paths, lights, reference=None, darks=(), flats=(), biases=(), **kw):
    from . import pipeline
    def group(files):
        return [paths.check(f,raw=True) for f in files]
    opts = pipeline.Options(group(lights),paths.destination(),darks=group(darks),flats=group(flats),
                            biases=group(biases),reference=paths.check(reference,raw=True) if reference else None,
                            **kw)
    result = pipeline.stack(opts, lambda p,m,_:job.progress(m,p),job.stop.is_set)
    return dict(_products(result['directory']), used=result['used'], total=result['total'])


def background(job, *, paths, path, analyze=False, add=(), remove=(), **options):
    from . import background as bg, background_io as bio
    from .display import downsample
    job.progress('선형 사진 읽는 중',5)
    source = paths.check(path)
    if source.name.lower() in ('view_16bit.tif','final_16bit.tif','stars_16bit.tif','starless_16bit.tif'):
        raise ValueError('배경 추출에는 선형 원본을 지정하세요.')
    a,meta = bio.load_image(source,job.check)
    if meta.get('nonlinear_history'):
        raise ValueError('비선형 변환 이력이 있는 사진입니다. 선형 원본을 지정하세요.')
    settings = bg.Settings(**options)
    mask = bio.load_foreground(meta,job.check) if settings.mode!='sky' else None
    def fit(s):
        args = s
        line = meta.get('stack_ridge')
        if line is not None and not s.ridge and s.mode in ('auto','landscape'):
            h,w = a.shape[:2]
            args = replace(s,ridge=tuple((x/(w-1),y/(h-1)) for x,y in enumerate(line)))
        model = bg.fit(a,args,check=job.check,foreground=mask)
        if args is not s:
            model.info.update(manual_ridge=False,ridge_source='stack')
        return model
    job.progress('자동 배경 표본 검사 중',20)
    model = fit(settings)
    if add or remove:
        base = bg.freeze_samples(model, settings)
        if len(set(remove))!=len(remove) or any(i<1 or i>len(base) for i in remove):
            raise ValueError('동일 원본의 자동 샘플 번호를 1부터 중복 없이 지정하세요.')
        targets = tuple(base[i-1] for i in remove)
        additions = tuple(tuple(p) for p in add)
        if len({bg._point_key(p) for p in additions}) != len(additions):
            raise ValueError('추가할 위치가 중복되었습니다.')
        settings = replace(settings,auto_samples=base,removed=targets,include=additions)
        model = fit(settings)
        if model.info['user_samples'] != len(additions):
            raise ValueError('추가한 위치 일부가 전경이나 측정 불가 영역입니다.')
    result = dict(shape=list(a.shape),sample_count=len(model.samples),landscape=model.ridge is not None,
                  foreground_pixels=model.info.get('foreground_pixels',0))
    if analyze:
        # Returned IDs refer to the original automatic selection. Re-analysis
        # with new geometry starts a fresh selection.
        result['samples'] = [[i,round(float(x),8),round(float(y),8)]
                             for i,(x,y) in enumerate(model.samples,1)]
        return result
    job.progress('원본 해상도로 배경 추출 및 저장 중',55)
    small = downsample(a,1500)
    lv = bg.levels(bg.render(small,model,settings,check=job.check),model)
    folder = bio.save_result(paths.destination(),a,meta,model,settings,lv,check=job.check,
                             before_lv=bg.levels(small,model))
    return dict(result, **_products(folder))


def develop(job, *, paths, path, solve_only=False, color='none', white='flat_fnu',
            profile='', restoration=None, polish=None, stretch=True, neutral=False,
            gains=(1.,1.,1.), curve=None, hint=None):
    from . import develop as de, develop_io as dio, photometry, spcc
    job.progress('선형 사진과 전경 보호 지도 확인 중')
    doc = dio.load_file(paths.check(path),job.check)
    plan = de.prepare(doc,check=job.check)
    cfg = de.Settings(neutral=neutral,auto_color=color=='auto',restoration=restoration,
                      gains=tuple(gains),polish=polish)
    summary = {}
    if solve_only or color=='spcc':
        if profile and profile not in spcc.profiles():
            raise ValueError('지원하는 내장 센서 응답을 선택하세요.')
        plan = photometry.run(doc,plan,calibrate=not solve_only,online=False,hint=hint,
                              profile=profile,white=white,check=job.check,progress=job.progress)
        summary['solution'] = plan.info['solution']
        if solve_only:
            return dict(summary,**_products(dio.save_wcs(paths.destination(),doc,plan,job.check)))
        if plan.spcc is None:
            raise ValueError(plan.info.get('spcc_warning','SPCC를 완료할 수 없습니다.'))
        cfg = replace(cfg,use_spcc=True,spcc_profile=plan.info['spcc_profile'],spcc_white=white)
    if curve is not None:
        cfg = replace(cfg,curves=(tuple(curve),)+de.identity_curves()[1:])
    elif stretch:
        cfg = de.automatic(plan,cfg)
    if restoration:
        de.restored(doc,plan,cfg,job.check,job.progress)
        info = plan.restore['result'].info
        for name in ('coma','rounding'):
            if name in info:
                summary[name] = {k:info[name][k] for k in ('count','before','after','warning')
                                 if k in info[name]}
    job.progress('선형 FITS와 포토샵용 TIFF 저장 중')
    folder = dio.save_result(paths.destination(),doc,plan,cfg,job.check)
    return dict(summary,**_products(folder),rgb_gains=de.effective_gains(plan,cfg))
