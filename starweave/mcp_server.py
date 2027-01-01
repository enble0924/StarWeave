"""Local stdio MCP adapter. Install the optional 'mcp' extra for this process only."""
from typing import Annotated, Literal
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from . import mcp_jobs as jobs

Unit = Annotated[float, Field(ge=0,le=1,allow_inf_nan=False)]
Gain = Annotated[float, Field(ge=.25,le=4,allow_inf_nan=False)]
Amount = Annotated[float, Field(ge=0,le=2,allow_inf_nan=False)]
Point = tuple[Unit, Unit]
Mode = Literal['auto','sky','landscape']
BgMode = Literal['auto','sky','landscape','inverted']
Read = ToolAnnotations(readOnlyHint=True,openWorldHint=False)
Create = ToolAnnotations(readOnlyHint=False,destructiveHint=False,openWorldHint=False)


class Options(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Restore(Options):
    """Opt in separately. Unset strengths are zero, including for coma-only."""
    luma: Unit = 0.
    chroma: Unit = 0.
    strength: Unit = 0.
    roundness: Unit = 0.
    coma: Unit = 0.
    spatial: bool = True
    iterations: int = Field(default=8,ge=1,le=25)


class Finish(Options):
    """Star brightness and saturation adjustments require separate=true."""
    separate: bool = False
    stars: Amount = 1.
    star_saturation: Amount = 1.
    saturation: Amount = 1.
    local: Unit = 0.
    green: Unit = 0.
    vignette: Unit = 0.
    camera: Unit = 0.


class Hint(Options):
    ra: float = Field(ge=0,lt=360)
    dec: float = Field(ge=-90,le=90)
    fov: float = Field(ge=.01,lt=155)


def create_server(paths=None,queue=None):
    paths = paths or jobs.default_paths()
    queue = queue or jobs.Queue()
    server = FastMCP('StarWeave',log_level='WARNING',instructions=(
        '이 PC에서만 실행합니다. 먼저 starweave_info로 경로를 확인하세요. 작업은 ID를 즉시 반환합니다. '
        '같은 연결에서 starweave_status로 완료 여부를 확인하세요. 다음 단계 입력에는 결과 FITS를 사용합니다. '
        '숫자 강도는 0~1이고 좌표는 왼쪽 위 원점 기준 0~1입니다.'))
    @server.tool(annotations=Read)
    def starweave_info() -> dict:
        """Return version, permitted photo roots, output folder and offline policy."""
        return paths.info()

    @server.tool(annotations=Read)
    def starweave_files(directory:str, offset:int=Field(default=0,ge=0),
                        limit:int=Field(default=50,ge=1,le=200)) -> dict:
        """List supported image filenames in one permitted absolute folder, without recursion."""
        return paths.files(directory,offset,limit)

    @server.tool(annotations=Create)
    def starweave_stack(lights:list[str], mode:Mode='auto', reference:str|None=None,
                        method:Literal['auto','mean','median','clip']='auto',
                        protect_objects:bool=True, crop:bool=False, screen:bool=True, trails:bool=True,
                        darks:list[str]|None=None, flats:list[str]|None=None, biases:list[str]|None=None,
                        ridge_points:list[Point]|None=None) -> dict:
        """Start stacking 2+ absolute RAW/FITS/TIFF paths. A manual ridge needs landscape and reference.
        Fixed trees are enabled by default in landscapes. Returns a job ID for starweave_status."""
        if len(lights)<2:
            raise ValueError('라이트 2장 이상을 지정하세요.')
        return queue.start('stack',jobs.stack,paths=paths,lights=lights,mode=mode,reference=reference,
                           method=method,protect_objects=protect_objects,crop=crop,screen=screen,trails=trails,
                           darks=darks or [],flats=flats or [],biases=biases or [],ridge_points=tuple(ridge_points or ()))

    @server.tool(annotations=Read)
    def starweave_samples(path:str, mode:BgMode='auto', diffuse:bool=False, radial:bool=False,
                          ridge:list[Point]|None=None) -> dict:
        """Analyze automatic sky samples on a linear FITS/TIFF. Poll status for [id,x,y] pages, origin top left."""
        return queue.start('samples',jobs.background,paths=paths,path=path,analyze=True,
                           mode=mode,diffuse=diffuse,radial=radial,ridge=tuple(ridge or ()))

    @server.tool(annotations=Create)
    def starweave_background(path:str, mode:BgMode='auto', strength:Unit=1., color:Unit=1.,
                             low_glow:Unit=1., diffuse:bool=False, radial:bool=False,
                             ridge:list[Point]|None=None,add:list[Point]|None=None,
                             remove:list[int]|None=None) -> dict:
        """Extract background on a linear FITS/TIFF. Use sample IDs from starweave_samples with the
        same original image, mode, diffuse, radial and ridge. Add normalized positions [x,y].
        Only specified IDs are removed. Writes corrected.fits and view_16bit.tif. Poll status."""
        if len(add or ())>1000:
            raise ValueError('한 번에 수동 샘플을 1,000개까지 지정하세요.')
        return queue.start('background',jobs.background,paths=paths,path=path,mode=mode,
                           strength=strength,color=color,low_glow=low_glow,diffuse=diffuse,
                           radial=radial,ridge=tuple(ridge or ()),add=add or (),remove=remove or ())

    @server.tool(annotations=Create)
    def starweave_solve(path:str,hint:Hint|None=None) -> dict:
        """Solve a linear image offline. Optional center RA, Dec, horizontal FOV in degrees.
        Writes solved.fits without color or pixel edits. Poll starweave_status."""
        return queue.start('solve',jobs.develop,paths=paths,path=path,solve_only=True,
                           hint=hint.model_dump() if hint else None)

    @server.tool(annotations=Create)
    def starweave_develop(path:str, color:Literal['none','auto','spcc']='none',
                          white:Literal['flat_fnu','solar','daylight']='flat_fnu',
                          profile:str='',hint:Hint|None=None,neutral:bool=False,
                          gains:tuple[Gain,Gain,Gain]=(1.,1.,1.),restore:Restore|None=None,
                          finish:Finish|None=None,stretch:bool=True,curve:tuple[Unit,Unit,Unit]|None=None) -> dict:
        """Process linear FITS/TIFF with optional offline SPCC, neutralization, PSF restoration, coma and finishing.
        Use restore={"coma":0.8} for coma alone. Curve [black,mid,white] overrides automatic display stretch.
        Writes linear calibrated.fits and Photoshop final_16bit.tif. Poll starweave_status."""
        from . import restoration, finishing
        if curve and not (curve[0]<curve[2] and 0<curve[1]<1):
            raise ValueError('히스토그램 암부, 중간톤, 명부 값을 확인하세요.')
        if finish and not finish.separate and (finish.stars!=1. or finish.star_saturation!=1.):
            raise ValueError('별 밝기와 별 채도 조절에는 separate=true가 필요합니다.')
        return queue.start('develop',jobs.develop,paths=paths,path=path,color=color,white=white,
                           profile=profile,hint=hint.model_dump() if hint else None,neutral=neutral,
                           gains=gains,restoration=restoration.Settings(**restore.model_dump()) if restore else None,
                           polish=finishing.Settings(**finish.model_dump()) if finish else None,
                           stretch=stretch,curve=curve)

    @server.tool(annotations=Read)
    def starweave_status(job_id:str|None=None, offset:int=Field(default=0,ge=0),
                         limit:int=Field(default=50,ge=1,le=200)) -> dict:
        """Poll a job on this connection. Defaults to latest. Returns output paths or a page of sample IDs.
        Terminal states are done, failed, cancelled. Wait several seconds between checks for large files."""
        state = queue.status(job_id)
        result = state.get('result',{})
        if 'samples' in result:
            state['result'] = dict(result,samples=result['samples'][offset:offset+limit],offset=offset)
        return state

    @server.tool(annotations=Create)
    def starweave_cancel(job_id:str) -> dict:
        """Request cancellation. Poll status until stopped. Published files remain intact."""
        state = queue.status(job_id,cancel=True)
        state.pop('result',None)
        return state

    return server


def main():
    # Load Windows native extensions before the SDK starts its blocking
    # stdin reader. Lazy DLL initialization can otherwise stall on the pipe.
    from . import formats, pipeline, develop_io, photometry
    queue = jobs.Queue()
    try:
        create_server(queue=queue).run(transport='stdio')
    finally:
        queue.close()


if __name__=='__main__':
    main()
