# -*- mode: python ; coding: utf-8 -*-
from importlib.metadata import distribution
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs
from PyInstaller.utils.win32 import versioninfo as vi

project = Path(SPECPATH).parent
icon = project / 'starweave' / 'StarWeave.ico'
datas = collect_data_files('tetra3', includes=['data/default_database.npz'])
if len(datas) != 1:
    raise RuntimeError('Missing tetra3 default_database.npz')
datas.append((str(icon), 'starweave'))
license_dir = Path(workpath) / 'texts'
license_dir.mkdir(parents=True, exist_ok=True)

# Include the texts supplied by the wheels, never their direct_url.json or caches.
for name in ('numpy', 'scipy', 'astropy', 'astropy-iers-data', 'pyerfa', 'Pillow',
             'opencv-python-headless', 'tetra3', 'rawpy', 'tifffile', 'pyyaml',
             'packaging', 'PySide6_Essentials', 'shiboken6', 'PyInstaller'):
    dist = distribution(name)
    for number, file in enumerate(dist.files or []):
        if not any(part.endswith('.dist-info') for part in file.parts):
            continue
        if any(item in file.name.upper() for item in ('LICENSE', 'COPYING', 'NOTICE')):
            source = Path(dist.locate_file(file))
            datas.append((str(source), f'licenses/{name}-{dist.version}/{number}'))
            if name == 'astropy' and file.name == 'WCSLIB_LICENSE.rst':
                (license_dir / 'LGPL-3.0.txt').write_bytes(source.read_bytes())
            if name == 'numpy' and file.name == 'LICENSE.txt':
                body = source.read_bytes()
                title = b'GNU GENERAL PUBLIC LICENSE'
                end = b'<https://www.gnu.org/licenses/why-not-lgpl.html>.'
                if title in body and end in body:
                    start = body.rfind(b'\n', 0, body.index(title)) + 1
                    stop = body.index(end) + len(end)
                    (license_dir / 'GPL-3.0.txt').write_bytes(body[start:stop] + b'\n')
if all((license_dir / name).exists() for name in ('LGPL-3.0.txt', 'GPL-3.0.txt')):
    datas.append((str(license_dir), 'licenses/Qt'))
datas.append((str(Path(sys.base_prefix) / 'LICENSE.txt'), 'licenses/Python'))
if (project / 'THIRD_PARTY_NOTICES.md').is_file():
    datas.append((str(project / 'THIRD_PARTY_NOTICES.md'), 'licenses'))

a = Analysis(
    [str(project / 'packaging' / 'launch.py')],
    pathex=[str(project)],
    hookspath=[SPECPATH],
    binaries=collect_dynamic_libs('rawpy'),
    datas=datas,
    hiddenimports=[],
    excludes=['pytest', '_pytest', 'tkinter', 'matplotlib', 'IPython', 'pandas',
              'PyQt5', 'PyQt6', 'PySide2', 'PySide6.QtWebEngineCore', 'PySide6.QtPdf',
              'starweave.mcp_server', 'astropy.visualization.wcsaxes'],
)

# Keep the widget UI on Windows. Exclude unused multimedia and SVG plug-ins.
def needed(dest):
    path = dest.replace('\\', '/').lower()
    if 'opencv_videoio_ffmpeg' in path:
        return False
    if 'pyside6/plugins/' in path:
        return path.endswith(('/qwindows.dll', '/qoffscreen.dll', '/qmodernwindowsstyle.dll',
                              '/qico.dll', '/qjpeg.dll', '/qgif.dll'))
    filename = path.rsplit('/', 1)[-1]
    if filename.startswith('qt6') and filename.endswith('.dll'):
        return filename in ('qt6core.dll', 'qt6gui.dll', 'qt6widgets.dll', 'qt6network.dll')
    return filename != 'opengl32sw.dll'

a.binaries = [entry for entry in a.binaries if needed(entry[0])]
a.datas = [entry for entry in a.datas if Path(entry[0]).name not in
           {'direct_url.json', 'RECORD', 'INSTALLER', 'REQUESTED'}]
pyz = PYZ(a.pure)
version = vi.VSVersionInfo(
    ffi=vi.FixedFileInfo(filevers=(0, 14, 0, 0), prodvers=(0, 14, 0, 0),
                         mask=0x3f, flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),
    kids=[
        vi.StringFileInfo([vi.StringTable('040904B0', [
            vi.StringStruct('FileDescription', 'StarWeave'),
            vi.StringStruct('OriginalFilename', 'StarWeave.exe'),
            vi.StringStruct('ProductName', 'StarWeave'),
            vi.StringStruct('FileVersion', '0.14.0'),
            vi.StringStruct('ProductVersion', '0.14.0'),
        ])]),
        vi.VarFileInfo([vi.VarStruct('Translation', [1033, 1200])]),
    ],
)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='StarWeave',
          console=False, strip=False, upx=False, icon=str(icon), version=version)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='StarWeave')
