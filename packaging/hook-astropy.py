"""Include FITS and WCS support without importing astropy's optional test suites."""
from PyInstaller.utils.hooks import collect_data_files, copy_metadata


datas = copy_metadata('astropy') + copy_metadata('numpy')
datas += collect_data_files(
    'astropy',
    include_py_files=True,
    includes=['CITATION', 'constants/codata*.py', 'constants/iau*.py',
              '**/data/*', '**/*_parsetab.py', '**/*_lextab.py', '**/*.cfg'],
    excludes=['**/tests/**', '**/test/**', '**/examples/**'],
)
hiddenimports = ['numpy.lib.recfunctions', 'astropy.io.fits', 'astropy.wcs._wcs']
