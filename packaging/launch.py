"""Windows desktop entry point. No CLI or MCP server starts by default."""
import ctypes
import json
import multiprocessing
import os
from pathlib import Path
import sys
import traceback


def shutdown_gui():
    """Tear down Qt on its owner thread, before interpreter finalization."""
    import gc
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for widget in app.topLevelWidgets():
        if widget.parent() is None:
            widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    gc.collect()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.shutdown()


def self_test():
    """Exercise packaged native modules, file codecs, solver data and all windows."""
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import io
    import cv2
    import numpy as np
    import rawpy
    import scipy
    import tifffile
    from astropy.io import fits
    from PIL import Image
    from PySide6.QtWidgets import QApplication
    from starweave import __version__, platesolve
    from starweave.mcp_jobs import default_paths
    from starweave.gui import Window
    from starweave.bg_gui import BackgroundWindow
    from starweave.develop_gui import DevelopWindow

    app = QApplication(['StarWeave'])
    default_paths()
    windows = [Window(), BackgroundWindow(), DevelopWindow()]
    for window in windows:
        window.show()
    app.processEvents()
    titles = [window.windowTitle() for window in windows]
    for window in reversed(windows):
        window.close()
    data = np.arange(256, dtype='uint16').reshape(16, 16)
    cv2.GaussianBlur(data, (3, 3), 1.)
    Image.fromarray(data).save(io.BytesIO(), format='PNG')
    for write, read in ((fits.writeto, fits.getdata), (tifffile.imwrite, tifffile.imread)):
        buf = io.BytesIO()
        write(buf, data)
        buf.seek(0)
        if not np.array_equal(read(buf), data):
            raise RuntimeError('16-bit image round trip failed')
    db = platesolve._database()
    return dict(ok=True, version=__version__, windows=titles, opencv=cv2.__version__,
                numpy=np.__version__, scipy=scipy.__version__, libraw=rawpy.libraw_version,
                solver=type(db).__name__)


def main():
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    if len(sys.argv) == 3 and sys.argv[1] == '--self-test':
        with Path(sys.argv[2]).open('x', encoding='utf-8') as out:
            try:
                try:
                    result = self_test()
                finally:
                    shutdown_gui()
            except Exception:
                result = dict(ok=False, error=traceback.format_exc())
            json.dump(result, out, ensure_ascii=False, indent=2)
        return int(not result['ok'])
    try:
        from starweave.gui import run
        try:
            return run()
        finally:
            shutdown_gui()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(
            None, f'시작 중 오류가 발생했습니다.\n\n{type(exc).__name__}  {exc}\n\n'
            'StarWeave.exe와 _internal 폴더가 함께 있는지 확인해 주세요.',
            'StarWeave', 0x10,
        )
        return 1


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main())
