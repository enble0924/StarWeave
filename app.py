"""Desktop entry point for the private Windows runtime in the public installer."""
import ctypes
import gc
import io
import json
import os
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
SITE = RUNTIME / "Lib" / "site-packages"
QT = SITE / "PySide6"
_DLL_HANDLES = []


def prepare(test):
    if not sys.flags.isolated or not Path(sys.executable).resolve().is_relative_to(RUNTIME):
        raise RuntimeError("전용 실행 환경으로 시작하세요.")
    plugin = "qoffscreen.dll" if test else "qwindows.dll"
    if not (QT / "plugins" / "platforms" / plugin).is_file():
        raise FileNotFoundError(f"Qt 표시 모듈을 찾을 수 없습니다.  {plugin}")
    # Ignore the working directory, user site, other Qt installations and PYTHONPATH.
    sys.path[:] = [str(RUNTIME / f"python{sys.version_info.major}{sys.version_info.minor}.zip"),
                   str(RUNTIME), str(SITE), str(ROOT)]
    os.environ["QT_PLUGIN_PATH"] = str(QT / "plugins")
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(QT / "plugins" / "platforms")
    os.environ["QT_QPA_PLATFORM"] = "offscreen" if test else "windows"
    os.environ.pop("QT_QPA_PLATFORMTHEME", None)
    os.environ.pop("QT_STYLE_OVERRIDE", None)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    # Keep the handles alive for delayed imports, including the VC runtime for OpenCV.
    for directory in (QT, SITE / "shiboken6", SITE / "rawpy"):
        if directory.is_dir():
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf8")
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf8")


def add_notices(window):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
    from PySide6.QtWidgets import QDialog, QTextBrowser, QVBoxLayout
    from starweave.gui import _button, _label
    from starweave import __version__

    dialog = QDialog(window)
    dialog.setWindowTitle(f"StarWeave {__version__} · 오픈소스와 개인정보 안내")
    dialog.resize(760, 550)
    layout = QVBoxLayout(dialog)
    layout.addWidget(_label("Qt · PySide6  /  GNU LGPL v3", "heading"))
    browser = QTextBrowser()
    browser.setStyleSheet("QTextBrowser {background:#101827; border:0; padding:12px;}")
    browser.setOpenLinks(False)
    browser.anchorClicked.connect(
        lambda url: QDesktopServices.openUrl(url) if url.scheme() == "https" else None)
    try:
        browser.setMarkdown((ROOT / "NOTICE.md").read_text(encoding="utf-8-sig"))
    except OSError:
        browser.setPlainText("NOTICE.md를 열 수 없습니다. 설치 파일을 확인해 주세요.")
    layout.addWidget(browser)
    layout.addWidget(_button("닫기", dialog.accept), alignment=Qt.AlignmentFlag.AlignRight)
    button = _button("Qt · 라이선스", dialog.open, "quiet", "오픈소스와 개인정보 안내  F1")
    footer = window.centralWidget().layout()
    footer.itemAt(footer.count() - 1).layout().addWidget(button)
    QShortcut(QKeySequence("F1"), window, activated=dialog.open)
    return button, dialog, browser


def self_test(app, main_window, notices):
    """Exercise the installed application without opening any user image or network."""
    import cv2
    import numpy as np
    import rawpy
    import scipy
    import tifffile
    import PySide6
    from astropy.io import fits
    from PIL import Image
    from starweave import __version__, background, platesolve
    from starweave.bg_gui import BackgroundWindow
    from starweave.develop_gui import DevelopWindow
    from starweave.mcp_jobs import default_paths

    default_paths()
    windows = [main_window, BackgroundWindow(), DevelopWindow()]
    for window in windows:
        window.show()
    app.processEvents()
    if not all(w.isVisible() and not w.windowIcon().pixmap(32).isNull() for w in windows):
        raise RuntimeError("응용 프로그램 창 또는 아이콘을 열지 못했습니다.")
    button, dialog, browser = notices
    button.click()
    app.processEvents()
    if not dialog.isVisible() or "Qt" not in browser.toPlainText():
        raise RuntimeError("라이선스 안내를 확인할 수 없습니다.")
    dialog.accept()
    titles = [w.windowTitle() for w in windows]
    for window in reversed(windows):
        window.close()
    app.processEvents()

    data = np.arange(256, dtype="uint16").reshape(16, 16)
    cv2.GaussianBlur(data, (3, 3), 1.)
    Image.fromarray(data).save(io.BytesIO(), format="PNG")
    for write, read in ((fits.writeto, fits.getdata), (tifffile.imwrite, tifffile.imread)):
        buf = io.BytesIO()
        write(buf, data)
        buf.seek(0)
        if not np.array_equal(read(buf), data):
            raise RuntimeError("16비트 이미지 저장 검사 실패")

    rng = np.random.default_rng(312)
    y, x = np.mgrid[:192, :256]
    image = (450 + .2*x + .4*y + rng.normal(0, .6, x.shape)).astype("float32")
    image[70, 100] += 500
    settings = background.Settings(mode="sky")
    fixed = background.render(image, background.fit(image, settings), settings)
    if (not np.isfinite(fixed).all() or np.std(fixed) >= np.std(image)
            or fixed[70, 100] - np.median(fixed) < 400):
        raise RuntimeError("합성 하늘 배경 보정 검사 실패")
    db = platesolve._database()
    return dict(ok=True, version=__version__, windows=titles, opencv=cv2.__version__,
                python=sys.version.split()[0], qt=PySide6.__version__, notices=True,
                numpy=np.__version__, scipy=scipy.__version__, libraw=rawpy.libraw_version,
                solver=type(db).__name__, background=True, fits=True, tiff=True)


def run(test=False):
    prepare(test)
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication
    from starweave import gui

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("StarWeave.Public")
    app = QApplication(["StarWeave"])
    try:
        if not test and len(sys.argv) > 1 and sys.argv[1] in (
                "--background", "--develop", "--photometry", "--restore", "--finish"):
            return gui.run()
        app.setApplicationName("StarWeave")
        app.setWindowIcon(gui._app_icon())
        app.setFont(QFont("Malgun Gothic", 10))
        window = gui.Window()
        notices = add_notices(window)
        if test:
            return self_test(app, window, notices)
        window.show()
        return app.exec()
    finally:
        # Finish native destruction on the Qt owner thread before interpreter teardown.
        for widget in app.topLevelWidgets():
            if widget.parent() is None:
                widget.deleteLater()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        gc.collect()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.shutdown()


def main():
    if sys.argv[1:2] == ["--self-test"]:
        if len(sys.argv) != 3:
            return 2
        with Path(sys.argv[2]).open("x", encoding="utf8") as output:
            try:
                result = run(test=True)
            except Exception:
                result = dict(ok=False, error=traceback.format_exc())
            json.dump(result, output, ensure_ascii=False, indent=2)
        return int(not result["ok"])
    try:
        return run()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(
            None, f"StarWeave를 열 수 없습니다.\n\n{type(exc).__name__}  {exc}\n\n"
            "인터넷 연결을 확인하고 다시 실행하세요. 오류가 계속되면 프로그램을 다시 설치하세요.",
            "StarWeave", 0x10)
        return 1


if __name__ == "__main__":
    sys.exit(main())
