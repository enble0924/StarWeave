@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH=%~dp0."
set "PYTHONNOUSERSITE=1"
set "OPENBLAS_NUM_THREADS=2"
set "PYTHONUTF8=1"
set "SWBIN=%~dp0.venv\Scripts"
if exist "%SWBIN%\python.exe" goto ready
goto missingdeps

:ready
if /i "%~1"=="--check" goto check
set "SWMODE="
if /i "%~1"=="--background" set "SWMODE=--background"
set "STARWEAVE_INPUT="
if /i "%~1"=="--background" set "STARWEAVE_INPUT=%~2"
if /i "%~1"=="--develop" set "STARWEAVE_INPUT=%~2"
if /i "%~1"=="--develop" set "SWMODE=--develop"
if /i "%~1"=="--photometry" set "SWMODE=--photometry"
if /i "%~1"=="--restore" set "SWMODE=--restore"
if /i "%~1"=="--finish" set "SWMODE=--finish"
if not exist "%SWBIN%\pythonw.exe" goto console
start "" "%SWBIN%\pythonw.exe" -m starweave %SWMODE%
if errorlevel 1 goto console
exit /b 0
:console
"%SWBIN%\python.exe" -m starweave %SWMODE%
if errorlevel 1 goto failed
exit /b 0
:check
set "QT_QPA_PLATFORM=offscreen"
"%SWBIN%\python.exe" -c "from PySide6.QtWidgets import QApplication; from starweave.gui import Window; from starweave.bg_gui import BackgroundWindow; from starweave.develop_gui import DevelopWindow; from starweave import __version__, photometry; import rawpy, tetra3; a=QApplication([]); w=Window(); b=BackgroundWindow(); c=DevelopWindow(restoration=True); assert c.tabs.currentIndex()==3; c.tabs.setCurrentIndex(4); assert c.tabs.currentIndex()==4; w.show(); b.show(); c.show(); a.processEvents(); c.close(); b.close(); w.close(); print('StarWeave',__version__,'OK')"
exit /b %errorlevel%
:missingdeps
echo StarWeave could not find the project libraries.
echo Set up .venv as described in README.md.
:failed
if /i not "%~1"=="--check" pause
exit /b 1
