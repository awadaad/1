@echo off
setlocal
cd /d "%~dp0" || exit /b 1
echo Optional local face tools from OpenCV Zoo. Requires about 39 MB.
echo YuNet is MIT licensed. SFace uses Apache 2.0. Licenses are saved in Vision.
py -3.12 -I -c "import sys" >nul 2>nul
if errorlevel 1 goto fallback
py -3.12 -I -B pilot.py --install-vision
goto result
:fallback
python -I -B pilot.py --install-vision
:result
if not errorlevel 1 goto done
echo Face tools unavailable. Check your connection or the package. Other edits can still run.
pause
exit /b 1
:done
pause
exit /b 0
