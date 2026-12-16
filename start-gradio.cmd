@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "..\tmp\realsoft-gradio\Scripts\python.exe" set "PY=..\tmp\realsoft-gradio\Scripts\python.exe"
if "%~1"=="" (
    "%PY%" -u -c "from realsoft_pdf.gradio_ui import launch; launch(port=None)"
) else (
    "%PY%" -u -m realsoft_pdf gradio %*
)
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
