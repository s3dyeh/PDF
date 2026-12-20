@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "..\tmp\s3dyeh-gradio\Scripts\python.exe" set "PY=..\tmp\s3dyeh-gradio\Scripts\python.exe"
set "PDF_CONFIG="
if exist "config\pdf-parsers.json" set "PDF_CONFIG=%CD%\config\pdf-parsers.json"
if not defined PDF_CONFIG if exist "..\RealKnowledgeHub-FastAPI\config\pdf-parsers.json" set "PDF_CONFIG=%CD%\..\RealKnowledgeHub-FastAPI\config\pdf-parsers.json"
if "%~1"=="" (
    "%PY%" -u -c "import os; from pathlib import Path; from s3dyeh.gradio_ui import launch; launch(port=None, config=Path(os.environ['PDF_CONFIG']) if os.environ.get('PDF_CONFIG') else None)"
) else (
    if defined PDF_CONFIG (
        "%PY%" -u -m s3dyeh gradio --config "%PDF_CONFIG%" %*
    ) else (
        "%PY%" -u -m s3dyeh gradio %*
    )
)
set "RESULT=%ERRORLEVEL%"
popd
if not "%RESULT%"=="0" pause
exit /b %RESULT%
