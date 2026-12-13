@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv-amt\Scripts\python.exe" if exist ".venv-sep\Scripts\python.exe" if exist ".venv-amt\.agt-ready" goto serve
where.exe py >nul 2>nul
if errorlevel 1 (
    python -X utf8 scripts\bootstrap.py
) else (
    py -3.11 -X utf8 scripts\bootstrap.py
)
if errorlevel 1 goto failed
:serve
".venv-amt\Scripts\python.exe" -X utf8 scripts\serve.py --open %*
if errorlevel 1 goto failed
popd
exit /b 0
:failed
echo Check the messages above. Setup needs 64-bit Python 3.11 and internet access.
popd
pause
exit /b 1
