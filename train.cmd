@echo off
rem Trains Makojie AB by self-play: train.cmd [hours] [run]
rem Stop it at any time with Ctrl+C; running it again continues where it stopped.
setlocal
set HOURS=%1
if "%HOURS%"=="" set HOURS=3
set RUN=%2
if "%RUN%"=="" set RUN=makojie-ab
set PY=%~dp0train\.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
cd /d "%~dp0train"
"%PY%" -m jieqi_train loop --run %RUN% --hours %HOURS%
endlocal
