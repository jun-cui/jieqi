@echo off
rem Jieqi GUI: play and analyze with the engines in engines\. It opens in a window of its own
rem and stops when that window is closed. Options: --stay (keep running), --lan (phones too).
where node >nul 2>nul || (echo Jieqi GUI needs Node.js 22.12 or newer: https://nodejs.org & pause & exit /b 1)
rem The first time only: links the packages here to each other. It downloads nothing.
if not exist "%~dp0node_modules\jieqi-standard" call npm install --prefix "%~dp0." || (pause & exit /b 1)
start "Jieqi GUI" /min node "%~dp0gui\server.js" %*
