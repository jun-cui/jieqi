@echo off
rem Jieqi Arena: matches between two engines. A match keeps running when its window is closed;
rem run arena.cmd again to see it. Options: --stay (keep running), --lan (phones too).
where node >nul 2>nul || (echo Jieqi Arena needs Node.js 22.12 or newer: https://nodejs.org & pause & exit /b 1)
rem The first time only: links the packages here to each other. It downloads nothing.
if not exist "%~dp0node_modules\jieqi-standard" call npm install --prefix "%~dp0." || (pause & exit /b 1)
start "Jieqi Arena" /min node "%~dp0arena\server.js" %*
