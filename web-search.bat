@echo off
rem Turns on web search: asks for a Tavily key and saves it in the settings file on this computer.
setlocal
cd /d "%~dp0"
if not exist .env (
    echo Run start.bat once first, so that there is a settings file.
    goto :end
)
echo Web search uses Tavily. To get a key:
echo   1. Sign up at https://app.tavily.com
echo   2. Copy the API key it shows you. It starts with tvly-
echo.
echo Paste the key here with Ctrl+V, then press Enter. It is saved only on this computer.
set "TAVILY_KEY="
set /p "TAVILY_KEY=Key: "
powershell -NoProfile -ExecutionPolicy Bypass -File config\set_search_key.ps1
if errorlevel 1 goto :end
echo.
echo Web search is on. If the dashboard is open, close its black window, then run start.bat again.
:end
echo.
pause
