@echo off
rem Starts the SwarmResearch AI dashboard on Windows. The first start installs everything.
setlocal
cd /d "%~dp0"

if exist .env goto :configured
echo There is no settings file yet. Which model will you use?
echo   L = LM Studio on this computer, with free academic search
echo   O = Something else: opens the settings file for you to fill in
choice /c LO /n /m "Press L or O: "
if errorlevel 2 (
    copy .env.example .env >nul
    echo Created .env. Fill it in, save it, then run this again.
    notepad .env
    exit /b 1
)
copy config\lmstudio.example.ini .env >nul

:configured
if not exist .venv\Scripts\python.exe (
    echo Creating a Python environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv || goto :failed
)

if not exist .venv\installed.txt (
    echo Installing packages. This takes a few minutes, once only...
    .venv\Scripts\python -m pip install --disable-pip-version-check -r requirements.txt || goto :failed
    echo done> .venv\installed.txt
)

echo.
echo Opening http://localhost:8501 - keep this window open while you use the dashboard.
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8501"
.venv\Scripts\python -m streamlit run app\main.py --server.headless true || goto :failed
exit /b 0

:failed
echo.
echo Something went wrong. The messages above say what. You need Python 3.11 or newer.
pause
exit /b 1
