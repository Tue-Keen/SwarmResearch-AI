@echo off
rem Starts the SwarmResearch AI dashboard on Windows. The first start installs everything.
setlocal
cd /d "%~dp0"

rem Ask for settings when there are none yet, or when no model is set in them.
if defined OPENAI_MODEL goto :configured
findstr /r /c:"^OPENAI_MODEL=[a-zA-Z0-9]" .env >nul 2>nul && goto :configured
echo No AI model is set up yet. Which one do you want to use?
echo   L = a local model in LM Studio (free, runs on this computer)
echo   O = OpenAI or another online service (needs an API key)
choice /c LO /n /m "Press L or O: "
if errorlevel 2 goto :online
if not errorlevel 1 goto :failed
if exist .env copy /y .env .env.old >nul
copy /y config\lmstudio.example.ini .env >nul || goto :failed
echo Using the LM Studio settings. Keep LM Studio open with its server on.
goto :configured

:online
if not exist .env copy .env.example .env >nul
echo Fill in OPENAI_MODEL and OPENAI_API_KEY, save the file, then run this again.
start "" notepad .env
pause
exit /b 0

:configured
set "PY=.venv\Scripts\python.exe"
if not exist %PY% goto :create
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul && goto :packages
echo The Python environment here is too old or broken. Creating it again...

:create
echo Creating a Python environment...
py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul && (
    py -3 -m venv --clear .venv || goto :failed
    goto :packages
)
python -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul && (
    python -m venv --clear .venv || goto :failed
    goto :packages
)
echo Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/
goto :failed

:packages
fc /b requirements.txt .venv\installed.txt >nul 2>nul && goto :run
echo Installing packages. This takes a few minutes the first time...
%PY% -m pip install --disable-pip-version-check -r requirements.txt || goto :failed
copy /y requirements.txt .venv\installed.txt >nul

:run
echo.
echo Opening http://localhost:8501 - keep this window open while you use the dashboard.
start "" /min cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8501"
%PY% -m streamlit run app\main.py --server.headless true || goto :failed
exit /b 0

:failed
echo.
echo Something went wrong. The messages above say what. You need Python 3.11 or newer.
pause
exit /b 1
