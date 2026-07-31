@echo off
REM ============================================================================
REM Resolve AI Auto-Editor - Startup Script
REM ============================================================================
REM This script:
REM 1. Checks for Python installation
REM 2. Creates/activates virtual environment
REM 3. Installs all required dependencies
REM 4. Starts Ollama server (if not running)
REM 5. Pulls required AI models (gemma3:4b, qwen2.5:7b-instruct-q4_K_M)
REM 6. Launches the AI Editor GUI
REM ============================================================================

setlocal enabledelayedexpansion

echo ============================================================================
echo  Resolve AI Auto-Editor - Setup and Launch
echo ============================================================================
echo.

REM ----------------------------------------------------------------------------
REM Step 1: Check Python installation
REM ----------------------------------------------------------------------------
echo [1/7] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.10 or later from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo Found Python %PYTHON_VERSION%
echo.

REM ----------------------------------------------------------------------------
REM Step 2: Create virtual environment if it doesn't exist
REM ----------------------------------------------------------------------------
echo [2/7] Setting up virtual environment...
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Virtual environment created successfully.
) else (
    echo Virtual environment already exists.
)
echo.

REM ----------------------------------------------------------------------------
REM Step 3: Activate virtual environment
REM ----------------------------------------------------------------------------
echo [3/7] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo ERROR: Failed to activate virtual environment.
    pause
    exit /b 1
)
echo Virtual environment activated.
echo.

REM ----------------------------------------------------------------------------
REM Step 4: Install/upgrade pip
REM ----------------------------------------------------------------------------
echo Upgrading pip...
python -m pip install --upgrade pip --quiet
echo.

REM ----------------------------------------------------------------------------
REM Step 5: Install dependencies
REM ----------------------------------------------------------------------------
echo [4/7] Installing Python dependencies...
if exist "requirements.txt" (
    echo Installing packages from requirements.txt...
    pip install -r requirements.txt --quiet
    if errorlevel 1 (
        echo WARNING: Some packages may have failed to install.
        echo Trying to continue...
    )
    echo Dependencies installed.
) else (
    echo ERROR: requirements.txt not found!
    pause
    exit /b 1
)
echo.

REM ----------------------------------------------------------------------------
REM Step 6: Start Ollama server and pull models
REM ----------------------------------------------------------------------------
echo [5/7] Checking Ollama server and models...

REM Check if Ollama is already running
tasklist /FI "IMAGENAME eq ollama.exe" 2>nul | find "ollama.exe" >nul
if errorlevel 1 (
    echo Ollama server not running. Starting Ollama...
    start "" ollama serve
    echo Waiting for Ollama server to start (10 seconds)...
    timeout /t 10 /nobreak >nul
) else (
    echo Ollama server is already running.
)

REM Verify Ollama is accessible
echo Checking Ollama connection...
curl -s http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo WARNING: Cannot connect to Ollama server.
    echo Please ensure Ollama is installed from https://ollama.ai
    echo Attempting to continue anyway...
) else (
    echo Connected to Ollama server.
)
echo.

REM Pull required models
echo [6/7] Ensuring AI models are available...
echo This may take several minutes on first run (downloading 5-10 GB total).
echo.

echo Checking gemma3:4b (vision model)...
ollama list | find "gemma3" >nul 2>&1
if errorlevel 1 (
    echo Pulling gemma3:4b... This may take 5-15 minutes depending on your connection.
    echo Progress will be shown below:
    call ollama pull gemma3:4b
    if errorlevel 1 (
        echo WARNING: Failed to pull gemma3:4b. Vision analysis will not work.
        echo You can manually pull it later with: ollama pull gemma3:4b
    ) else (
        echo gemma3:4b pulled successfully!
    )
) else (
    echo gemma3:4b is already available.
)
echo.

echo Checking qwen2.5:7b-instruct-q4_K_M (planning model)...
ollama list | find "qwen2.5" >nul 2>&1
if errorlevel 1 (
    echo Pulling qwen2.5:7b-instruct-q4_K_M... This may take 5-15 minutes.
    echo Progress will be shown below:
    call ollama pull qwen2.5:7b-instruct-q4_K_M
    if errorlevel 1 (
        echo WARNING: Failed to pull qwen2.5:7b-instruct-q4_K_M. Edit planning will not work.
        echo You can manually pull it later with: ollama pull qwen2.5:7b-instruct-q4_K_M
    ) else (
        echo qwen2.5:7b-instruct-q4_K_M pulled successfully!
    )
) else (
    echo qwen2.5:7b-instruct-q4_K_M is already available.
)
echo.

REM ----------------------------------------------------------------------------
REM Step 7: Launch the AI Editor GUI
REM ----------------------------------------------------------------------------
echo [7/7] Launching Resolve AI Auto-Editor...
echo.
echo ============================================================================
echo  Starting application...
echo ============================================================================
echo.
echo If you encounter any errors:
echo   1. Ensure DaVinci Resolve is running
echo   2. Ensure Ollama is running (ollama serve)
echo   3. Check that both AI models are pulled (see above)
echo.
echo Press Ctrl+C to stop the application.
echo ============================================================================
echo.

python main.py

if errorlevel 1 (
    echo.
    echo Application exited with an error.
    echo Check the messages above for details.
    pause
)

endlocal
