@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Pierwsze uruchomienie: instaluję potrzebne biblioteki.
    echo To może potrwać kilka minut i wymaga internetu...
    echo.
    py -3.11 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo Nie znaleziono Pythona. Zainstaluj Python 3.11 z python.org
        echo i zaznacz przy instalacji "Add python.exe to PATH".
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Błąd instalacji bibliotek. Usuń folder .venv i spróbuj ponownie.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" test_live.py %*
echo.
pause
