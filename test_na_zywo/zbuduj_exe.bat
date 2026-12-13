@echo off
rem Buduje TestPJM.exe (wersja bez instalacji). Wynik: ..\..\testpjm_build\dist\TestPJM
rem Wymaga Pythona 3.11. Ta sama wersja MediaPipe co w aplikacji (1.2.3), bez TensorFlow.
chcp 65001 >nul
cd /d "%~dp0"
set B=..\..\testpjm_build
if not exist "%B%\venv\Scripts\python.exe" (
    py -3.11 -m venv "%B%\venv"
    "%B%\venv\Scripts\python.exe" -m pip install --upgrade pip
    "%B%\venv\Scripts\python.exe" -m pip install mediapipe==1.2.3 numpy pillow pygrabber pyinstaller
)
"%B%\venv\Scripts\python.exe" -m PyInstaller --noconfirm --onedir --console --name TestPJM --distpath "%B%\dist" --workpath "%B%\work" --specpath "%B%" --collect-all mediapipe --exclude-module tensorflow --exclude-module tkinter test_live.py
set D=%B%\dist\TestPJM
mkdir "%D%\models" "%D%\fonts" "%D%\wynik" 2>nul
copy /y models\hand_landmarker.task "%D%\models\" >nul
copy /y models\mlp_weights.npz "%D%\models\" >nul
copy /y models\scaler.json "%D%\models\" >nul
copy /y models\pjm_landmarks_lopo_final.json "%D%\models\" >nul
copy /y fonts\Nunito-SemiBold.ttf "%D%\fonts\" >nul
copy /y fonts\Nunito-ExtraBold.ttf "%D%\fonts\" >nul
copy /y fonts\OFL.txt "%D%\fonts\" >nul
copy /y INSTRUKCJA.txt "%D%\" >nul
"%D%\TestPJM.exe" --sprawdz
echo Gotowe: %D%  (spakuj ten folder do ZIP)
pause
