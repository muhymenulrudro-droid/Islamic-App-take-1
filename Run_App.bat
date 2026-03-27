@echo off
TITLE Islamic Emotion App

:: Go to the directory of this script (E:\Islamic App take 1)
cd /d "%~dp0"

echo ==========================================================
echo Starting Islamic Emotion App...
echo ==========================================================
echo.

echo Launching the webcam...
python real_time_inference.py

echo.
pause
