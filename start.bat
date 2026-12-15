@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -m pip install -q -r requirements.txt || goto err
py scan.py --serve
pause
exit /b
:err
echo Python is not installed. Get it from https://www.python.org/downloads/
pause
