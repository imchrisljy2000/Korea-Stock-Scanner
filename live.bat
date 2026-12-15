@echo off
chcp 65001 >nul
cd /d "%~dp0"
py -m pip install -q -r requirements.txt
py scan.py --live --telegram --serve
pause
