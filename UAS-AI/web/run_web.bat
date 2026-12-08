@echo off
cd /d "%~dp0"
if not exist .venv_web python -m venv .venv_web
call .venv_web\Scripts\activate.bat
pip install -q -r requirements.txt
python app.py
pause
