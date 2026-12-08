#!/usr/bin/env bash
cd "$(dirname "$0")"
[ -d .venv_web ] || python3 -m venv .venv_web
source .venv_web/bin/activate
pip install -q -r requirements.txt
python app.py
