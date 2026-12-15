#!/bin/bash
cd "$(dirname "$0")"
python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt && .venv/bin/python scan.py --serve
