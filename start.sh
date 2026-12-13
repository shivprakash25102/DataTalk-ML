#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    for candidate in python3.12 python3.11 python3.13 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)' 2>/dev/null; then
            "$candidate" -m venv .venv
            break
        fi
    done
fi
if [ ! -x .venv/bin/python ]; then
    echo "Install Python 3.12 from https://www.python.org/downloads/macos/ and run bash start.sh again."
    exit 1
fi
if [ ! -f .venv/installed ] || [ requirements.txt -nt .venv/installed ]; then
    .venv/bin/python -m pip install -r requirements.txt
    touch .venv/installed
fi
exec .venv/bin/python run_local.py
