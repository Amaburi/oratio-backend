#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --ws websockets --ws-max-size 80000 --ws-max-queue 2 --no-access-log
