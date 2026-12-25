#!/bin/sh
set -eu
LC_ALL=C
export LC_ALL
PYTHONHASHSEED=0
export PYTHONHASHSEED
cd "$(dirname "$0")"
exec python3 -B verify.py
