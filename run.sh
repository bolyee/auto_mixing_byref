#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 명시적으로 선택한 Python 또는 프로젝트 가상환경을 우선한다.
python="${AUTOMIX_PYTHON:-.venv/bin/python}"
if [[ -z "${AUTOMIX_PYTHON:-}" && ! -x "$python" ]]; then
    if [[ -x venv/bin/python ]]; then
        python=venv/bin/python
    elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
        python="$VIRTUAL_ENV/bin/python"
    elif [[ -f .automix-python ]]; then
        IFS= read -r python < .automix-python
    else
        python=python3
    fi
fi
export NUMBA_CACHE_DIR="$PWD/.cache/numba"
if [[ $# == 0 ]]; then
    set -- main.py
fi
exec "$python" -B "$@"
