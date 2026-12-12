#!/usr/bin/env bash
cd "$(dirname "$0")/backend"
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
uvicorn app.main:app --reload
