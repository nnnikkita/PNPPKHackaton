#!/usr/bin/env bash
cd "$(dirname "$0")/frontend"
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
streamlit run app.py
