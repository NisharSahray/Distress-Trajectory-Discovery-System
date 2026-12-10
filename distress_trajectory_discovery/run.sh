#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer local .venv if present, otherwise use system python3
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
    STREAMLIT_BIN=".venv/bin/streamlit"
else
    PYTHON_BIN="python3"
    STREAMLIT_BIN="streamlit"
fi

echo "1/3 Generating synthetic dataset..."
"$PYTHON_BIN" generate_data.py

echo "2/3 Training K-Means clustering model..."
"$PYTHON_BIN" model.py

echo "3/3 Launching Streamlit dashboard..."
exec "$STREAMLIT_BIN" run app.py
