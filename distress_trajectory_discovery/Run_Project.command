#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "=================================================="
echo "  Distress Trajectory Discovery System"
echo "=================================================="

# Use local virtual environment if available, otherwise create or fallback to python3
if [ -x ".venv/bin/python" ]; then
    PYTHON_BIN=".venv/bin/python"
    STREAMLIT_BIN=".venv/bin/streamlit"
else
    PYTHON_BIN="python3"
    STREAMLIT_BIN="streamlit"
fi

# Ensure dataset and trained models exist
if [ ! -f "data/distress_trajectory_data.csv" ]; then
    echo "Generating synthetic dataset..."
    "$PYTHON_BIN" generate_data.py
fi

if [ ! -f "models/scaler.pkl" ] || [ ! -f "models/kmeans_model.pkl" ]; then
    echo "Training K-Means clustering model..."
    "$PYTHON_BIN" model.py
fi

# If Streamlit is already running on port 8501, open it directly in the browser
if lsof -i :8501 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "Dashboard is already running at http://localhost:8501"
    echo "Opening in your default browser..."
    open "http://localhost:8501"
    exit 0
fi

echo "Starting Streamlit dashboard at http://localhost:8501 ..."
echo "Keep this window open while using the app. Press Ctrl+C to stop."
exec "$STREAMLIT_BIN" run app.py --server.port 8501
