#!/usr/bin/env bash
# Solar Farm Mission Control - Linux / macOS / Jetson Ground Station Startup Script
set -euo pipefail
cd "$(dirname "$0")"
exec python3 -m streamlit run dashboard/dashboard.py --server.port 8501
