#!/usr/bin/env bash
# ==============================================================================
# setup_jetson_orin_nano.sh
# Idempotent Native JetPack 6.1 (L4T R36.4, CUDA 12.6, TensorRT 10.3, Py 3.10)
# Setup Script for Solar Farm Mission Control (Drone-Solar-Workshop-II)
#
# Target Hardware: NVIDIA Jetson Orin Nano 8GB Dev Kit
# Environment:     Native JetPack 6.1 OS + Python venv (--system-site-packages)
#
# Usage:
#   bash scripts/setup_jetson_orin_nano.sh [options]
#
# Options:
#   --with-dashboard    Also install Streamlit Ground Station UI dependencies
#   --export-tensorrt   Export both YOLO26n .pt weights to FP16 .engine on device
#   --bench-test        Run Module B selftest + offline jetson_edge_runner test
#   --venv PATH         Virtualenv path (default: <repo>/.venv)
#   --skip-apt          Skip apt-get system package & libcusparselt0 installation
#   -h, --help          Show this help message
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${REPO_ROOT}/.venv"
WITH_DASHBOARD=0
EXPORT_TRT=0
RUN_BENCH=0
SKIP_APT=0

# Official NVIDIA JetPack 6.1 (L4T R36.4 / CUDA 12.6 / Python 3.10) PyTorch wheel
JP61_TORCH_WHL="https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl"
TORCHVISION_TAG="v0.20.0"
TORCHVISION_VER="0.20.0"
CUSPARSELT_VER="0.7.0"
CUSPARSELT_DEB="cusparselt-local-tegra-repo-ubuntu2204-${CUSPARSELT_VER}_1.0-1_arm64.deb"
CUSPARSELT_URL="https://developer.download.nvidia.com/compute/cusparselt/${CUSPARSELT_VER}/local_installers/${CUSPARSELT_DEB}"

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-dashboard)   WITH_DASHBOARD=1; shift ;;
        --export-tensorrt)  EXPORT_TRT=1; shift ;;
        --bench-test)       RUN_BENCH=1; shift ;;
        --skip-apt)         SKIP_APT=1; shift ;;
        --venv)
            [[ $# -ge 2 ]] || { echo "[ERROR] --venv requires a path argument." >&2; exit 1; }
            VENV_DIR="$2"; shift 2 ;;
        -h|--help)          usage; exit 0 ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage
            exit 1 ;;
    esac
done

log()  { printf '\n\033[1;34m[JETSON-SETUP]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*" >&2; }
err()  { printf '\033[1;31m[ERROR]\033[0m %s\n' "$*" >&2; }

cd "${REPO_ROOT}"

# ------------------------------------------------------------------------------
# 1. Hardware & JetPack 6.1 Pre-flight Checks
# ------------------------------------------------------------------------------
log "1/7 Checking Jetson hardware & JetPack release..."
ARCH="$(uname -m)"
if [[ "${ARCH}" != "aarch64" ]]; then
    warn "Detected architecture '${ARCH}' (expected 'aarch64' on Jetson Orin Nano)."
    warn "Continuing may fail on NVIDIA ARM64 JetPack wheels."
fi

if [[ -f /etc/nv_tegra_release ]]; then
    TEGRA_REL="$(cat /etc/nv_tegra_release)"
    echo "    L4T release: ${TEGRA_REL}"
    if [[ "${TEGRA_REL}" != *"R36"* ]]; then
        warn "Expected JetPack 6.x (L4T R36.x). Found: ${TEGRA_REL}"
    fi
else
    warn "/etc/nv_tegra_release not found — are you running on a Jetson device?"
fi

PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "    System Python: ${PY_VER}"
if [[ "${PY_VER}" != "3.10" ]]; then
    warn "JetPack 6.1 PyTorch wheel targets Python 3.10 (cp310). Detected Python ${PY_VER}."
fi

AVAIL_GB="$(df -BG "${REPO_ROOT}" | awk 'NR==2 {gsub("G","",$4); print $4}')"
echo "    Free disk space: ${AVAIL_GB} GB"
if [[ "${AVAIL_GB}" -lt 6 ]]; then
    warn "Less than 6 GB free. TensorRT engine export & torchvision build need ~4-6 GB."
fi

# ------------------------------------------------------------------------------
# 2. System APT Dependencies + libcusparselt0 (fixes libcusparseLt.so.0 error)
# ------------------------------------------------------------------------------
if [[ "${SKIP_APT}" -eq 0 ]]; then
    log "2/7 Installing APT system packages (OpenCV/GStreamer, V4L2, build libs)..."
    sudo apt-get update
    sudo apt-get install -y \
        python3-pip \
        python3-venv \
        python3-dev \
        python3-opencv \
        gstreamer1.0-tools \
        gstreamer1.0-plugins-good \
        gstreamer1.0-plugins-bad \
        v4l-utils \
        libopenblas-dev \
        libjpeg-dev \
        zlib1g-dev \
        libopenmpi-dev \
        libavcodec-dev \
        libavformat-dev \
        libswscale-dev \
        git \
        wget \
        curl

    if ! dpkg -s libcusparselt0 >/dev/null 2>&1; then
        log "Installing NVIDIA libcusparselt0 (${CUSPARSELT_VER}) for JetPack 6.1 PyTorch..."
        TMP_DIR="$(mktemp -d)"
        trap 'rm -rf "${TMP_DIR}"' EXIT
        wget -q --show-progress -O "${TMP_DIR}/${CUSPARSELT_DEB}" "${CUSPARSELT_URL}"
        sudo dpkg -i "${TMP_DIR}/${CUSPARSELT_DEB}"
        sudo cp /var/cusparselt-local-tegra-repo-ubuntu2204-"${CUSPARSELT_VER}"/cusparselt-*-keyring.gpg /usr/share/keyrings/
        sudo apt-get update
        sudo apt-get install -y libcusparselt0 libcusparselt-dev
        rm -rf "${TMP_DIR}"
        trap - EXIT
    else
        echo "    libcusparselt0 already installed."
    fi
else
    log "2/7 Skipping APT system packages (--skip-apt)."
fi

# ------------------------------------------------------------------------------
# 3. Create / Activate Native Virtualenv (--system-site-packages)
# ------------------------------------------------------------------------------
log "3/7 Preparing virtual environment at ${VENV_DIR} (--system-site-packages)..."
if [[ ! -d "${VENV_DIR}" ]]; then
    python3 -m venv --system-site-packages "${VENV_DIR}"
else
    echo "    Reusing existing virtualenv at ${VENV_DIR}."
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python3 -m pip install --upgrade pip setuptools wheel

# ------------------------------------------------------------------------------
# 4. Install JetPack 6.1 PyTorch (CUDA 12.6) + Matching TorchVision 0.20.0
# ------------------------------------------------------------------------------
log "4/7 Checking / installing NVIDIA JetPack 6.1 PyTorch & TorchVision..."
if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "    CUDA-enabled PyTorch already installed: $(python3 -c 'import torch; print(torch.__version__)')"
else
    echo "    Installing official NVIDIA JP 6.1 PyTorch wheel..."
    python3 -m pip install --no-cache-dir "${JP61_TORCH_WHL}"
fi

# Verify PyTorch CUDA immediately
python3 -c "import torch; print('    PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

if python3 -c "import torchvision; print('    TorchVision already installed:', torchvision.__version__)" >/dev/null 2>&1; then
    python3 -c "import torchvision; print('    TorchVision already installed:', torchvision.__version__)"
else
    echo "    Building TorchVision ${TORCHVISION_VER} from source (matches PyTorch 2.5 on JP 6.1)..."
    TV_BUILD_DIR="$(mktemp -d)"
    trap 'rm -rf "${TV_BUILD_DIR}"' EXIT
    git clone --branch "${TORCHVISION_TAG}" --depth 1 https://github.com/pytorch/vision.git "${TV_BUILD_DIR}/vision"
    (
        cd "${TV_BUILD_DIR}/vision"
        export BUILD_VERSION="${TORCHVISION_VER}"
        export MAX_JOBS="${MAX_JOBS:-4}"
        python3 -m pip install --no-build-isolation --no-deps .
    )
    rm -rf "${TV_BUILD_DIR}"
    trap - EXIT
fi

# ------------------------------------------------------------------------------
# 5. Install Edge Python Dependencies (requirements_jetson.txt)
# ------------------------------------------------------------------------------
log "5/7 Installing headless edge dependencies from requirements_jetson.txt..."
python3 -m pip install -r "${REPO_ROOT}/requirements_jetson.txt"

# Prevent PyPI opencv-python pulled by ultralytics from shadowing JetPack's GStreamer python3-opencv
if python3 -c "import sys; sys.path = [p for p in sys.path if 'dist-packages' in p]; import cv2; assert 'GStreamer:                   YES' in cv2.getBuildInformation()" >/dev/null 2>&1; then
    if python3 -m pip show opencv-python >/dev/null 2>&1 || python3 -m pip show opencv-python-headless >/dev/null 2>&1; then
        echo "    Removing PyPI opencv-python inside venv so JetPack's GStreamer python3-opencv is used..."
        python3 -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python >/dev/null 2>&1 || true
    fi
fi

# Ensure NumPy stayed < 2.0 for JetPack 6.1 ABI compatibility
python3 -m pip install "numpy>=1.24.0,<2.0"

# Optional Ground Station Dashboard stack (for demos only — avoid running during flight)
if [[ "${WITH_DASHBOARD}" -eq 1 ]]; then
    log "Installing optional Ground Station Dashboard packages (--with-dashboard)..."
    python3 -m pip install \
        "numpy>=1.24.0,<2.0" \
        "streamlit>=1.57.0" \
        "pandas>=2.0.0" \
        "matplotlib>=3.8.0" \
        "pydeck>=0.9.0" \
        "plotly>=5.20.0" \
        "openpyxl>=3.1.0"
fi

# Guard: pip install ultralytics/dashboard can silently replace NVIDIA's JP 6.1 CUDA torch wheel
# with a PyPI torch wheel (breaking CUDA & torchvision::nms ABI). Restore JP 6.1 wheel if needed.
if ! python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    warn "Detected non-CUDA or incompatible PyTorch after pip installs; restoring NVIDIA JP 6.1 wheel..."
    python3 -m pip install --force-reinstall --no-deps --no-cache-dir "${JP61_TORCH_WHL}"
fi

# ------------------------------------------------------------------------------
# 6. Environment Verification Summary
# ------------------------------------------------------------------------------
log "6/7 Verifying Jetson Orin Nano edge stack..."
python3 - <<'PYEOF'
import importlib
import sys
from pathlib import Path

def check(label, fn):
    try:
        val = fn()
        print(f"  [OK]   {label:<24} {val}")
    except Exception as exc:
        print(f"  [FAIL] {label:<24} {exc}")

check("Python", lambda: sys.version.split()[0])
check("PyTorch + CUDA", lambda: (
    lambda t: f"{t.__version__} | cuda={t.cuda.is_available()} ({t.cuda.get_device_name(0) if t.cuda.is_available() else 'CPU'})"
)(importlib.import_module("torch")))
check("TorchVision", lambda: importlib.import_module("torchvision").__version__)
check("Ultralytics (YOLO26n)", lambda: importlib.import_module("ultralytics").__version__)
check("NumPy (<2.0)", lambda: importlib.import_module("numpy").__version__)
check("TensorRT", lambda: importlib.import_module("tensorrt").__version__)
check("ONNX / onnxslim", lambda: f"onnx={importlib.import_module('onnx').__version__}, onnxslim={importlib.import_module('onnxslim').__version__}")
check("OpenCV + GStreamer", lambda: (
    lambda cv2: f"{cv2.__version__} | GStreamer={'YES' if 'GStreamer:                   YES' in cv2.getBuildInformation() else 'NO'}"
)(importlib.import_module("cv2")))
check("Pillow", lambda: importlib.import_module("PIL").__version__)
check("pymavlink", lambda: importlib.import_module("pymavlink").__name__ + " ready")

root = Path.cwd()
for rel in ("module_a/solar_panel_model_best.pt", "module_a/solar_defect_model_best.pt",
            "module_a/solar_panel_model_best.engine", "module_a/solar_defect_model_best.engine"):
    p = root / rel
    state = f"present ({p.stat().st_size / 1e6:.1f} MB)" if p.is_file() else "not present"
    print(f"  [FILE] {rel:<40} {state}")
PYEOF

# ------------------------------------------------------------------------------
# 7. Optional TensorRT FP16 Export & Offline Bench Test
# ------------------------------------------------------------------------------
if [[ "${EXPORT_TRT}" -eq 1 ]]; then
    log "7a/7 Exporting YOLO26n weights to TensorRT FP16 .engine (takes several minutes on Orin Nano)..."
    python3 "${REPO_ROOT}/pipeline/jetson_edge_runner.py" --export-tensorrt
fi

if [[ "${RUN_BENCH}" -eq 1 ]]; then
    log "7b/7 Running offline bench verification (no camera / no drone required)..."

    echo "  -> Running Module B pure-stdlib selftest + ARM CPU benchmark..."
    python3 "${REPO_ROOT}/module_b/module_b_edge.py" selftest --bench

    echo "  -> Running jetson_edge_runner.py headless inference smoke test..."
    BENCH_OUT="${REPO_ROOT}/outputs/jetson_bench_test"
    SAMPLE_DIR="${REPO_ROOT}/outputs/datasets/public_web_solar/raw_images"
    TMP_IMG_DIR=""

    if [[ -d "${SAMPLE_DIR}" ]] && [[ -n "$(ls -A "${SAMPLE_DIR}"/*.jpg 2>/dev/null || true)" ]]; then
        IMG_SRC="${SAMPLE_DIR}"
    else
        TMP_IMG_DIR="$(mktemp -d)"
        python3 - "${TMP_IMG_DIR}" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
import cv2
out = Path(sys.argv[1])
img = np.full((720, 1280, 3), 120, dtype=np.uint8)
cv2.imwrite(str(out / "bench_0001.jpg"), img)
cv2.imwrite(str(out / "bench_0002.jpg"), img)
PYEOF
        IMG_SRC="${TMP_IMG_DIR}"
    fi

    python3 "${REPO_ROOT}/pipeline/jetson_edge_runner.py" \
        --mission "${REPO_ROOT}/outputs/mission.json" \
        --telemetry "${REPO_ROOT}/module_c/data/2_drone_telemetry_per_frame.csv" \
        --images-dir "${IMG_SRC}" \
        --max-frames 5 \
        --out "${BENCH_OUT}"

    if [[ -n "${TMP_IMG_DIR}" ]]; then
        rm -rf "${TMP_IMG_DIR}"
    fi
    echo "  -> Bench test outputs written to: ${BENCH_OUT}"
fi

log "Setup complete!"
echo "Activate environment anytime with:"
echo "  source ${VENV_DIR}/bin/activate"
if [[ "${EXPORT_TRT}" -eq 0 ]]; then
    echo "Next: export TensorRT FP16 engines on this Jetson:"
    echo "  python3 pipeline/jetson_edge_runner.py --export-tensorrt"
fi
if [[ "${WITH_DASHBOARD}" -eq 1 ]]; then
    echo "To launch the Ground Station Dashboard for local demos:"
    echo "  source ${VENV_DIR}/bin/activate && ./start_dashboard.sh"
fi
