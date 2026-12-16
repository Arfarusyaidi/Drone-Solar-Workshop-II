---
name: jetson-orin-nano-jp61
description: >-
  Runbook and troubleshooting guide for deploying, updating, or debugging Drone-Solar-Workshop-II
  on an NVIDIA Jetson Orin Nano 8GB Dev Kit running JetPack 6.1 (L4T R36.4, CUDA 12.6,
  TensorRT 10.3, Python 3.10). Use whenever installing Python packages on the Jetson,
  exporting YOLO26n TensorRT engines, or fixing PyTorch/TorchVision/NumPy/OpenCV/Streamlit
  compatibility issues on JetPack 6.1.
---

# Jetson Orin Nano 8GB (JetPack 6.1) — Deployment & Troubleshooting Skill

## Golden Rules for JetPack 6.1 (Python 3.10, CUDA 12.6, TRT 10.3)

1. **Always use `.venv --system-site-packages`** so JetPack's `tensorrt` (`10.3.0`) and system `python3-opencv` remain visible.
2. **Never let `pip` overwrite NVIDIA's PyTorch wheel:** After any `pip install` involving `ultralytics` or ML packages, verify `torch.cuda.is_available() == True`. If `pip` replaced `torch` with a PyPI wheel (causing `CUDA: False` or `RuntimeError: operator torchvision::nms does not exist`), restore NVIDIA's JP 6.1 wheel without touching compiled `torchvision 0.20.0`:
   ```bash
   pip install --force-reinstall --no-deps --no-cache-dir \
     https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
   ```
3. **Always pin `numpy>=1.24.0,<2.0`** in every `pip install` command (especially when installing `pandas`, `matplotlib`, or `streamlit`), because NVIDIA's JetPack 6.1 PyTorch 2.5 wheel is compiled against NumPy 1.x.
4. **YOLO26n requires `ultralytics>=8.4.0`** (verified with `8.4.211`), plus `onnx>=1.16.0` and `onnxslim>=0.1.31` for `--export-tensorrt`.
5. **Preserve GStreamer OpenCV:** After installing `ultralytics`, run `pip uninstall -y opencv-python opencv-python-headless` if JetPack's GStreamer `python3-opencv` is needed for CSI cameras (`nvarguscamerasrc`).
6. **Streamlit on Python 3.10:** JetPack 6.1 caps Streamlit at `1.65.0`, which lacks `st.grid()`. Keep the `hasattr(st, "grid")` fallback in `dashboard/dashboard.py` intact.
7. **Shell script permissions:** Always ensure `.sh` scripts have Unix LF (`\n`) line endings and Git executable mode (`100755` via `git update-index --chmod=+x`).

## Standard Verification Command

Run inside `.venv` on the Jetson to confirm the entire stack:
```bash
python3 -c "import torch, torchvision, ultralytics, tensorrt, onnx, onnxslim, cv2; \
assert torch.cuda.is_available(), 'CUDA unavailable'; \
print('CUDA:', torch.cuda.is_available(), '| Torch:', torch.__version__, '| TV:', torchvision.__version__); \
print('Ultralytics:', ultralytics.__version__, '| TRT:', tensorrt.__version__, '| ONNX:', onnx.__version__); \
print('OpenCV:', cv2.__version__, '| GStreamer:', 'GStreamer:                   YES' in cv2.getBuildInformation())"
```

## Reference Files
- Automated setup script: `scripts/setup_jetson_orin_nano.sh`
- Full checklist & troubleshooting table: `docs/JETSON_ORIN_NANO_SETUP.md`
- Headless edge runner: `pipeline/jetson_edge_runner.py`
