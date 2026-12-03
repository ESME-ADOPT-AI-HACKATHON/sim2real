#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${UNITREE_SDK2_PY_DIR:-$HOME/unitree_sdk2_python}"
VENV_DIR="$REPO_DIR/.venv"

echo "[1/4] Creating Python 3.10 virtual environment with CycloneDDS + YOLO26 + MuJoCo..."
if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV_DIR" --python 3.10
    uv pip install --python "$VENV_DIR/bin/python" --index-strategy unsafe-best-match \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
        cyclonedds==0.10.2 mujoco opencv-python scipy matplotlib pyzmq zstandard vosk \
        torch==2.14.1 torchvision==0.29.2 ultralytics==8.4.225
    PY_BIN="$VENV_DIR/bin/python"
else
    python3 -m pip install --user --upgrade mujoco numpy scipy matplotlib opencv-python pyzmq zstandard vosk cyclonedds==0.10.2
    PY_BIN="python3"
fi

if [ ! -d "$SDK_DIR" ]; then
    echo "[2/4] Cloning unitree_sdk2_python to $SDK_DIR..."
    git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git "$SDK_DIR"
fi

SITE_DIR="$("$PY_BIN" -c "import site; print(site.getsitepackages()[0] if hasattr(site, 'getsitepackages') and site.getsitepackages() else site.getusersitepackages())")"
mkdir -p "$SITE_DIR"
echo "$SDK_DIR" > "$SITE_DIR/unitree_sdk2py.pth"

echo "[3/4] Rebuilding MuJoCo plateau-9 + surgical lab scenes and running arm checks..."
"$PY_BIN" "$REPO_DIR/mujoco/build_plateau9_scene.py"
"$PY_BIN" "$REPO_DIR/mujoco/build_lab_scene.py"
"$PY_BIN" "$REPO_DIR/mujoco/sim_g1_d.py"
"$PY_BIN" "$REPO_DIR/mujoco/test_g1_d_arms.py" --mode sim --arm right --motion all

echo "[4/4] Setup complete."
echo " - Clone https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition alongside sim2real (../visual-recognition)"
echo " - Launch cockpit: env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --iface lo --yolo"
