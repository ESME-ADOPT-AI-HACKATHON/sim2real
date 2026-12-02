#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK_DIR="${UNITREE_SDK2_PY_DIR:-$HOME/unitree_sdk2_python}"

echo "[1/3] Installing Python simulation, vision, and DDS dependencies..."
python3 -m pip install --user --upgrade mujoco numpy scipy matplotlib opencv-python pyzmq cyclonedds==0.10.2

if [ ! -d "$SDK_DIR" ]; then
    echo "[2/3] Cloning unitree_sdk2_python to $SDK_DIR..."
    git clone --depth 1 https://github.com/unitreerobotics/unitree_sdk2_python.git "$SDK_DIR"
fi

SITE_DIR="$(python3 -m site --user-site)"
mkdir -p "$SITE_DIR"
echo "$SDK_DIR" > "$SITE_DIR/unitree_sdk2py.pth"

echo "[3/3] Rebuilding MuJoCo plateau-9 scene and running offline checks..."
python3 "$REPO_DIR/mujoco/build_plateau9_scene.py"
python3 "$REPO_DIR/mujoco/sim_g1_d.py"
python3 "$REPO_DIR/mujoco/test_g1_d_arms.py" --mode sim --arm right --motion all

echo "Setup complete. For real robot RJ45 control, configure Ethernet static IP 192.168.123.99/24."
