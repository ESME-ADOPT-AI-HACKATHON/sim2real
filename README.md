# T.A.R.S.-Med — Unitree G1-D (Dex1) Sim2Real & Vision Stack

Installation complète **Sim2Real** pour le robot humanoïde sur roues **Unitree G1-D** équipé des pinces parallèles **Dex1**, du plateau chirurgical **9 cases** monté au niveau des hanches, des **5 caméras simulées** (stéréo torse + deux poignets + AGV) et du pilotage matériel via **RJ45 (`unitree_sdk2py` / CycloneDDS)** ou **MATLAB/Simulink**.

---

## Contenu du dépôt

- [`g1_d_description/`](g1_d_description/) : package ROS 2 Humble (`g1_d_with_dex1_1.urdf`, 71 maillages `.STL`, launch RViz2 `display_g1_d.launch.py`).
- [`mujoco/`](mujoco/) :
  - `unitree_G1_D.xml` : modèle MuJoCo complet du G1-D (roues, vérin télescopique, torse 2 DDL, 2 bras 7 DDL, 2 pinces Dex1 `0..0.041 m`, 5 caméras `torso_stereo_left`, `torso_stereo_right`, `left_wrist_cam`, `right_wrist_cam`, `agv_depth_cam`).
  - `unitree_G1_D_plateau.xml` : scène complète avec le plateau chirurgical 9 cases (`cases_plateau9.json`) fixé sur `torso_link` à `[0.20, 0.0, -0.13]` m et les 9 instruments manipulables.
  - `unitree_G1_D_lab.xml` : scène salle d'opération (table opératoire, chariot, colonne, cloisons) pour tester le LiDAR 360° et les heatmaps de proximité.
  - `build_plateau9_scene.py` : régénère `unitree_G1_D_plateau.xml` depuis `config/cases_plateau9.json`.
  - `build_lab_scene.py` : génère `unitree_G1_D_lab.xml` depuis `unitree_G1_D_plateau.xml`.
  - `sim_g1_d.py` : simulation interactive MuJoCo (AGV + mât + torse + bras + Dex1 + télémétrie PNG).
  - `test_g1_d_arms.py` : tests sûrs en simulation MuJoCo (`--mode sim`), sonde lecture seule RJ45 (`--mode probe`), et exécution réelle RJ45 (`--mode real`, `rt/arm_sdk` ou `rt/lowcmd`).
  - `test_g1_d_vision.py` : rendu multi-caméras (`torso_stereo_left/right`, `left/right_wrist_cam`), carte de profondeur, triangulation `StereoSGBM` et détection OpenCV des 9 instruments.
  - `test_g1_d_live_sensors.py` : cockpit interactif temps réel (vue 3D + stéréo 9 cases + caméras poignets + heatmap proximité stéréo/depth + heatmap radar LiDAR 360° avec pilotage clavier `Z/Q/S/D`).
- [`config/cases_plateau9.json`](config/cases_plateau9.json) : géométrie exacte et dimensions des 9 compartiments/instruments.
- [`ros2_msgs/unitree_hg/`](ros2_msgs/unitree_hg/) : définitions de messages ROS 2 / DDS `unitree_hg` (`LowCmd`, `LowState`, `MotorCmd`, `MotorState`, `HandCmd`, etc.).
- [`simulink/`](simulink/) : modèle Simulink Sim2Real (`Sim2Real_Unitree_G1D.slx`, `build_g1d_model.m`, `launcher_g1d.m`, `sim2real_g1d_config.m`).
- [`scripts/setup_sim2real.sh`](scripts/setup_sim2real.sh) : script d'installation Python/MuJoCo/`unitree_sdk2py`.

---

## Démarrage rapide

### 1. Installation des dépendances Python (Linux x86_64 / Ubuntu 22.04 ou Python 3.10+)

```bash
chmod +x scripts/setup_sim2real.sh
./scripts/setup_sim2real.sh
```

### 2. Tester en simulation MuJoCo (vision + plateau 9 cases + bras)

```bash
# Cockpit interactif temps reel (caméras + heatmap stéréo + radar LiDAR 360° + Z/Q/S/D) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_live_sensors.py

# Vision stéréo torse + caméras poignets sur le plateau 9 cases :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_vision.py

# Visualisation 3D interactive du plateau et des bras :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_vision.py --vue

# Test des 4 mouvements bras/poignet en MuJoCo (sans auto-collision) :
python3 mujoco/test_g1_d_arms.py --mode sim --arm right --motion all
```

### 3. Tester sur le vrai G1-D via câble RJ45

Configurer l'interface Ethernet (exemple `enp2s0`) en IP statique sur le sous-réseau Unitree `192.168.123.x/24` (Orin NX `192.168.123.164`, PC locomotion `192.168.123.161`) :

```bash
nmcli con add type ethernet ifname enp2s0 con-name unitree-g1d ipv4.method manual ipv4.addresses 192.168.123.99/24
nmcli con up unitree-g1d

# 1) Sonde lecture seule (rt/lowstate) :
python3 mujoco/test_g1_d_arms.py --mode probe --iface enp2s0

# 2) Premiers mouvements sûrs (rt/arm_sdk avec rampe et bridage vitesse) :
python3 mujoco/test_g1_d_arms.py --mode real --iface enp2s0 --channel arm_sdk --arm right --motion lower
```

### 4. Utilisation avec ROS 2 Humble

Copier ou lier `g1_d_description/` et `ros2_msgs/unitree_hg/` dans le `src/` d'un workspace ROS 2 Humble puis compiler :

```bash
colcon build --symlink-install
source install/setup.bash
ros2 launch g1_d_description display_g1_d.launch.py
```
