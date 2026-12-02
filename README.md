# sim2real — Unitree G1-D (Dex1) | T.A.R.S.-Med

Stack **Sim2Real** complète pour l'humanoïde sur roues **Unitree G1-D** équipé des pinces parallèles **Dex1**, du **plateau chirurgical 9 cases** fixé au niveau des hanches (`cases_plateau9.json`), de **5 caméras simulées**, d'un **LiDAR 360° simulé**, du tracker vision équipe [`ESME-ADOPT-AI-HACKATHON/visual-recognition`](https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition) (`tracking.py`), de la **préhension physique en temps réel**, et du pilotage matériel via **RJ45 (`unitree_sdk2py` / CycloneDDS)**, **ROS 2 Humble** ou **MATLAB/Simulink**.

![Cockpit capteurs temps réel G1-D](docs/g1_d_live_sensors.png)

![Séquence préhension physique Dex1 #7](docs/g1_d_grasp_sequence.png)

---

## Architecture capteurs & fusion Vision + LiDAR

| Capteur | Emplacement physique (MJCF / URDF) | Rôle principal |
|---|---|---|
| **Stéréo torse** (`torso_stereo_left` / `torso_stereo_right`, baseline `55 mm`) | `Body_Depth_Camera_Link` sur `torso_link` (`z ≈ 1.40 m`) | Vision du plateau 9 cases (`tracking.py` ou `HSV`), triangulation `StereoSGBM`, carte de profondeur et détection 3D |
| **Caméras poignets** (`left_wrist_cam`, `right_wrist_cam`) | `left_wrist_yaw_link` / `right_wrist_yaw_link` | Asservissement visuel rapproché (`10..25 cm`) pour centrer les mors **Dex1** |
| **Caméra / Depth AGV** (`agv_depth_cam`) | `Agv_depth_Camera_Link` sur `AGV_link` | Proximité basse frontale devant le châssis roulant |
| **LiDAR 360°** (`Lidar_Link`, lancers de rayons multi-anneaux `mj_multiRay`) | `AGV_link` (`[0.1871, -0.0161, 0.1009] m`, soit `z ≈ 0.215 m`) | Détection d'obstacles et navigation/docking (`0.3..3.2 m`) autour de la base |

> **Pourquoi combiner Vision (RGB-D / Stéréo) et LiDAR ainsi ?**  
> Sur le **G1-D**, le LiDAR `Lidar_Link` est monté tout en bas sur `AGV_link` (`~21.5 cm` du sol), **sous** le plateau chirurgical (`z ≈ 0.79 m`) : le plateau occulte les petits instruments (`25..60 mm`) depuis le bas.  
> - **Navigation & évitement (table, chariot, salle)** : **LiDAR 360° (`Lidar_Link`) + `agv_depth_cam`**.  
> - **Reconnaissance & préhension plateau 9 cases** : **Vision RGB (`visual-recognition/tracking.py` : GrabCut + ORB + CamShift HSV contrastif + axe principal + YOLO-seg si poids présents) + profondeur stéréo/RGB-D (`torso_stereo_*`) + caméra poignet (`*_wrist_cam`) + priors géométriques `cases_plateau9.json`**.

---

## Structure du dépôt

- [`config/cases_plateau9.json`](config/cases_plateau9.json) : géométrie, positions et couleurs des 9 compartiments et instruments (`plateau_dans_torse = [0.20, 0.0, -0.13] m`).
- [`g1_d_description/`](g1_d_description/) : package ROS 2 Humble (`urdf/g1_d_with_dex1_1.urdf`, 71 maillages `.STL`, `launch/display_g1_d.launch.py`).
- [`mujoco/`](mujoco/) :
  - `unitree_G1_D.xml` : modèle MuJoCo complet du G1-D (roues, mât télescopique `4 DDL`, torse `2 DDL`, 2 bras `7 DDL`, 2 pinces **Dex1** `0..0.041 m`, 5 caméras).
  - `unitree_G1_D_plateau.xml` : robot + plateau chirurgical 9 cases et 9 instruments dynamiques (`freejoint`).
  - `unitree_G1_D_lab.xml` : scène complète salle d'opération (table, chariot médical, colonne, cloisons) pour LiDAR 360° et heatmaps.
  - `build_plateau9_scene.py` : régénère `unitree_G1_D_plateau.xml` depuis `config/cases_plateau9.json`.
  - `build_lab_scene.py` : génère `unitree_G1_D_lab.xml` depuis `unitree_G1_D_plateau.xml`.
  - `visual_recognition_adapter.py` : pont direct vers [`ESME-ADOPT-AI-HACKATHON/visual-recognition`](https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition) (`tracking.py` : `grabcut_mask` + `make_reference` ORB/HSV + `Tracked.update` + option YOLO26-seg).
  - `test_g1_d_live_sensors.py` : cockpit temps réel 6 vues (3D, Stéréo Torse annotée par `tracking.py` ou `HSV`, Heatmap Profondeur/StereoSGBM, Poignets G/D, Radar LiDAR 360°), téléopération clavier (`Z/Q/S/D`), **préhension physique par IK + gravité compensée**, enregistrement `.mp4` (`--demo-grasp`, `--snapshot`, `--vision auto|team|hsv`).
  - `test_g1_d_vision.py` : calibration et benchmark `StereoSGBM` + détection OpenCV 9/9 (`--vue` pour viewer 3D MuJoCo).
  - `test_g1_d_arms.py` : séquences de mouvements bras/poignet sécurisées en MuJoCo (`--mode sim`), sonde lecture seule **RJ45** (`--mode probe`), et commande réelle **RJ45** (`--mode real`, `rt/arm_sdk` ou `rt/lowcmd`).
  - `sim_g1_d.py` : simulation de base AGV + mât + torse + bras + télémétrie.
- [`ros2_msgs/unitree_hg/`](ros2_msgs/unitree_hg/) : définitions DDS / ROS 2 `unitree_hg` (`LowCmd`, `LowState`, `MotorCmd`, `MotorState`, `HandCmd`, `HandState`, `IMUState`, `BmsCmd`, `BmsState`, `MainBoardState`, `PressSensorState`).
- [`simulink/resources/`](simulink/resources/) : modèle MATLAB/Simulink (`Sim2Real files/Sim2Real_Unitree_G1D.slx`, `build_g1d_model.m`, `launcher_g1d.m`, `sim2real_g1d_config.m`) et assets MuJoCo associés.
- [`scripts/setup_sim2real.sh`](scripts/setup_sim2real.sh) : installation automatique Python / MuJoCo / OpenCV / CycloneDDS / `unitree_sdk2py`.

---

## Démarrage rapide

### 1. Installation des dépendances (Linux / Ubuntu 22.04, Python 3.10+)

```bash
chmod +x scripts/setup_sim2real.sh
./scripts/setup_sim2real.sh

# Optionnel mais recommandé pour utiliser directement l'algo vision de l'équipe :
git clone git@github.com:ESME-ADOPT-AI-HACKATHON/visual-recognition.git ../visual-recognition
```

> Sous Fedora + Wayland ou conteneur Distrobox/Docker avec X11, lancer les scripts graphiques avec `env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11`.

### 2. Cockpit temps réel & préhension physique en MuJoCo

```bash
# Cockpit interactif temps réel + panneau Feedback Temps Réel (auto-détecte ../visual-recognition + .pt si présent) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --vision team --yolo

# Sans PyTorch/YOLO (OpenCV tracking.py uniquement : GrabCut + ORB + CamShift) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_live_sensors.py --vision team --no-yolo
```

Le panneau droit **FEEDBACK TEMPS REEL** affiche en direct dans la fenêtre et dans les vidéos `.mp4` :
- **Algo actif + YOLO26** (classes détectées sur GPU/CPU) et **FPS** réel ;
- **Action en cours** (`SAISIE #7 -> ...`), état/course des mors **Dex1** (`OPEN`/`HOLD`), hauteur levée `dZ`, distances poignets et obstacle **LiDAR 360°** ;
- **Tableau `#1..#9`** par instrument : source (`ORB`, `forme`, `?`, `perdu`), angle estimé (`deg`), et coordonnées 3D temps réel `(X, Y, Z)` dans `torso_link` (`cm`).

**Raccourcis clavier et boutons du cockpit :**
- **`Z / S / Q / D`** (ou flèches) : avancer / reculer / pivoter l'AGV (`Space` = stop)
- **`R / F`** : monter / descendre le vérin du mât télescopique
- **`G`** : ouvrir / fermer les deux pinces **Dex1**
- **`M`** : basculer la heatmap torse entre **Depth Map** exacte et **Stereo SGBM** (disparité temps réel gauche/droite)
- **`B`** : basculer en direct la vision du plateau entre **Team `tracking.py` (GrabCut+ORB+CamShift)** et **HSV Mask**
- **`P` / `T` / `O`** : lancer une **préhension physique complète** (approche → descente → fermeture Dex1 → levage `+20 cm` → repose) :
  - **`P`** : case **`#7` (`pince_stylo`, bras droit)**
  - **`T`** : case **`#5` (`pans_thor`, bras droit)**
  - **`O`** : case **`#8` (`rouleau`, bras gauche)**
- **`V`** : démarrer / arrêter l'enregistrement vidéo `.mp4` (`mujoco/g1_d_grasp_demo.mp4` par défaut)
- **`1 / 2 / 3 / 4`** : postures préréglées des bras · **`X`** : Reset · **`Esc`** : Quitter

**Génération automatique d'une vidéo MP4 de préhension (mode headless/scripté) :**

```bash
# Bras droit sur case #7 (pince_stylo) piloté par YOLO26 + tracking.py -> mujoco/g1_d_grasp_demo.mp4 :
.venv/bin/python mujoco/test_g1_d_live_sensors.py --demo-grasp --case 7 --vision team --yolo --mp4 mujoco/g1_d_grasp_demo.mp4

# Bras gauche sur case #8 (rouleau) -> mujoco/g1_d_grasp_left_demo.mp4 :
.venv/bin/python mujoco/test_g1_d_live_sensors.py --demo-grasp --case 8 --vision team --yolo --mp4 mujoco/g1_d_grasp_left_demo.mp4

# Snapshot unique (mujoco/g1_d_live_sensors.png) :
.venv/bin/python mujoco/test_g1_d_live_sensors.py --snapshot --vision auto --yolo
```

### 3. Tests vision stéréo & mouvements bras en MuJoCo

```bash
# Test vision stéréo + caméras poignets sur le plateau 9 cases :
python3 mujoco/test_g1_d_vision.py

# Viewer 3D natif MuJoCo sur le plateau et les bras :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_vision.py --vue

# Séquences bras (baisser, cercle poignet, levé au-dessus de la tête, boucle) en MuJoCo :
python3 mujoco/test_g1_d_arms.py --mode sim --arm right --motion all
```

### 4. Pilotage matériel sur le vrai Unitree G1-D via RJ45 (`unitree_sdk2py`)

Configurer l'interface Ethernet (exemple `enp2s0`) en IP statique sur le sous-réseau Unitree `192.168.123.x/24` :

```bash
nmcli con add type ethernet ifname enp2s0 con-name unitree-g1d ipv4.method manual ipv4.addresses 192.168.123.99/24
nmcli con up unitree-g1d

# 1) Sonde lecture seule (vérification rt/lowstate, températures, positions) :
python3 mujoco/test_g1_d_arms.py --mode probe --iface enp2s0

# 2) Premiers mouvements sûrs (rampe douce + bridage vitesse sur rt/arm_sdk) :
python3 mujoco/test_g1_d_arms.py --mode real --iface enp2s0 --channel arm_sdk --arm right --motion lower
```

### 5. ROS 2 Humble (`g1_d_description` + `unitree_hg`)

```bash
# Copier ou lier g1_d_description/ et ros2_msgs/unitree_hg/ dans ~/ros2_ws/src/
colcon build --symlink-install
source install/setup.bash
ros2 launch g1_d_description display_g1_d.launch.py
```

### 6. Branchement des modules équipe (`visual-recognition` & reco vocale)

- **Vision (`ESME-ADOPT-AI-HACKATHON/visual-recognition`)** : déjà branché via [`visual_recognition_adapter.py`](mujoco/visual_recognition_adapter.py) (`tracking.grabcut_mask`, `make_reference`, `Tracked.update` + option `--yolo` si `ultralytics`/`torch`/`models/yolo26n-seg.pt` sont installés). En ajoutant des poids YOLO-seg ré-entraînés sur les 9 instruments médicaux et en projetant les masques sur la profondeur stéréo `Body_Depth_Camera_Link`, l'occlusion pendant la fermeture Dex1 et les objets blancs sans teinte (`2:gaz`, `3:gants`) sont gérés directement en 3D.
- **Reconnaissance vocale** : convertir le nom de l'instrument reconnu en identifiant `case_id ∈ {1..9}` et déclencher `G1DLiveSensors.start_grasp_demo(state, case_id)`.
