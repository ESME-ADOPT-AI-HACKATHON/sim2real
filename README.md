# sim2real — Unitree G1-D (Dex1) | T.A.R.S.-Med

Stack **Sim2Real** complète pour l'humanoïde sur roues **Unitree G1-D** équipé des pinces parallèles **Dex1**, du **plateau chirurgical 9 cases** fixé au niveau des hanches (`cases_plateau9.json`), de **5 caméras simulées**, d'un **LiDAR 360° simulé**, du pipeline vision de l'équipe [`ESME-ADOPT-AI-HACKATHON/visual-recognition`](https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition) (`YOLO26n-seg` + `tracking.py`), du bus temps réel **CycloneDDS (`unitree_sdk2py` / `unitree_hg`)** natif dans MuJoCo, de la **préhension physique**, et du pilotage matériel via **RJ45**, **ROS 2 Humble** ou **MATLAB/Simulink**.

![Cockpit capteurs temps réel G1-D](docs/g1_d_live_sensors.png)

![Séquence préhension physique Dex1 #7](docs/g1_d_grasp_sequence.png)

---

## Architecture capteurs, Vision & CycloneDDS

| Capteur | Emplacement physique (MJCF / URDF) | Rôle principal |
|---|---|---|
| **Stéréo torse** (`torso_stereo_left` / `torso_stereo_right`, baseline `55 mm`) | `Body_Depth_Camera_Link` sur `torso_link` (`z ≈ 1.40 m`) | Vision du plateau 9 cases via `visual-recognition` (`YOLO26 + tracking.py`), triangulation `StereoSGBM`, carte de profondeur 3D |
| **Caméras poignets** (`left_wrist_cam`, `right_wrist_cam`) | `left_wrist_yaw_link` / `right_wrist_yaw_link` | Asservissement visuel rapproché (`10..25 cm`) pour centrer les mors **Dex1** |
| **Caméra / Depth AGV** (`agv_depth_cam`) | `Agv_depth_Camera_Link` sur `AGV_link` | Proximité basse frontale devant le châssis roulant |
| **LiDAR 360°** (`Lidar_Link`, lancers de rayons multi-anneaux `mj_multiRay`) | `AGV_link` (`[0.1871, -0.0161, 0.1009] m`, soit `z ≈ 0.215 m`) | Détection d'obstacles et navigation/docking (`0.3..3.2 m`) autour de la base |

> **Pourquoi combiner Vision (RGB-D / Stéréo) et LiDAR ainsi ?**  
> Sur le **G1-D**, le LiDAR `Lidar_Link` est monté tout en bas sur `AGV_link` (`~21.5 cm` du sol), **sous** le plateau chirurgical (`z ≈ 0.79 m`) : le plateau occulte les petits instruments (`25..60 mm`) depuis le bas.  
> - **Navigation & évitement (table, chariot, salle)** : **LiDAR 360° (`Lidar_Link`) + `agv_depth_cam`**.  
> - **Reconnaissance & préhension plateau 9 cases** : **Vision équipe [`visual-recognition`](https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition) (`YOLO26n-seg` + `tracking.py` : GrabCut + ORB + CamShift + axe principal) initialisée depuis `cases_plateau9.json` + profondeur stéréo (`torso_stereo_*`) + caméra poignet (`*_wrist_cam`)**.

### Bus temps réel **CycloneDDS** intégré à la simulation (`mujoco/dds_bridge.py`)

- **Deux modes CycloneDDS** :
  - **Mode `SIM2SIM` (par défaut)** : MuJoCo publie `rt/lowstate`, `rt/dex1/{left,right}/state` et `rt/tars/vision_detections` et écoute `rt/arm_sdk`, `rt/lowcmd`, `rt/dex1/*/cmd` et `rt/tars/grasp_cmd` (ex. `test_g1_d_arms.py --mode real --iface lo`).
  - **Mode `--mirror-real` (`Sim -> Real` sur G1-D réel via RJ45)** : MuJoCo **n'émet jamais sur `rt/lowstate`**. Il **écoute** le vrai robot (`rt/lowstate`, `rt/dex1/{left,right}/state`, IMU R/P/Y, défauts moteurs et nuages LiDAR **`PointCloud2_`** sur `rt/utlidar/cloud`, `rt/utlidar/cloud_deskewed`, `rt/livox/lidar`) et, **uniquement une fois armé (`ARM REAL (K)`)**, envoie les mouvements simulés en **`rt/arm_sdk` (`LowCmd_` + `CRC`)** et **`rt/dex1/{left,right}/cmd` (`HandCmd_`)** avec rampe douce (`weight 0 -> 1`), limitation de vitesse (`0.70 rad/s` bras / `1.60 rad/s` poignet) et désarmement automatique en cas de perte d'état (`>0.45 s`).
  - **Caméras réelles tête + poignets (`--teleimager-host` / `--real-cam` / `--real-wrist-l` / `--real-wrist-r`)** : support natif du serveur vidéo Unitree [`teleimager`](https://github.com/unitreerobotics/teleimager) via ZeroMQ (`60000` config + `55555..55557` JPEG + `56001..56003` depth `zstd`, découpage stéréo binoculaire automatique pour `StereoSGBM`), ainsi que des webcams/RealSense/RTSP locales (`cv2.VideoCapture` / `pyrealsense2`), avec repli automatique sur MuJoCo.

---

## Structure du dépôt

- [`config/cases_plateau9.json`](config/cases_plateau9.json) : géométrie exacte et coordonnées des 9 cases et instruments (`plateau_dans_torse = [0.20, 0.0, -0.13] m`).
- [`g1_d_description/`](g1_d_description/) : package ROS 2 Humble (`urdf/g1_d_with_dex1_1.urdf`, 71 maillages `.STL`, `launch/display_g1_d.launch.py`).
- [`mujoco/`](mujoco/) :
  - `unitree_G1_D.xml` : modèle MuJoCo complet du G1-D (roues, mât télescopique `4 DDL`, torse `2 DDL`, 2 bras `7 DDL`, 2 pinces **Dex1** `0..0.041 m`, 5 caméras).
  - `unitree_G1_D_plateau.xml` : robot + plateau chirurgical 9 cases et 9 instruments dynamiques (`freejoint`).
  - `unitree_G1_D_lab.xml` : scène complète salle d'opération (table, chariot médical, colonne, cloisons) pour LiDAR 360° et heatmaps.
  - `build_plateau9_scene.py` : régénère `unitree_G1_D_plateau.xml` depuis `config/cases_plateau9.json`.
  - `build_lab_scene.py` : génère `unitree_G1_D_lab.xml` depuis `unitree_G1_D_plateau.xml`.
  - `dds_bridge.py` : pont **CycloneDDS** (`unitree_hg` + topics vision/saisie/audio T.A.R.S.) entre MuJoCo et tout nœud externe.
  - `teleimager_bridge.py` : client **ZeroMQ** compatible Unitree [`teleimager`](https://github.com/unitreerobotics/teleimager) (`head_camera`, `left_wrist_camera`, `right_wrist_camera`, stéréo binoculaire + depth `zstd`).
  - `voice_bridge.py` : passerelle vocale offline **Vosk FR** + UDP Multicast G1 (`239.168.123.161:5555`) + `rt/audio_msg` + retour TTS/LED `AudioClient`.
  - `visual_recognition_adapter.py` : pont direct vers [`ESME-ADOPT-AI-HACKATHON/visual-recognition`](https://github.com/ESME-ADOPT-AI-HACKATHON/visual-recognition) (`tracking.py` + `YOLO26n-seg`).
  - `test_g1_d_live_sensors.py` : cockpit temps réel (6 flux live + panneau **Feedback Temps Réel** + **CycloneDDS** + **préhension physique IK** + enregistrement `.mp4`).
  - `test_g1_d_vision.py` : calibration et benchmark `StereoSGBM` + caméras poignets (`--vue` pour viewer 3D MuJoCo).
  - `test_g1_d_arms.py` : séquences bras/poignet sécurisées en MuJoCo (`--mode sim`), sonde **RJ45/DDS** (`--mode probe`), et commande CycloneDDS (`--mode real --iface lo` sur la simu ou `--iface enp2s0` sur le vrai robot).
  - `sim_g1_d.py` : simulation de base AGV + mât + torse + bras + télémétrie.
- [`ros2_msgs/unitree_hg/`](ros2_msgs/unitree_hg/) : définitions DDS / ROS 2 `unitree_hg`.
- [`simulink/resources/`](simulink/resources/) : modèle MATLAB/Simulink (`Sim2Real files/Sim2Real_Unitree_G1D.slx`, `build_g1d_model.m`, `launcher_g1d.m`, `sim2real_g1d_config.m`) et assets MuJoCo associés.
- [`scripts/setup_sim2real.sh`](scripts/setup_sim2real.sh) : installation automatique Python / MuJoCo / OpenCV / CycloneDDS / `unitree_sdk2py`.

---

## Démarrage rapide

### 1. Installation des dépendances (Python 3.10 recommandé pour `cyclonedds==0.10.2` & `unitree_sdk2py`)

```bash
chmod +x scripts/setup_sim2real.sh
./scripts/setup_sim2real.sh

# Cloner l'algo vision de l'équipe à côté du dépôt :
git clone git@github.com:ESME-ADOPT-AI-HACKATHON/visual-recognition.git ../visual-recognition
```

> Sous Fedora + Wayland ou conteneur Distrobox/Docker avec X11, lancer les scripts graphiques avec `env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11`.

### 2. Cockpit temps réel (`visual-recognition` + CycloneDDS + préhension physique)

```bash
# Cockpit interactif temps réel + YOLO26 + tracking.py + CycloneDDS loopback (iface lo) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --iface lo --yolo

# Pour communiquer via CycloneDDS directement sur une interface réseau (ex. RJ45 enp2s0) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --iface enp2s0 --domain 0 --yolo
```

**Test Sim2Sim CycloneDDS en 2 terminaux (même protocole qu'avec le vrai robot) :**
```bash
# Terminal 1 — Lancer le jumeau numérique MuJoCo avec serveur CycloneDDS actif :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --iface lo

# Terminal 2 — Lire rt/lowstate ou commander le bras simulé via rt/arm_sdk :
.venv/bin/python mujoco/test_g1_d_arms.py --mode probe --iface lo
.venv/bin/python mujoco/test_g1_d_arms.py --mode real --iface lo --channel arm_sdk --arm right --motion lower --yes
```

Le panneau droit **FEEDBACK TEMPS REEL** affiche en direct dans la fenêtre et dans les vidéos `.mp4` :
- **Vision équipe (`tracking.py` + `YOLO26`)** et **FPS** réel ;
- **CycloneDDS** (`iface`, `domain`, compteurs `TX` / `RX`, indicateur `[EXT arm_sdk]` en Sim2Sim ou `REAL ARMED/DISARMED`, `Real Elb`, `IMU R/P/Y`, `Real Dex1` en `--mirror-real`) ;
- **Action en cours** (`SAISIE #7 -> ...`), état/course des mors **Dex1** (`OPEN`/`HOLD`), hauteur levée `dZ`, distances poignets et obstacle **LiDAR 360°** (`sim_ray` ou **`LiDAR REAL`** sur `PointCloud2_`) ;
- **Tableau `#1..#9`** par instrument : source (`ORB`, `forme`, `?`, `perdu`), angle estimé (`deg`), et coordonnées 3D temps réel `(X, Y, Z)` dans `torso_link` (`cm`).

**Raccourcis clavier et boutons du cockpit :**
- **`Z / S / Q / D`** (ou flèches) : avancer / reculer / pivoter l'AGV (`Space` = stop)
- **`R / F`** : monter / descendre le vérin du mât télescopique
- **`G`** : ouvrir / fermer les deux pinces **Dex1**
- **`K`** : armer / désarmer la transmission réelle (`rt/arm_sdk` + `rt/dex1/*/cmd`) en mode `--mirror-real`
- **`M`** : basculer la heatmap torse entre **Depth Map** exacte et **Stereo SGBM** (disparité temps réel gauche/droite)
- **`P` / `T` / `O`** : lancer une **préhension physique complète** (`#7 pince_stylo`, `#5 pans_thor`, `#8 rouleau`)
- **`V`** : démarrer / arrêter l'enregistrement vidéo `.mp4` (`mujoco/g1_d_grasp_demo.mp4`)
- **`1 / 2 / 3 / 4`** : postures préréglées des bras · **`X`** : Reset · **`Esc`** : Quitter

**Génération automatique d'une vidéo MP4 de préhension :**

```bash
# Bras droit sur case #7 (pince_stylo) piloté par YOLO26 + tracking.py + CycloneDDS :
.venv/bin/python mujoco/test_g1_d_live_sensors.py --demo-grasp --case 7 --yolo --iface lo --mp4 mujoco/g1_d_grasp_demo.mp4

# Snapshot unique (mujoco/g1_d_live_sensors.png) :
.venv/bin/python mujoco/test_g1_d_live_sensors.py --snapshot --yolo --iface lo
```

### 3. Tests mouvements bras & calibration en MuJoCo

```bash
python3 mujoco/test_g1_d_arms.py --mode sim --arm right --motion all
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 python3 mujoco/test_g1_d_vision.py --vue
```

### 4. Mode Temps Réel **Sim -> Real** sur le vrai Unitree G1-D (RJ45)

![Cockpit Sim -> Real mirror temps réel](docs/g1_d_mirror_real_sequence.png)

![Cockpit TeleImager tête + poignets + LiDAR réel](docs/g1_d_teleimager_mirror.png)

Configurer l'interface Ethernet (exemple `enp2s0`) en IP statique sur le sous-réseau Unitree `192.168.123.x/24` :

```bash
nmcli con add type ethernet ifname enp2s0 con-name unitree-g1d ipv4.method manual ipv4.addresses 192.168.123.99/24
nmcli con up unitree-g1d

# 1) Vérifier la connexion en lecture seule (rt/lowstate + LiDAR) :
.venv/bin/python mujoco/test_g1_d_arms.py --mode probe --iface enp2s0

# 2) Lancer le cockpit en miroir Sim -> Real + caméras tête & poignets via TeleImager (192.168.123.164) :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py \
  --mirror-real --iface enp2s0 --teleimager-host 192.168.123.164 --domain 0 --yolo

# Variante avec flux locaux USB / RealSense / RTSP :
env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py \
  --mirror-real --iface enp2s0 --real-cam 0 --real-wrist-l 2 --real-wrist-r 4 --yolo

# Alternative CLI sécurisée bras seul :
.venv/bin/python mujoco/test_g1_d_arms.py --mode real --iface enp2s0 --channel arm_sdk --arm right --motion lower
```

> **Sécurité `--mirror-real`** : le cockpit démarre toujours **DÉSARMÉ** (`weight = 0.0`). Aucune commande `rt/arm_sdk` ni `rt/dex1/*/cmd` n'est envoyée avant que vous ne cliquiez sur **`ARM REAL (K)`** (avec présence active de `rt/lowstate` et `0` défaut moteur). Chaque armement part exactement de la posture réelle courante `q_real` et désarme automatiquement si l'état du robot cesse pendant plus de `0.45 s` ou en fermeture.

### 5. ROS 2 Humble (`g1_d_description` + `unitree_hg`)

```bash
# Copier ou lier g1_d_description/ et ros2_msgs/unitree_hg/ dans ~/ros2_ws/src/
colcon build --symlink-install
source install/setup.bash
ros2 launch g1_d_description display_g1_d.launch.py
```

### 6. Branchement des modules équipe (`visual-recognition` & reco vocale)

- **Vision (`ESME-ADOPT-AI-HACKATHON/visual-recognition`)** : directement branché via [`visual_recognition_adapter.py`](mujoco/visual_recognition_adapter.py) (`tracking.grabcut_mask`, `make_reference`, `Tracked.update` + `--yolo`), initialisé sans HSV depuis `config/cases_plateau9.json`, et publié en temps réel en JSON sur `rt/tars/vision_detections` (CycloneDDS).
- **Reconnaissance vocale (Vosk FR + Unitree Audio SDK)** via [`voice_bridge.py`](mujoco/voice_bridge.py) :
  - Écoute simultanément **`rt/tars/grasp_cmd`**, **`rt/audio_msg`** (`String_` CycloneDDS), le flux micro brut du G1-D (**UDP Multicast `239.168.123.161:5555`**, `16 kHz` mono PCM), un fichier `.wav` (`--voice-wav`) ou le micro PC (`--voice-mic` via `pw-record`/`arecord`).
  - Le parseur FR/EN comprend les phrases naturelles (*« passe la pince stylo »*, *« seringue »*, *« pansement thoracique »*, *« ciseaux »*, *« ouvre »*, *« ferme »*, *« stop »*, *« désarme »*) ainsi que le JSON (`{"case_id": 7}` ou `{"text": "..."}`).
  - Modèle Vosk FR pré-téléchargé dans `models/vosk-model-small-fr-0.22` *(ignoré par git)* ou détecté automatiquement dans `../voice-recognition`, `../speech-recognition`, `VOSK_MODEL_PATH`, `--vosk-model <dir>`.
  ```bash
  # Sim2Sim avec micro PC + grammaire chirurgicale FR Vosk :
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --iface lo --yolo --voice --voice-mic --voice-grammar

  # Sim -> Real avec micro embarqué du G1-D (239.168.123.161:5555) + TTS/LED :
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 .venv/bin/python mujoco/test_g1_d_live_sensors.py --mirror-real --iface enp2s0 --teleimager-host 192.168.123.164 --yolo --voice --voice-grammar --voice-tts
  ```
