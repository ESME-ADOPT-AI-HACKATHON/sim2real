# Demande de review : code destiné au G1-D

> Copiez ce fichier à la racine de votre dépôt sous le nom `DEMANDE-DE-REVIEW.md`, remplissez-le, et committez-le
> avec le code, sur le tag que vous demandez de relire.
>
> Il est relu avant votre code. Une réponse vague ou un champ vide coûte un aller-retour.

## Équipe

- Nom de l'équipe : ESME (T.A.R.S.-Med)
- Membres (nom et compte GitHub) : DehoveLeho (`https://github.com/DehoveLeho`), organisation `ESME-ADOPT-AI-HACKATHON`
- Contact pendant le hackathon (Discord) : `@ptitelimace`

## Rendu

- Dépôt : `https://github.com/ESME-ADOPT-AI-HACKATHON/sim2real`
- Tag de la version (`review-v1`, `review-v2`…) : `review-v3`
- Version précédente relue, et ce qui a changé depuis `review-v2` (`20a6629`) :
  - **🔴 1.1 (Plateau dans les obstacles)** : `_arm_penetration_depth` inclut désormais `"plateau"`, `"plat_"` et `"cell_"` (`mujoco/ik_grasp_planner.py:177-186`).
  - **🔴 1.2 (Chemin vérifié toutes les 20 ms)** : `verify_trajectory_collision_free` simule le chemin écrêté en vitesse toutes les `20 ms` sur **toute la séquence y compris le retour** (`Clear -> ... -> ClearReturn -> Return`) et lève `ValueError` si `penetration > 2 mm` (`mujoco/ik_grasp_planner.py:322-357`, `g1d_pont_reel.py:390-400`).
  - **🔴 1.3 (Étape de dégagement `Clear`)** : ajout de l'étape `Clear` (`[-0.25, -0.58*sy, 0.0, -0.85, 0.0, 0.30, 0.0]`) avant `Above` et de `ClearReturn` avant `Return` (y compris dans `finally` sur `Ctrl-C`) (`g1d_pont_reel.py:310,350-360,510-528`).
  - **🔴 1.4 (Bras bloqué qui arrête tout)** : `wait_until_reached` vérifie désormais la pose **mesurée** sur `rt/lowstate` (`measured_pose`) et lève `RuntimeError` si l'erreur de suivi sur un axe du bras dépasse `0.25 rad` pendant `> 0.40 s` (`g1d_pont_reel.py:194-200,403-444`).
  - **Simulation alignée sur le pont** : `test_g1_d_live_sensors.py:506-532` utilise exactement la même trajectoire (`Clear`, `dz_above=85mm`, `dz_lift=125mm`).

## Ce que fait le code sur le robot

- En une phrase : Pont DDS 250 Hz sécurisé (`g1d_pont_reel.py`) qui lit `rt/lowstate`, calcule et valide une trajectoire IK 6-DDL anti-twist + ouverture/fermeture Dex1 bornée à la case (`ik_grasp_planner.py`), et publie sur `rt/lowcmd` (dry-run par défaut).
- Organes commandés :
  - [x] poignets (moteurs `19..21` gauche, `26..28` droite)
  - [x] pinces (Dex1 `31` gauche, `33` droite, en `[0.0, 5.2]` rad)
  - [x] épaules et coudes (moteurs `15..18` gauche, `22..25` droite)
  - [ ] torse (maintenu sur sa pose mesurée)
  - [ ] colonne (non touchée)
  - [ ] châssis (non touché)
- Messages DDS lus et publiés (`rt/lowstate`, `rt/lowcmd`…), et à quelle fréquence :
  - Lu : `rt/lowstate` (`LowState_`, continu).
  - Publié : `rt/lowcmd` (`LowCmd_`) à **250 Hz** (`PERIOD_S = 1.0 / 250.0`) dans un thread dédié, uniquement si `--envoyer` est passé.
- Vitesse maximale envoyée, par articulation (rad/s) ou pour le châssis (m/s) :
  - Épaules et coudes (`15..18`, `22..25`) : `0.7 rad/s`
  - Poignets (`19..21`, `26..28`) : `1.0 rad/s`
  - Pinces Dex1 (`31`, `33`) : `2.0 rad/s`
  - Châssis / colonne : `0` (non commandés)

## Comment le lancer

- Commande exacte en **dry-run** (lit le robot, calcule, affiche, ne publie rien) :
  ```bash
  .venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 --case 7 --jusqua Above
  ```
- Commande exacte pour envoyer au robot (étape `Above` seule, puis case 7 entière sans `--jusqua`) :
  ```bash
  .venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 --case 7 --jusqua Above --envoyer
  ```
- Dépendances, versions figées (`requirements.txt`) : `cyclonedds==0.10.2`, `mujoco==3.17.0`, `numpy==2.2.6`, `unitree-sdk2py==1.0.1`, etc.
- Système testé (OS, version de Python) : Fedora Linux 44 (x86_64) + Python `3.10.22` (venv).

## Fichiers à relire

Liste **exhaustive** des fichiers exécutés quand la commande ci-dessus tourne :

- `g1d_pont_reel.py`
- `mujoco/ik_grasp_planner.py`
- `config/cases_plateau9.json`
- `mujoco/unitree_G1_D_plateau.xml`
- `GUIDE_TEST_ROBOT_REEL.txt`
- `tests/test_g1d_pont_reel.py` (suite de tests de sécurité)

Hors périmètre (présents dans le dépôt, mais ne tournent pas au robot) :

- `mujoco/test_g1_d_live_sensors.py`, `mujoco/dds_bridge.py`, `mujoco/teleimager_bridge.py`, `mujoco/visual_recognition_adapter.py`, `mujoco/voice_bridge.py`
- `mujoco/build_plateau9_scene.py`, `mujoco/build_lab_scene.py`, `mujoco/test_g1_d_arms.py`
- `README.md`

## Sécurité : répondez à chaque ligne

| Question | Réponse et endroit dans le code |
|---|---|
| D'où part la toute première consigne envoyée ? (attendu : la pose **mesurée** lue sur `rt/lowstate`) | `arm_from_lowstate` attend `rt/lowstate` (timeout 3.0 s), recopie `state.motor_state[i].q` sur les 35 moteurs (`mode=1`, `kp/kd` via `motor_gains`), et initialise `_published` et `_targets` à cette pose mesurée (`g1d_pont_reel.py:147-171`). |
| Comment les vitesses sont-elles bornées, et à combien ? | Dans `publish_loop`, chaque pas à 250 Hz est écrêté à `MAX_VEL_RAD_S[mid] * PERIOD_S` (`0.7 rad/s` épaules/coudes, `1.0 rad/s` poignets, `2.0 rad/s` pinces) (`g1d_pont_reel.py:55-72`, `g1d_pont_reel.py:215-219`). |
| Comment les butées articulaires sont-elles respectées ? | Source unique `ARM_JOINT_LIMITS_BRIDGE` utilisée à la fois dans `solve_anti_twist_ik` et dans `JOINT_LIMITS` du pont (`g1d_pont_reel.py:48-53`, `g1d_pont_reel.py:173-178`, `g1d_pont_reel.py:217-219`, `mujoco/ik_grasp_planner.py:10-30`). |
| Que fait le robot si on appuie sur Ctrl-C ? | Le bloc `finally` remonte d'abord à `q_above_safe` (pour ne pas racler les parois), puis ramène tous les moteurs vers `start_pose` à vitesse bornée (timeout 8.0 s) avant d'arrêter le thread (`g1d_pont_reel.py:472-488`). |
| Que fait le robot si votre capteur (Leap, caméra, manette…) se tait ? | Aucun capteur externe n'est requis pendant l'exécution d'une case : le pont maintient la pose courante si aucune nouvelle cible n'est posée. |
| Que fait le robot si `rt/lowstate` se tait ? | Si `age_s > LOWSTATE_STALE_S` (`0.5 s`), `publish_loop` remplace `targets` par `dict(self._published)` : la pose est figée immédiatement (`g1d_pont_reel.py:28`, `g1d_pont_reel.py:206-214`). |
| Le fil qui publie vers le robot est-il séparé du calcul ? À quelle cadence publie-t-il ? | Oui : `pub_thread` exécute `publish_loop` à **250 Hz** (`PERIOD_S = 1.0 / 250.0`) avec rattrapage sans rafale (`next_t = max(next_t + PERIOD_S, time.monotonic())`) (`g1d_pont_reel.py:198-228`, `g1d_pont_reel.py:451-452`). |
| Le dry-run est-il le comportement par défaut ? | Oui : `--envoyer` vaut `False` par défaut ; sans ce flag, `self._pub.Write(self._msg)` n'est jamais appelé (`g1d_pont_reel.py:408`, `g1d_pont_reel.py:222-223`). |
| Que fait le script à la fin, avant de cesser de publier ? | Remonte à `Above` si nécessaire, revient doucement à `start_pose`, appelle `bridge.stop()` et `pub_thread.join(timeout=1.0)` (`g1d_pont_reel.py:472-488`). |

## Ce qui a été testé

1. **Suite de tests de sécurité + boucle `g1d_pont_reel.py --envoyer` contre simulateur MuJoCo DDS (`lo`, domaine 1)** :
   Commande :
   `.venv/bin/python -m unittest -v tests/test_g1d_pont_reel.py`
   Sortie observée (`exit code 0`) :
   ```text
   test_pont_envoyer_case7_above_against_mujoco_dds (tests.test_g1d_pont_reel.TestPontAgainstMujocoLoopback) ... ok
   test_case_gripper_never_exceeds_ouverture_max (tests.test_g1d_pont_reel.TestPontReelSafety) ... ok
   test_joint_limits_clamping_and_velocity_limit (tests.test_g1d_pont_reel.TestPontReelSafety) ... ok
   test_stale_lowstate_holds_pose (tests.test_g1d_pont_reel.TestPontReelSafety) ... [BRIDGE] rt/lowstate silent: holding pose
   ok
   Ran 4 tests in 6.359s
   OK
   ```

2. **Test dry-run `--case 7 --jusqua Above` depuis deux poses de départ différentes** :
   - **Pose 1 (bras pendants `0.0`)** :
     ```text
     [BRIDGE] mode=DRY-RUN (AUCUN ENVOI) domain=1 iface=lo
     [BRIDGE] pose mesuree depart : {15: 0.0, ..., 22: 0.0, 23: 0.0, 24: 0.0, 25: 0.0, 26: 0.0, 27: 0.0, 28: 0.0, 31: 0.0, 33: 5.2}
     [BRIDGE] plan valide (2 etapes, side=right) :
       - Clear    q=[-0.25, -0.58, 0.0, -0.85, 0.0, 0.3, 0.0] grip_rad=4.76
       - Above    q=[-0.442, -0.319, 0.084, -0.048, 1.9, 1.358, -1.5] grip_rad=4.76
     [BRIDGE] arrete ; pire ecart publication : 6.0 ms
     ```
   - **Pose 2 (hover coudes pliés `[0.08, -0.56, 0.0, -0.95, 0.0, 1.20, 0.0]`)** :
     ```text
     [BRIDGE] mode=DRY-RUN (AUCUN ENVOI) domain=1 iface=lo
     [BRIDGE] pose mesuree depart : {15: 0.0, ..., 22: 0.08, 23: -0.56, 24: 0.0, 25: -0.95, 26: 0.0, 27: 1.2, 28: 0.0, 31: 0.0, 33: 5.2}
     [BRIDGE] plan valide (2 etapes, side=right) :
       - Clear    q=[-0.25, -0.58, 0.0, -0.85, 0.0, 0.3, 0.0] grip_rad=4.76
       - Above    q=[-0.442, -0.319, 0.084, -0.048, 1.9, 1.358, -1.5] grip_rad=4.76
     [BRIDGE] arrete ; pire ecart publication : 6.6 ms
     ```

## Ce qui n'a PAS été testé

- Exécution sur le robot physique Unitree G1-D (`--envoyer` sur `enp2s0`, domaine `0`).
- Mesure physique de la position exacte du plateau sanglé sur le vrai robot et mesure de la course réelle en mm de la pince Dex1 entre `0` et `5,2 rad` (à faire sur place avant le premier essai).
- Saisie sur les cases 1 à 6 (les cases 2 et 3 sont actuellement refusées par `plan_case_trajectory` car l'IK détecte une collision/erreur > 10 mm ; le premier essai cible uniquement la case 7).
