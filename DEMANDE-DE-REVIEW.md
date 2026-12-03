# Demande de review : code destiné au G1-D

> Copiez ce fichier à la racine de votre dépôt sous le nom `DEMANDE-DE-REVIEW.md`, remplissez-le, et committez-le
> avec le code, sur le tag que vous demandez de relire.
>
> Il est relu avant votre code. Une réponse vague ou un champ vide coûte un aller-retour.

## Équipe

- Nom de l'équipe : T.A.R.S.-Med (ESME)
- Membres (nom et compte GitHub) : DehoveLeho (équipe ESME-ADOPT-AI-HACKATHON)
- Contact pendant le hackathon (Discord) : à compléter avant envoi du mail

## Rendu

- Dépôt : `https://github.com/ESME-ADOPT-AI-HACKATHON/sim2real`
- Tag de la version (`review-v1`, `review-v2`…) : `review-v1`
- Commit (`git rev-parse HEAD`) : voir `git rev-parse review-v1`
- Version précédente relue, et ce qui a changé depuis : Première soumission (`review-v1`).

## Ce que fait le code sur le robot

- En une phrase : Pont DDS 250 Hz sécurisé (`g1d_pont_reel.py`) qui lit `rt/lowstate`, calcule une trajectoire IK anti-twist + ouverture/fermeture Dex1 adaptée à la case du plateau (`ik_grasp_planner.py`), et publie les consignes bornées sur `rt/lowcmd` (dry-run par défaut).
- Organes commandés :
  - [x] poignets (moteurs `19..21` gauche, `26..28` droite)
  - [x] pinces (Dex1 `31` gauche, `33` droite, en `[0.0, 5.2]` rad)
  - [x] épaules et coudes (moteurs `15..18` gauche, `22..25` droite)
  - [ ] torse (maintenu sur sa pose mesurée)
  - [ ] colonne (non touchée)
  - [ ] châssis (non touché)
- Messages DDS lus et publiés (`rt/lowstate`, `rt/lowcmd`…), et à quelle fréquence :
  - Lus : `rt/lowstate` (`LowState_`, continu), optionnellement `rt/tars/grasp_cmd` (`String_`, déclenchement case 1..9).
  - Publiés : `rt/lowcmd` (`LowCmd_`) à **250 Hz** (`PERIOD_S = 1.0 / 250.0`) dans un thread dédié, uniquement si `--envoyer` est passé.
- Vitesse maximale envoyée, par articulation (rad/s) ou pour le châssis (m/s) :
  - Épaules et coudes (`15..18`, `22..25`) : `0.7 rad/s`
  - Poignets (`19..21`, `26..28`) : `1.0 rad/s`
  - Pinces Dex1 (`31`, `33`) : `2.0 rad/s`
  - Châssis / colonne : `0` (non commandés)

## Comment le lancer

- Commande exacte en **dry-run** (lit le robot, calcule, affiche, ne publie rien) :
  ```bash
  .venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 --case 7
  ```
- Commande exacte pour envoyer au robot :
  ```bash
  .venv/bin/python g1d_pont_reel.py --interface enp2s0 --domain 0 --case 7 --envoyer
  ```
- Dépendances, versions figées (`requirements.txt` ou équivalent) : voir `requirements.txt` à la racine (`cyclonedds==0.10.2`, `mujoco==3.17.0`, `numpy==2.2.6`, `unitree-sdk2py==1.0.1`, etc.).
- Système testé (OS, version de Python) : Fedora Linux 44 (x86_64) + Python `3.10.22` (venv).

## Fichiers à relire

Liste **exhaustive** des fichiers exécutés quand la commande ci-dessus tourne. Seuls ces fichiers-là sont relus.

- `g1d_pont_reel.py`
- `mujoco/ik_grasp_planner.py`
- `config/cases_plateau9.json`
- `mujoco/unitree_G1_D_plateau.xml` (modèle MuJoCo utilisé hors-ligne pour le calcul IK)

Hors périmètre (présents dans le dépôt, mais ne tournent pas au robot) :

- `mujoco/test_g1_d_live_sensors.py`, `mujoco/dds_bridge.py`, `mujoco/teleimager_bridge.py`, `mujoco/visual_recognition_adapter.py`, `mujoco/voice_bridge.py` (cockpit de simulation / perception / voix)
- `mujoco/build_plateau9_scene.py`, `mujoco/build_lab_scene.py`, `mujoco/test_g1_d_arms.py`
- `GUIDE_TEST_ROBOT_REEL.txt`, `README.md`

## Sécurité : répondez à chaque ligne

Pour chaque réponse, indiquez l'endroit du code au format `fichier:ligne`.

| Question | Réponse et endroit dans le code |
|---|---|
| D'où part la toute première consigne envoyée ? (attendu : la pose **mesurée** lue sur `rt/lowstate`) | `arm_from_lowstate` attend `rt/lowstate` (timeout 3.0 s) puis recopie `state.motor_state[i].q` sur les 35 moteurs (`mode=1`, `kp/kd` via `motor_gains`), et initialise `_published` et `_targets` à cette pose mesurée (`g1d_pont_reel.py:157-180`). |
| Comment les vitesses sont-elles bornées, et à combien ? | Dans `publish_loop`, chaque pas à 250 Hz est écrêté à `MAX_VEL_RAD_S[mid] * PERIOD_S` (`0.7 rad/s` épaules/coudes, `1.0 rad/s` poignets, `2.0 rad/s` pinces) (`g1d_pont_reel.py:60-77`, `g1d_pont_reel.py:221-225`). |
| Comment les butées articulaires sont-elles respectées ? | Double bornage par `JOINT_LIMITS[mid]` (incluant `[0.0, 5.2]` rad pour les pinces `31`/`33`) dans `set_target` et dans `publish_loop` avant écriture (`g1d_pont_reel.py:41-58`, `g1d_pont_reel.py:182-186`, `g1d_pont_reel.py:223-225`). |
| Que fait le robot si on appuie sur Ctrl-C ? | Le bloc `finally` remet `_targets` sur `start_pose` (pose mesurée au démarrage), attend jusqu'à 8.0 s que les consignes publiées reviennent à `< 0.01 rad` de `start_pose` à vitesse bornée, puis arrête le thread (`g1d_pont_reel.py:382-392`). |
| Que fait le robot si votre capteur (Leap, caméra, manette…) se tait ? | Aucun nouvel appel à `set_arm_targets` : le thread 250 Hz continue à publier en maintenant la dernière cible sûre validée (ou `start_pose` en attente). |
| Que fait le robot si `rt/lowstate` se tait ? | Si `age_s > LOWSTATE_STALE_S` (`0.5 s`), `publish_loop` remplace `targets` par `dict(self._published)` : le robot fige immédiatement sa pose courante sans saut (`g1d_pont_reel.py:23`, `g1d_pont_reel.py:212-219`). |
| Le fil qui publie vers le robot est-il séparé du calcul ? À quelle cadence publie-t-il ? | Oui : `pub_thread` exécute `publish_loop` à **250 Hz** (`PERIOD_S = 1.0 / 250.0`) indépendamment du calcul IK du thread principal (`g1d_pont_reel.py:20-21`, `g1d_pont_reel.py:205-234`, `g1d_pont_reel.py:353-354`). |
| Le dry-run est-il le comportement par défaut ? | Oui : `--envoyer` vaut `False` par défaut ; sans ce flag, `self._pub.Write(self._msg)` n'est jamais appelé (`g1d_pont_reel.py:323`, `g1d_pont_reel.py:228-229`). |
| Que fait le script à la fin, avant de cesser de publier ? | Il ramène tous les moteurs pilotés vers `start_pose` à vitesse limitée (jusqu'à 8 s), puis appelle `bridge.stop()` et `pub_thread.join(timeout=1.0)` (`g1d_pont_reel.py:382-392`). |

## Ce qui a été testé

1. **Test dry-run de `g1d_pont_reel.py` avec boucle `rt/lowstate` sur `lo` (domaine 1, case 7)** :
   Commande :
   `.venv/bin/python g1d_pont_reel.py --interface lo --domain 1 --case 7` (avec émetteur `rt/lowstate` simulé en parallèle)
   Sortie observée (exit code `0`) :
   ```text
   [BRIDGE] mode=DRY-RUN (AUCUN ENVOI) domain=1 iface=lo
   [BRIDGE] pose mesuree depart : {15: 0.0, 16: 0.0, 17: 0.0, 18: 0.0, 19: 0.0, 20: 0.0, 21: 0.0, 22: 0.08, 23: -0.56, 24: 0.0, 25: -0.95, 26: 0.0, 27: 1.2, 28: 0.0, 31: 0.0, 33: 5.2}
   [BRIDGE] stage=Above side=right q=[-1.003, -0.759, 0.879, -0.313, 0.496, 1.614, 0.594] grip_rad=5.20
   [BRIDGE] stage=Descend side=right q=[-0.744, -0.613, 1.01, 0.023, 0.335, 1.221, 0.445] grip_rad=5.20
   [BRIDGE] stage=Close side=right q=[-0.744, -0.613, 1.01, 0.023, 0.335, 1.221, 0.445] grip_rad=0.95
   [BRIDGE] stage=Lift side=right q=[-0.88, -1.025, 0.629, -0.51, 0.422, 1.388, 0.487] grip_rad=0.95
   [BRIDGE] stage=Lower side=right q=[-0.744, -0.613, 1.01, 0.023, 0.335, 1.221, 0.445] grip_rad=0.95
   [BRIDGE] stage=Release side=right q=[-0.744, -0.613, 1.01, 0.023, 0.335, 1.221, 0.445] grip_rad=5.20
   [BRIDGE] stage=Retract side=right q=[-1.003, -0.759, 0.879, -0.313, 0.496, 1.614, 0.594] grip_rad=5.20
   [BRIDGE] stage=Return side=right q=[0.08, -0.56, 0.0, -0.95, 0.0, 1.2, 0.0] grip_rad=5.20
   [BRIDGE] arrete ; pire ecart publication : 14.8 ms
   ```

2. **Test simulation MuJoCo de la trajectoire IK + saisie case 7** :
   Commande :
   `env -u WAYLAND_DISPLAY .venv/bin/python mujoco/test_g1_d_live_sensors.py --demo-grasp --case 7 --no-yolo --iface lo`
   Sortie observée (exit code `0`) :
   ```text
   [GRASP] case=7 side=right pre_open=81.9mm (q=0.0410, lim=case) close=15.0mm (q=0.0075)
   GRASP_VIDEO_OK case=7 lift_delta_cm=+20.3 vision=tracking.py (GrabCut+ORB+CamShift) mirror_real=False dds_tx=334 dds_tx_cmd=0 rx_ls=0 rx_ld=0 armed=False
   ```

## Ce qui n'a PAS été testé

- Exécution sur le robot physique unitree G1-D (`--envoyer` sur `enp2s0`, domaine `0`).
- Exécution contre le simulateur officiel `unitree_mujoco` (les tests DDS ont été faits en loopback `rt/lowstate` sur `lo` et contre notre scène MuJoCo `unitree_G1_D_plateau.xml`).
- Mode `--listen` déclenché dynamiquement via `rt/tars/grasp_cmd` en continu sur le robot réel.
