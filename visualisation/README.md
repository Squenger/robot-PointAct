# Suite de Visualisation Interne PointACT (Poster & Soutenance)

Ce dossier regroupe tous les scripts d'instrumentation (hooks PyTorch purs, **zéro modification de `pointact/`**) et de génération de figures haute résolution (**300 DPI PNG**) et de vidéos (**MP4 H.264/yuv420p**, directement lisibles dans PowerPoint / Google Slides).

---

## Architecture en 2 temps (envs `libero` + `pointact`)

1. **`collect_rollout_traces.py`** : lance successivement le serveur `scripts/run_server.py` (env `pointact`) puis collecte des épisodes ciblés LIBERO-Spatial dans l'env `libero`, sauvegardés dans `visualisation/result/_cache_traces/*.npz` (frames RGB 256×256, cartes de profondeur `float16`, matrices caméra intrinsèques/extrinsèques exactes, positions EE 3D, chunks de 16 actions, replanifications $k=8$, positions des objets et masques d'occlusion/shift).
2. **`viz_*.py`** : rejouent les passes forward instrumentées par `common_hooks.py` dans l'env `pointact` (ou travaillent sur CPU pur pour `viz_05`, `viz_07`, `viz_10`) pour générer les 10 catégories de visuels dans `visualisation/result/`.

> **Détection automatique de l'Étape 2** : si le checkpoint `_langpool_pointca_pdrop-freeze.vlm/checkpoint-final-*` n'existe pas encore, tous les scripts tournent proprement sur **Baseline + Étape 1**, puis intègrent automatiquement **Étape 2** dès qu'il est disponible (ou via `--step2-ckpt PATH`).

---

## Commandes d'exécution

### 1. Mode 100 % CPU (utilisable même pendant un entraînement GPU)

```bash
# Vérifier le plan complet sans rien lancer (0 VRAM)
CUDA_VISIBLE_DEVICES="" python3 visualisation/run_all_visualizations.py --dry-run

# Extraire et tracer les portes tanh(g) de Gated Point CA (CPU pur via safetensors.safe_open)
CUDA_VISIBLE_DEVICES="" /home/ton_email/miniconda3/envs/pointact/bin/python \
    visualisation/viz_05_gated_point_ca.py
```

### 2. Validation rapide post-entraînement (`--smoke-test`, ~3–5 min)

À lancer **une fois l'entraînement `train_step2` terminé** (GPU libre) :

```bash
python3 visualisation/run_all_visualizations.py --smoke-test
```

### 3. Suite complète post-entraînement (toutes les figures 300 DPI + vidéos MP4)

```bash
python3 visualisation/run_all_visualizations.py
```

### 4. Relancer uniquement certaines catégories (en réutilisant les traces en cache)

```bash
# Uniquement le poster combiné A+C (Format 04) et l'attention BWSA (09)
python3 visualisation/run_all_visualizations.py --only 04 09 --skip-rollouts

# Uniquement les stats de sélectivité (06) sur 100 frames LMDB
python3 visualisation/run_all_visualizations.py --only 06 --skip-rollouts

# Regénérer uniquement les figures PNG 300 DPI sans ré-encoder les vidéos
python3 visualisation/run_all_visualizations.py --skip-rollouts --no-video
```

---

## Arborescence des sorties (`visualisation/result/`)

| Dossier | Script | Contenu |
| :--- | :--- | :--- |
| `_cache_traces/` | `collect_rollout_traces.py` | Traces `.npz` réutilisées par les scripts |
| `01_window_pooling_format_A_rgb_heatmap/` | `viz_01_04_window_pooling_media.py` | Format A : RGB + heatmap 3D $\alpha_k$ + courbes $\max_k \alpha_k$ & entropie (MP4 + 300 DPI PNG) |
| `02_window_pooling_format_B_3d_chunk/` | `viz_01_04_window_pooling_media.py` | Format B : Split-screen RGB + nuage 3D isométrique + chunk 16 actions (MP4 + 300 DPI PNG) |
| `03_window_pooling_format_C_counterfactual/` | `viz_01_04_window_pooling_media.py` | Format C : Même scène 3D sous 2 instructions + $\Delta\alpha_k$ (MP4 + 300 DPI PNG) |
| `04_window_pooling_format_AC_poster/` | `viz_01_04_window_pooling_media.py` | Format A+C : Planche panoramique poster 300 DPI + vidéo combinée |
| `05_gated_point_ca_gates/` | `viz_05_gated_point_ca.py` | Portes $\tanh(g)$ Étages 3 & 4 (CPU pur : PNG 300 DPI + CSV + MD) |
| `06_window_pooling_selectivity_stats/` | `viz_06_selectivity_stats.py` | Entropie normalisée & ratio $\max_k \alpha_k / (1/K)$ sur 5 étages (~100 frames) |
| `07_point_occlusion_resilience/` | `viz_07_point_occlusion_resilience.py` | Résilience 3D vs 2D sous Point Occlusion (3 panneaux PNG + vidéo comparative) |
| `08_ptv3_multiscale_windows/` | `viz_08_ptv3_multiscale_windows.py` | Pyramide 5 étages PTv3 + fenêtres $W_1..W_K$ + encadré Stages 3–4 |
| `09_bwsa_action_horizon_attn/` | `viz_09_bwsa_action_horizon.py` | Attention BWSA interne $a_{t+0}$ vs $a_{t+15}$ (3D + RGB + MP4) |
| `10_object_shift_trajectories_k8/` | `viz_10_object_shift_trajectories.py` | Trajectoires 3D + vue XY sous Object Shift +3.5 cm ($k=8$) + vidéo comparative |
