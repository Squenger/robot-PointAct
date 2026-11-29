#!/usr/bin/env bash
# Sauvegarde des résultats lourds, logs et checkpoints finaux PointACT sur Google Drive (rclone).
# Usage:
#   ./backup_to_gdrive.sh                     # affiche les tailles + demande confirmation + copie (3 checkpoints)
#   ./backup_to_gdrive.sh --sizes-only        # affiche uniquement les tailles (aucun transfert)
#   ./backup_to_gdrive.sh -y                  # sans demande de confirmation
#   ./backup_to_gdrive.sh --with-step2        # inclut aussi le checkpoint Étape 2 pdrop (+8.9 Go)
#   ./backup_to_gdrive.sh --with-cache-traces # inclut aussi visualisation/result/_cache_traces/ (+444 Mo)
#   ./backup_to_gdrive.sh --skip-checkpoints  # sauvegarde tout sauf les poids de modèles (~0.25 Go)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REMOTE="gdrive:PointAct_Final_Backup"
EXPRS_DIR="${REPO_ROOT}/storage/datasets/PointAct_exprs/libero/pointact"
PREFIX="VLAEncDec3DWithActionRegressionModel-concerto-data-libero-spatial-point-frontview-rot6d-image.frontview_"

CKPT_BASELINE="${EXPRS_DIR}/${PREFIX}ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm/checkpoint-32000"
CKPT_STEP1V1="${EXPRS_DIR}/${PREFIX}ck16_lr2e-5_gpu1_bs16_epoch10_langpool_pointca-freeze.vlm/checkpoint-final-17040"
CKPT_OPTBV2="${EXPRS_DIR}/${PREFIX}ck16_lr2e-5_new3e-4_gpu1_bs16_epoch6_step1v2_p2_joint-freeze.vlm/checkpoint-final-10224"
CKPT_STEP2="${EXPRS_DIR}/${PREFIX}ck16_lr1e-5_gpu1_bs16_epoch6_langpool_pointca_pdrop-freeze.vlm/checkpoint-final-10224"

SIZES_ONLY=0
AUTO_YES=0
WITH_STEP2=0
WITH_CACHE_TRACES=0
SKIP_CHECKPOINTS=0

for arg in "$@"; do
    case "$arg" in
        --sizes-only) SIZES_ONLY=1 ;;
        -y|--yes) AUTO_YES=1 ;;
        --with-step2) WITH_STEP2=1 ;;
        --with-cache-traces) WITH_CACHE_TRACES=1 ;;
        --skip-checkpoints) SKIP_CHECKPOINTS=1 ;;
        *) echo "Option inconnue : $arg" >&2; exit 1 ;;
    esac
done

dir_bytes() { du -sb "$@" 2>/dev/null | awk '{s+=$1} END{print s+0}'; }
ckpt_bytes() { du -sb --exclude="optimizer.pt" --exclude="scheduler.pt" --exclude="rng_state.pth" "$1" 2>/dev/null | awk '{print $1+0}'; }
human_gb() { awk -v b="$1" 'BEGIN{printf "%.2f Go (%.1f Mo)", b/1073741824, b/1048576}'; }

echo "========================================================================"
echo "ESTIMATION DES VOLUMES À SAUVEGARDER -> ${REMOTE}"
echo "========================================================================"

B_LOGS=$(dir_bytes "${REPO_ROOT}"/*.log)
B_VIZ=$(du -sb --exclude="_cache_traces" "${REPO_ROOT}/visualisation/result" 2>/dev/null | awk '{print $1+0}')
B_CACHE=$(dir_bytes "${REPO_ROOT}/visualisation/result/_cache_traces")
B_BENCH=$(dir_bytes "${REPO_ROOT}/results")
B_RUNS=$(dir_bytes "${EXPRS_DIR}"/*/runs "${EXPRS_DIR}"/*/results "${EXPRS_DIR}"/*/trainer_state.json "${EXPRS_DIR}"/*/training_args.json)

printf "  1. logs_racine/                : %s\n" "$(human_gb "$B_LOGS")"
printf "  2. visualisation_result/       : %s  (hors _cache_traces)\n" "$(human_gb "$B_VIZ")"
if [ "$WITH_CACHE_TRACES" -eq 1 ]; then
    printf "     + _cache_traces/            : %s\n" "$(human_gb "$B_CACHE")"
else
    printf "     (exclu: _cache_traces/      : %s — utiliser --with-cache-traces pour inclure)\n" "$(human_gb "$B_CACHE")"
fi
printf "  3. benchmark_results/          : %s\n" "$(human_gb "$B_BENCH")"
printf "  4. training_runs_and_eval_logs/: %s\n" "$(human_gb "$B_RUNS")"

TOTAL=$(( B_LOGS + B_VIZ + B_BENCH + B_RUNS ))
[ "$WITH_CACHE_TRACES" -eq 1 ] && TOTAL=$(( TOTAL + B_CACHE ))

B_CKPTS=0
if [ "$SKIP_CHECKPOINTS" -eq 0 ]; then
    for pair in "baseline_checkpoint-32000:${CKPT_BASELINE}" \
                "step1v1_checkpoint-final-17040:${CKPT_STEP1V1}" \
                "optionBv2_checkpoint-final-10224:${CKPT_OPTBV2}"; do
        name="${pair%%:*}"; path="${pair#*:}"
        b=$(ckpt_bytes "$path")
        B_CKPTS=$(( B_CKPTS + b ))
        printf "  5. checkpoints/%-32s : %s\n" "$name" "$(human_gb "$b")"
    done
    if [ "$WITH_STEP2" -eq 1 ] && [ -d "$CKPT_STEP2" ]; then
        b=$(ckpt_bytes "$CKPT_STEP2")
        B_CKPTS=$(( B_CKPTS + b ))
        printf "  5. checkpoints/%-32s : %s\n" "step2_pdrop_checkpoint-final-10224" "$(human_gb "$b")"
    elif [ -d "$CKPT_STEP2" ]; then
        b=$(ckpt_bytes "$CKPT_STEP2")
        printf "     (optionnel: step2_pdrop     : %s — utiliser --with-step2 pour inclure)\n" "$(human_gb "$b")"
    fi
    TOTAL=$(( TOTAL + B_CKPTS ))
else
    echo "  5. checkpoints/                : IGNORÉ (--skip-checkpoints)"
fi

echo "------------------------------------------------------------------------"
printf "  TOTAL ESTIMÉ À TRANSFÉRER      : %s\n" "$(human_gb "$TOTAL")"
echo "========================================================================"

[ "$SIZES_ONLY" -eq 1 ] && exit 0

command -v rclone >/dev/null 2>&1 || { echo "ERREUR : rclone introuvable dans le PATH." >&2; exit 1; }
if [ "$AUTO_YES" -eq 0 ]; then
    read -r -p "Lancer le transfert rclone vers ${REMOTE} ? [o/N] " ans
    [[ "$ans" =~ ^[oOyY]$ ]] || { echo "Annulé."; exit 0; }
fi

RCLONE_OPTS=(--progress --transfers 4)

echo "[1/5] Copie des logs racine..."
rclone copy "${REPO_ROOT}" "${REMOTE}/logs_racine" --include "/*.log" --max-depth 1 "${RCLONE_OPTS[@]}"

echo "[2/5] Copie de visualisation/result/ (hors _cache_traces)..."
rclone copy "${REPO_ROOT}/visualisation/result" "${REMOTE}/visualisation_result" --exclude "_cache_traces/**" "${RCLONE_OPTS[@]}"
if [ "$WITH_CACHE_TRACES" -eq 1 ] && [ -d "${REPO_ROOT}/visualisation/result/_cache_traces" ]; then
    echo "[2b/5] Copie de _cache_traces/..."
    rclone copy "${REPO_ROOT}/visualisation/result/_cache_traces" "${REMOTE}/visualisation_cache_traces" "${RCLONE_OPTS[@]}"
fi

echo "[3/5] Copie de results/..."
rclone copy "${REPO_ROOT}/results" "${REMOTE}/benchmark_results" "${RCLONE_OPTS[@]}"

echo "[4/5] Copie des runs TensorBoard, logs d'éval et configs JSON..."
for exp in "${EXPRS_DIR}"/*; do
    [ -d "$exp" ] || continue
    short_name="$(basename "$exp" | sed "s/^${PREFIX}//")"
    [ -d "${exp}/runs" ] && rclone copy "${exp}/runs" "${REMOTE}/training_runs_and_eval_logs/${short_name}/runs" "${RCLONE_OPTS[@]}"
    [ -d "${exp}/results" ] && rclone copy "${exp}/results" "${REMOTE}/training_runs_and_eval_logs/${short_name}/results" "${RCLONE_OPTS[@]}"
    for jf in trainer_state.json training_args.json; do
        [ -f "${exp}/${jf}" ] && rclone copyto "${exp}/${jf}" "${REMOTE}/training_runs_and_eval_logs/${short_name}/${jf}" "${RCLONE_OPTS[@]}"
    done
done

if [ "$SKIP_CHECKPOINTS" -eq 0 ]; then
    echo "[5/5] Copie des checkpoints finaux (sans optimizer.pt / scheduler.pt)..."
    CKPT_EXCLUDES=(--exclude "optimizer.pt" --exclude "scheduler.pt" --exclude "rng_state.pth")
    rclone copy "${CKPT_BASELINE}" "${REMOTE}/checkpoints/baseline_checkpoint-32000" "${CKPT_EXCLUDES[@]}" "${RCLONE_OPTS[@]}"
    rclone copy "${CKPT_STEP1V1}" "${REMOTE}/checkpoints/step1v1_checkpoint-final-17040" "${CKPT_EXCLUDES[@]}" "${RCLONE_OPTS[@]}"
    rclone copy "${CKPT_OPTBV2}" "${REMOTE}/checkpoints/optionBv2_checkpoint-final-10224" "${CKPT_EXCLUDES[@]}" "${RCLONE_OPTS[@]}"
    if [ "$WITH_STEP2" -eq 1 ] && [ -d "${CKPT_STEP2}" ]; then
        rclone copy "${CKPT_STEP2}" "${REMOTE}/checkpoints/step2_pdrop_checkpoint-final-10224" "${CKPT_EXCLUDES[@]}" "${RCLONE_OPTS[@]}"
    fi
fi

echo ""
echo "=== Vérification sur Google Drive ==="
rclone lsd "${REMOTE}"
rclone size "${REMOTE}"
