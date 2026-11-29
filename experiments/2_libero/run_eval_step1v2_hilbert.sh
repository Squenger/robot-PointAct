#!/usr/bin/env bash
# Benchmark robustesse — Option B v2 + Hilbert seul (LIBERO-Spatial, k=8, seed=7)
# Usage: bash experiments/2_libero/run_eval_step1v2_hilbert.sh [NUM_NOMINAL=50] [NUM_PERTURB=30]
set -euo pipefail

NUM_TRIALS_NOMINAL="${1:-50}"
NUM_TRIALS_PERTURB="${2:-30}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" MUJOCO_GL=egl SCRATCH="${SCRATCH:-${REPO_ROOT}/storage}"

SERVER_PYTHON="${HOME}/miniconda3/envs/pointact/bin/python"
LIBERO_PYTHON="${HOME}/miniconda3/envs/libero/bin/python"
CKPT="${REPO_ROOT}/storage/datasets/PointAct_exprs/libero/pointact/VLAEncDec3DWithActionRegressionModel-concerto-data-libero-spatial-point-frontview-rot6d-image.frontview_ck16_lr2e-5_new3e-4_gpu1_bs16_epoch6_step1v2_p2_joint-freeze.vlm/checkpoint-final-10224"
HOST="127.0.0.1"
SEED=7
SERVER_TIMEOUT=180

[ -f "${CKPT}/config.json" ] || { echo "Checkpoint introuvable : ${CKPT}" >&2; exit 1; }
[ "${NUM_TRIALS_NOMINAL}" -le 50 ] && [ "${NUM_TRIALS_PERTURB}" -le 50 ] || { echo "Max 50 essais/tâche." >&2; exit 1; }

OUT_DIR="${REPO_ROOT}/results/eval_step1v2_hilbert_reduced_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"/{nominal,object_shift,action_noise,combined}
SERVER_PID=""

stop_server() {
    if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "${SERVER_PID}" 2>/dev/null || break; sleep 1; done
        kill -0 "${SERVER_PID}" 2>/dev/null && kill -KILL "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
    SERVER_PID=""
}
trap stop_server INT TERM EXIT

pick_free_port() {
    "${SERVER_PYTHON}" -c '
import random, socket
while True:
    p = random.randint(10000, 20000)
    with socket.socket() as s:
        try: s.bind(("127.0.0.1", p)); print(p); break
        except OSError: pass
'
}

wait_server_ready() {
    local port="$1" log_file="$2" start_ts
    start_ts="$(date +%s)"
    while true; do
        kill -0 "${SERVER_PID}" 2>/dev/null || { echo "Serveur crashé (${log_file})" >&2; tail -n 20 "${log_file}" >&2; exit 1; }
        "${SERVER_PYTHON}" -c "import socket,sys; socket.create_connection(('${HOST}', ${port}), timeout=2)" 2>/dev/null && return 0
        [ $(( $(date +%s) - start_ts )) -ge "${SERVER_TIMEOUT}" ] && { echo "Timeout serveur (${SERVER_TIMEOUT}s)" >&2; exit 1; }
        sleep 2
    done
}

run_perturb() {
    local name="$1" save_dir="$2"; shift 2
    echo "[eval] START ${name} (${NUM_TRIALS_PERTURB} ép./tâche)"
    "${LIBERO_PYTHON}" experiments/2_libero/run_libero_client_adaptive.py \
        --args.seed "${SEED}" --args.host "${HOST}" --args.port "${PORT}" \
        --args.task_suite_name libero_spatial --args.num_trials_per_task "${NUM_TRIALS_PERTURB}" \
        --args.pred_rot_type rot6d --args.use_depth --args.delta_action \
        --args.replan_steps 8 --args.adaptive_mode fixed \
        --args.depth_ratio_thresh 0.010 --args.cos_sim_thresh -0.10 --args.cooldown_steps 3 \
        "$@" --args.save_dir "${save_dir}" >"${save_dir}/console_output.log" 2>&1
    echo "[eval] DONE ${name}"
}

PORT="$(pick_free_port)"
SERVER_LOG="${OUT_DIR}/server_hilbert.log"
echo "Benchmark Option B v2 + Hilbert -> ${OUT_DIR} (port ${PORT})"
"${SERVER_PYTHON}" scripts/run_server_hilbert.py \
    --args.seed "${SEED}" --args.pretrained_path "${CKPT}" --args.num_denoise_steps 10 \
    --args.host "${HOST}" --args.port "${PORT}" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
wait_server_ready "${PORT}" "${SERVER_LOG}"
grep -E "\[HILBERT-ONLY\]" "${SERVER_LOG}" || true

echo "[eval] START Nominal (${NUM_TRIALS_NOMINAL} ép./tâche)"
"${LIBERO_PYTHON}" experiments/2_libero/run_libero_client.py \
    --args.seed "${SEED}" --args.host "${HOST}" --args.port "${PORT}" \
    --args.task_suite_name libero_spatial --args.num_trials_per_task "${NUM_TRIALS_NOMINAL}" \
    --args.pred_rot_type rot6d --args.use_depth --args.delta_action --args.replan_steps 8 \
    --args.save_dir "${OUT_DIR}/nominal" >"${OUT_DIR}/nominal/console_output.log" 2>&1
echo "[eval] DONE Nominal"

run_perturb "Object Shift 3.5 cm" "${OUT_DIR}/object_shift" --args.perturb_type object_shift --args.shift_mag 0.035
run_perturb "Action Noise std=0.85" "${OUT_DIR}/action_noise" --args.perturb_type action_noise --args.action_noise_std 0.85 --args.action_noise_duration 6
run_perturb "Combined 3.5 cm + std=0.60" "${OUT_DIR}/combined" --args.perturb_type combined --args.shift_mag 0.035 --args.action_noise_std 0.60 --args.action_noise_duration 6
stop_server

"${SERVER_PYTHON}" - "${OUT_DIR}" "${CKPT}" "${NUM_TRIALS_NOMINAL}" "${NUM_TRIALS_PERTURB}" <<'PYEOF'
import datetime, glob, json, re, sys
from pathlib import Path

out_dir, ckpt = Path(sys.argv[1]), sys.argv[2]
n_nom, n_pert = int(sys.argv[3]), int(sys.argv[4])
REFS = {
    "nominal":      ("Nominal",                     0.936, 0.984),
    "object_shift": ("Object Shift (3.5 cm)",       0.674, 0.760),
    "action_noise": ("Action Noise (std=0.85)",     0.816, 0.878),
    "combined":     ("Combined (3.5 cm + std=0.60)", 0.658, 0.722),
}

def parse_nominal(run_dir: Path):
    logs = sorted(glob.glob(str(run_dir / "libero_spatial-*.log")))
    if not logs: return None, None, {}
    txt = Path(logs[-1]).read_text(encoding="utf-8", errors="ignore")
    m_sr, m_ep = re.search(r"Total success rate:\s*([0-9.]+)", txt), re.search(r"Total episodes:\s*(\d+)", txt)
    per_task, cur_desc, tid = {}, "", 0
    for line in txt.splitlines():
        if m_t := re.match(r"Task:\s*(.+)", line.strip()): cur_desc = m_t.group(1).strip()
        if m_tsr := re.search(r"Current task success rate:\s*([0-9.]+)", line):
            per_task[str(tid)] = {"description": cur_desc, "success_rate": float(m_tsr.group(1))}
            tid += 1
    return (float(m_sr.group(1)) if m_sr else None), (int(m_ep.group(1)) if m_ep else None), per_task

def parse_adaptive(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "*_summary.json")))
    if not files: return None, None, {}
    d = json.loads(Path(files[-1]).read_text(encoding="utf-8"))
    return float(d["total_success_rate"]), int(d["total_episodes"]), {str(k): v for k, v in d.get("per_task", {}).items()}

results = {
    "nominal": parse_nominal(out_dir / "nominal"),
    "object_shift": parse_adaptive(out_dir / "object_shift"),
    "action_noise": parse_adaptive(out_dir / "action_noise"),
    "combined": parse_adaptive(out_dir / "combined"),
}
pct = lambda x: "—" if x is None else f"{x * 100:.1f}%"
delta = lambda a, b: "—" if (a is None or b is None) else f"{(a - b) * 100:+.1f} pts"

lines = [
    "# Benchmark Robustesse — Option B v2 + Hilbert seul (LIBERO-Spatial, Open-Loop k=8, seed=7)", "",
    f"- **Généré le** : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
    f"- **Checkpoint** : `{ckpt}` (`enc_patch_size=(128, 64, 32, 16, 32)`, sérialisation Hilbert seul)",
    f"- **Protocole** : Nominal = {n_nom} ép./tâche ({n_nom * 10} ép.) | Perturbations = {n_pert} ép./tâche ({n_pert * 10} ép./régime)", "",
    "## Tableau comparatif global", "",
    "| Régime | Baseline (`ckpt-32000`) | Ancienne Étape 1 (`ckpt-17040`) | **Option B v2 + Hilbert** | Épisodes | Δ vs Baseline | Δ vs Anc. E1 |",
    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for key, (label, base_sr, e1_sr) in REFS.items():
    sr, ep, _ = results[key]
    lines.append(f"| {label} | {pct(base_sr)} | {pct(e1_sr)} | **{pct(sr)}** | {ep or '—'} | {delta(sr, base_sr)} | {delta(sr, e1_sr)} |")

lines += [
    "", "## Détail par tâche (T0–T9)", "",
    "| Tâche | Description | Nominal | Object Shift (3.5 cm) | Action Noise (std=0.85) | Combined (3.5 cm + 0.60) |",
    "| :---: | :--- | :---: | :---: | :---: | :---: |",
]
for tid in sorted({t for _, _, pt in results.values() for t in pt} or {str(i) for i in range(10)}, key=int):
    desc = next((pt[tid].get("description", "") for _, _, pt in results.values() if tid in pt and pt[tid].get("description")), "")
    cells = [pct(results[k][2][tid]["success_rate"]) if tid in results[k][2] else "—" for k in ("nominal", "object_shift", "action_noise", "combined")]
    lines.append(f"| T{tid} | {desc} | " + " | ".join(cells) + " |")

report = "\n".join(lines) + "\n"
(out_dir / "robustness_summary.md").write_text(report, encoding="utf-8")
print("\n" + report)
PYEOF
