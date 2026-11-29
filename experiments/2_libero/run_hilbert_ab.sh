#!/usr/bin/env bash
# Mini-benchmark A/B : Natif (Z+Hilbert) vs Hilbert-seul sur Option B v2 (k=8, seed=7)
set -euo pipefail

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
OUT_DIR="${REPO_ROOT}/results/ab_hilbert_vs_native_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"/{hilbert_nominal_10x10,hilbert_shift_10x5,native_shift_10x5}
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

start_server() {
    local script="$1" port="$2" log_file="$3" start_ts
    "${SERVER_PYTHON}" "${script}" --args.seed "${SEED}" --args.pretrained_path "${CKPT}" \
        --args.num_denoise_steps 10 --args.host "${HOST}" --args.port "${port}" >"${log_file}" 2>&1 &
    SERVER_PID=$!
    start_ts="$(date +%s)"
    while true; do
        kill -0 "${SERVER_PID}" 2>/dev/null || { echo "Serveur crashé (${log_file})" >&2; exit 1; }
        "${SERVER_PYTHON}" -c "import socket; socket.create_connection(('${HOST}', ${port}), timeout=2)" 2>/dev/null && return 0
        [ $(( $(date +%s) - start_ts )) -ge "${SERVER_TIMEOUT}" ] && { echo "Timeout serveur" >&2; exit 1; }
        sleep 2
    done
}

run_shift() {
    local port="$1" save_dir="$2"
    "${LIBERO_PYTHON}" experiments/2_libero/run_libero_client_adaptive.py \
        --args.seed "${SEED}" --args.host "${HOST}" --args.port "${port}" \
        --args.task_suite_name libero_spatial --args.num_trials_per_task 5 \
        --args.pred_rot_type rot6d --args.use_depth --args.delta_action \
        --args.replan_steps 8 --args.adaptive_mode fixed \
        --args.perturb_type object_shift --args.shift_mag 0.035 \
        --args.depth_ratio_thresh 0.010 --args.cos_sim_thresh -0.10 --args.cooldown_steps 3 \
        --args.save_dir "${save_dir}" >"${save_dir}/console_output.log" 2>&1
}

PORT_H="$(pick_free_port)"
start_server "scripts/run_server_hilbert.py" "${PORT_H}" "${OUT_DIR}/server_hilbert.log"
"${LIBERO_PYTHON}" experiments/2_libero/run_libero_client.py \
    --args.seed "${SEED}" --args.host "${HOST}" --args.port "${PORT_H}" \
    --args.task_suite_name libero_spatial --args.num_trials_per_task 10 \
    --args.pred_rot_type rot6d --args.use_depth --args.delta_action --args.replan_steps 8 \
    --args.save_dir "${OUT_DIR}/hilbert_nominal_10x10" >"${OUT_DIR}/hilbert_nominal_10x10/console_output.log" 2>&1
run_shift "${PORT_H}" "${OUT_DIR}/hilbert_shift_10x5"
stop_server; sleep 2

PORT_N="$(pick_free_port)"
start_server "scripts/run_server.py" "${PORT_N}" "${OUT_DIR}/server_native.log"
run_shift "${PORT_N}" "${OUT_DIR}/native_shift_10x5"
stop_server

"${SERVER_PYTHON}" - "${OUT_DIR}" "${CKPT}" <<'PYEOF'
import glob, json, re, sys
from pathlib import Path

out_dir, ckpt = Path(sys.argv[1]), sys.argv[2]

def parse_nominal(d: Path):
    logs = sorted(glob.glob(str(d / "libero_spatial-*.log")))
    if not logs: return None, None, None
    txt = Path(logs[-1]).read_text(encoding="utf-8", errors="ignore")
    m_sr, m_ep = re.search(r"Total success rate:\s*([0-9.]+)", txt), re.search(r"Total episodes:\s*(\d+)", txt)
    if not m_sr or not m_ep: return None, None, None
    sr, ep = float(m_sr.group(1)), int(m_ep.group(1))
    return sr, int(round(sr * ep)), ep

def parse_adaptive(d: Path):
    files = sorted(glob.glob(str(d / "*_summary.json")))
    if not files: return None, None, None
    j = json.loads(Path(files[-1]).read_text(encoding="utf-8"))
    return float(j["total_success_rate"]), int(j["total_successes"]), int(j["total_episodes"])

h_nom = parse_nominal(out_dir / "hilbert_nominal_10x10")
n_sh = parse_adaptive(out_dir / "native_shift_10x5")
h_sh = parse_adaptive(out_dir / "hilbert_shift_10x5")
fmt_sr = lambda x: "—" if x is None else f"{x * 100:.1f}%"
fmt_cnt = lambda ok, ep: "—" if ok is None else f"{ok}/{ep}"
fmt_d = lambda a, b: "—" if (a is None or b is None) else f"{(a - b) * 100:+.1f} pts"

report = "\n".join([
    "# A/B Benchmark — Natif (Z + Hilbert) vs Hilbert-seul (Option B v2)", "",
    f"- **Checkpoint** : `{ckpt}`",
    "- **Fenêtres** : `enc_patch_size = (128, 64, 32, 16, 32)` | Open-Loop `k=8` | `seed=7`", "",
    "| Run | Régime | Sérialisation | Success Rate | Succès / Épisodes | Δ vs Natif |",
    "| :--- | :--- | :--- | :---: | :---: | :---: |",
    "| Référence Natif Nominal | Nominal | Z + Hilbert | **98.0%** | 490/500 | réf. |",
    f"| `hilbert_nominal_10x10` | Nominal | Hilbert seul | **{fmt_sr(h_nom[0])}** | {fmt_cnt(h_nom[1], h_nom[2])} | {fmt_d(h_nom[0], 0.980)} |",
    f"| `native_shift_10x5` | Object Shift (3.5 cm) | Z + Hilbert | **{fmt_sr(n_sh[0])}** | {fmt_cnt(n_sh[1], n_sh[2])} | réf. |",
    f"| `hilbert_shift_10x5` | Object Shift (3.5 cm) | Hilbert seul | **{fmt_sr(h_sh[0])}** | {fmt_cnt(h_sh[1], h_sh[2])} | {fmt_d(h_sh[0], n_sh[0])} |",
    "",
])
(out_dir / "ab_summary.md").write_text(report, encoding="utf-8")
print("\n" + report)
PYEOF
