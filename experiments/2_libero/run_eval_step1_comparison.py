"""Évaluation comparative homogène Étape 1 vs Baseline sur LIBERO-Spatial (Open-Loop k=8, sans adaptive/backtrack).

Phase 1 : Étape 1 (checkpoint-final-17040)  -> Nominal 50 ép./tâche + Object Shift / Action Noise / Combined 40 ép./tâche
Phase 2 : Baseline (checkpoint-32000)       -> Object Shift / Action Noise / Combined 40 ép./tâche (Nominal déjà évalué)

Calqué sur run_night_benchmark.py (mêmes régimes, mêmes flags client, mêmes seeds) et eval_libero.sh
(même commande serveur). Un serveur est démarré par phase puis arrêté proprement (même en cas d'erreur / Ctrl+C).
Bibliothèque standard uniquement. Lancer avec n'importe quel python (le serveur et les clients utilisent
leurs propres envs conda `pointact` / `libero`).

  python experiments/2_libero/run_eval_step1_comparison.py --smoke-test     # validation rapide
  python experiments/2_libero/run_eval_step1_comparison.py                  # run complet (~2900 épisodes)
"""

import argparse
import datetime
import glob
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CLIENT_SCRIPT = REPO_ROOT / "experiments" / "2_libero" / "run_libero_client_adaptive.py"
SERVER_SCRIPT = REPO_ROOT / "scripts" / "run_server.py"
ENVS = Path.home() / "miniconda3" / "envs"
EXP_DIR = REPO_ROOT / "storage/datasets/PointAct_exprs/libero/pointact"
EXP_PREFIX = (
    "VLAEncDec3DWithActionRegressionModel-concerto-data-libero-spatial-point-frontview-rot6d-image.frontview_"
)

MODELS = {
    "step1": {
        "label": "Étape 1",
        "ckpt": EXP_DIR / (EXP_PREFIX + "ck16_lr2e-5_gpu1_bs16_epoch10_langpool_pointca-freeze.vlm")
        / "checkpoint-final-17040",
    },
    "baseline": {
        "label": "Baseline",
        "ckpt": EXP_DIR / (EXP_PREFIX + "ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm") / "checkpoint-32000",
    },
}

# Mêmes définitions que REGIMES de run_night_benchmark.py ; "nominal" = 50 ép./tâche, sinon 40.
REGIMES = {
    "none": dict(label="Nominal", perturb_type="none", shift_mag=0.0, action_noise_std=0.0, action_noise_duration=6),
    "object_shift": dict(label="Object Shift (3.5 cm)", perturb_type="object_shift", shift_mag=0.035,
                         action_noise_std=0.0, action_noise_duration=6),
    "action_noise": dict(label="Action Noise (std=0.85)", perturb_type="action_noise", shift_mag=0.0,
                         action_noise_std=0.85, action_noise_duration=6),
    "combined": dict(label="Combined (3.5 cm + std=0.60)", perturb_type="combined", shift_mag=0.035,
                     action_noise_std=0.60, action_noise_duration=6),
}
# (modèle, régimes dans l'ordre d'exécution)
PHASES = [
    ("step1", ["none", "object_shift", "action_noise", "combined"]),
    ("baseline", ["object_shift", "action_noise", "combined"]),
]


# ----------------------------------------------------------------------------- utilitaires
class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, msg: str):
        line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def fmt_duration(seconds: float) -> str:
    h, rem = divmod(max(0, int(seconds)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def tcp_up(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


def pick_free_port(host: str) -> int:
    while True:  # comme eval_libero.sh : port aléatoire 10000-20000 non utilisé
        port = random.randint(10000, 20000)
        with socket.socket() as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue


def gpu_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=20)
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def find_summary(run_dir: Path):
    files = sorted(glob.glob(str(run_dir / "*_summary.json")))
    return Path(files[-1]) if files else None


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}"
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("SCRATCH", str(REPO_ROOT / "storage"))
    return env


# ----------------------------------------------------------------------------- serveur
def start_server(args, ckpt: Path, port: int, log_path: Path, log):
    cmd = [str(args.server_python), str(SERVER_SCRIPT),
           "--args.seed", str(args.seed),
           "--args.pretrained_path", str(ckpt),
           "--args.num_denoise_steps", str(args.num_denoise_steps),
           "--args.host", args.host, "--args.port", str(port)]
    log(f"Serveur : {' '.join(cmd)}")
    out = open(log_path, "w", encoding="utf-8")
    # nouveau groupe de processus : on peut tuer le serveur et ses éventuels enfants proprement
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=make_env(), stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)
    t0 = time.time()
    # run_server.py charge le modèle PUIS bind le socket : port joignable <=> serveur prêt.
    while not tcp_up(args.host, port):
        if proc.poll() is not None:
            raise RuntimeError(f"le serveur s'est arrêté (code={proc.returncode}), voir {log_path}")
        if time.time() - t0 > args.server_timeout:
            stop_server(proc, log)
            raise RuntimeError(f"serveur non prêt après {args.server_timeout}s, voir {log_path}")
        time.sleep(3)
    log(f"Serveur prêt (PID={proc.pid}, port={port}) après {fmt_duration(time.time() - t0)}")
    return proc


def stop_server(proc, log):
    if proc is None or proc.poll() is not None:
        return
    log(f"Arrêt du serveur (PID={proc.pid})...")
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait)
            break
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue
    log("Serveur arrêté.")


def wait_vram_released(before_mib, log, timeout: int = 120):
    now = gpu_used_mib()
    if before_mib is None or now is None:
        log("VRAM : nvidia-smi indisponible, vérification ignorée.")
        return
    t0 = time.time()
    while now > before_mib + 512 and time.time() - t0 < timeout:
        time.sleep(3)
        now = gpu_used_mib()
    status = "libérée" if now <= before_mib + 512 else "NON libérée (processus externe ?)"
    log(f"VRAM {status} : {now} MiB utilisés (avant serveur : {before_mib} MiB)")


# ----------------------------------------------------------------------------- client
def build_client_cmd(args, regime: dict, trials: int, port: int, run_dir: Path) -> list:
    # Mêmes flags que run_night_benchmark.build_command pour le mode open_loop_k8 (fixed, k=8, sans backtrack).
    # Pas de --args.save_video : la vidéo est désactivée par défaut dans le client (économie disque).
    return [
        str(args.libero_python), str(CLIENT_SCRIPT),
        "--args.seed", str(args.seed),
        "--args.host", args.host,
        "--args.port", str(port),
        "--args.task_suite_name", "libero_spatial",
        "--args.task_ids", args.task_ids,
        "--args.num_trials_per_task", str(trials),
        "--args.pred_rot_type", "rot6d",
        "--args.use_depth",
        "--args.delta_action",
        "--args.replan_steps", "8",
        "--args.adaptive_mode", "fixed",
        "--args.perturb_type", regime["perturb_type"],
        "--args.shift_mag", str(regime["shift_mag"]),
        "--args.action_noise_std", str(regime["action_noise_std"]),
        "--args.action_noise_duration", str(regime["action_noise_duration"]),
        "--args.depth_ratio_thresh", "0.010",
        "--args.cos_sim_thresh", "-0.10",
        "--args.cooldown_steps", "3",
        "--args.save_dir", str(run_dir),
    ]


def last_task_line(run_dir: Path):
    """Dernière ligne 'Task N SR: ...' du log propre du client (suivi en direct)."""
    last = None
    for fp in glob.glob(str(run_dir / "libero_spatial_*.log")):
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("Task ") and "SR:" in line:
                    last = line.strip()
    return last


def run_client(cmd, run_dir: Path, log, heartbeat: int = 120) -> int:
    console = run_dir / "console_output.log"
    with open(console, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=make_env(), stdout=out, stderr=subprocess.STDOUT)
        seen = None
        try:
            while True:
                try:
                    return proc.wait(timeout=heartbeat)
                except subprocess.TimeoutExpired:
                    line = last_task_line(run_dir)
                    if line and line != seen:
                        seen = line
                        log(f"    ... {line}")
        except BaseException:  # Ctrl+C / SIGTERM : ne laisse pas de client orphelin
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise


# ----------------------------------------------------------------------------- rapport
def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def write_report(out_dir: Path, args, n_tasks: int):
    res = {m: {} for m in MODELS}
    for m in MODELS:
        for r in REGIMES:
            sp = find_summary(out_dir / m / r)
            if sp:
                res[m][r] = load_json(sp)

    def sr(m, r):
        return res[m][r]["total_success_rate"] if r in res[m] else None

    lines = [
        "# Étape 1 vs Baseline — LIBERO-Spatial (Open-Loop k=8, sans adaptive horizon ni backtrack)\n",
        f"Seed {args.seed} | tâches {args.task_ids} | généré le {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n",
        "## Tableau comparatif\n",
        "| Régime | Étape 1 SR | Baseline SR | Δ (pts) | Appels/ép E1 | Appels/ép Base | Épisodes E1 / Base |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    ref_note = False
    json_out = {}
    for r, reg in REGIMES.items():
        s1, sb = sr("step1", r), sr("baseline", r)
        base_txt = pct(sb)
        if sb is None and r == "none" and args.baseline_nominal_sr is not None:
            sb, base_txt, ref_note = args.baseline_nominal_sr, f"{args.baseline_nominal_sr * 100:.1f}%*", True
        delta = "—" if (s1 is None or sb is None) else f"{(s1 - sb) * 100:+.1f}"
        calls = lambda m: f"{res[m][r]['avg_server_calls_per_episode']:.1f}" if r in res[m] else "—"
        eps = lambda m: str(res[m][r]["total_episodes"]) if r in res[m] else "—"
        lines.append(f"| {reg['label']} | **{pct(s1)}** | **{base_txt}** | {delta} | {calls('step1')} | "
                     f"{calls('baseline')} | {eps('step1')} / {eps('baseline')} |")
        json_out[r] = {"step1_sr": s1, "baseline_sr": sb}
    if ref_note:
        lines.append(f"\n\\* Baseline Nominal : valeur de référence déjà évaluée (500 ép.), non refaite ici.")

    lines.append("\n## Détail par tâche (taux de succès)\n")
    for r, reg in REGIMES.items():
        if r not in res["step1"] and r not in res["baseline"]:
            continue
        lines += [f"### {reg['label']}\n", "| Tâche | Description | Étape 1 | Baseline |", "| :---: | :--- | :---: | :---: |"]
        pt = {m: res[m][r].get("per_task", {}) for m in MODELS if r in res[m]}
        for tid in sorted({t for d in pt.values() for t in d}, key=int):
            desc = next((d[tid]["description"] for d in pt.values() if tid in d), "")
            cell = lambda m: pct(pt[m][tid]["success_rate"]) if m in pt and tid in pt[m] else "—"
            lines.append(f"| {tid} | {desc} | {cell('step1')} | {cell('baseline')} |")
        lines.append("")
    (out_dir / "comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2)


# ----------------------------------------------------------------------------- orchestration
def preflight(args):
    errors = []
    for key, m in MODELS.items():
        if not (m["ckpt"] / "config.json").exists():
            errors.append(f"checkpoint {key} introuvable : {m['ckpt']}")
    for p in (args.server_python, args.libero_python, CLIENT_SCRIPT, SERVER_SCRIPT):
        if not Path(p).exists():
            errors.append(f"fichier introuvable : {p}")
    return errors


def main():
    ap = argparse.ArgumentParser(description="Évaluation comparative Étape 1 vs Baseline (LIBERO-Spatial, k=8)")
    ap.add_argument("--smoke-test", action="store_true", help="1 épisode/tâche sur 2 tâches (0,1), dossier SMOKE séparé")
    ap.add_argument("--dry-run", action="store_true", help="vérifie tout et affiche le plan, ne lance rien")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="dossier de sortie (par défaut : nouveau results/step1_vs_baseline_<date>) ; "
                         "le réutiliser pour reprendre un run interrompu (régimes terminés ignorés)")
    ap.add_argument("--task-ids", default=None, help="défaut : 0..9 (0,1 en smoke-test)")
    ap.add_argument("--episodes-nominal", type=int, default=50)
    ap.add_argument("--episodes-perturbed", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--num-denoise-steps", type=int, default=10)
    ap.add_argument("--server-timeout", type=int, default=900, help="attente max (s) du chargement du serveur")
    ap.add_argument("--server-python", type=Path, default=ENVS / "pointact" / "bin" / "python")
    ap.add_argument("--libero-python", type=Path, default=ENVS / "libero" / "bin" / "python")
    ap.add_argument("--baseline-nominal-sr", type=float, default=0.936,
                    help="SR Nominal de la baseline déjà évaluée (93.6%% sur 500 ép.), affiché comme référence")
    args = ap.parse_args()

    if args.task_ids is None:
        args.task_ids = "0,1" if args.smoke_test else "0,1,2,3,4,5,6,7,8,9"
    n_tasks = len([t for t in args.task_ids.split(",") if t.strip()])
    n_nominal, n_pert = (1, 1) if args.smoke_test else (args.episodes_nominal, args.episodes_perturbed)
    assert max(n_nominal, n_pert) <= 50, "LIBERO fournit 50 états initiaux par tâche"

    if args.out_dir is None:
        tag = "step1_vs_baseline" + ("_SMOKE" if args.smoke_test else "")
        args.out_dir = REPO_ROOT / "results" / f"{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(args.out_dir / "eval_step1_comparison.log")

    errors = preflight(args)
    if errors:
        for e in errors:
            log(f"ERREUR : {e}")
        sys.exit(1)

    plan = [(m, r) for m, regs in PHASES for r in regs]
    trials_of = lambda r: n_nominal if r == "none" else n_pert
    total_eps = sum(trials_of(r) * n_tasks for _, r in plan)
    log("=" * 72)
    log(f"ÉVAL Étape 1 vs Baseline | {len(plan)} runs | {total_eps} épisodes | tasks={args.task_ids} | "
        f"seed={args.seed} | k=8 open-loop{' | SMOKE-TEST' if args.smoke_test else ''}")
    for key, m in MODELS.items():
        log(f"  {key:<9}: {m['ckpt']}")
    log(f"Sortie : {args.out_dir}")
    log("=" * 72)

    if args.dry_run:
        for i, (m, r) in enumerate(plan, 1):
            cmd = build_client_cmd(args, REGIMES[r], trials_of(r), 0, args.out_dir / m / r)
            log(f"[{i}/{len(plan)}] {m}/{r} : {trials_of(r)} ép./tâche\n    " + " ".join(cmd))
        log("DRY-RUN : rien n'a été lancé.")
        return

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    t_global, run_time, eps_done_session, eps_done_total, idx = time.time(), 0.0, 0, 0, 0
    try:
        for model_key, regimes in PHASES:
            phase_dir = args.out_dir / model_key
            phase_dir.mkdir(parents=True, exist_ok=True)
            pending = []
            for r in regimes:
                idx += 1
                sp = find_summary(phase_dir / r)
                if sp:
                    eps_done_total += trials_of(r) * n_tasks
                    log(f"[{idx}/{len(plan)}] SKIP (déjà fait) {model_key}/{r} -> "
                        f"SR={pct(load_json(sp)['total_success_rate'])}")
                else:
                    pending.append((idx, r))
            if not pending:
                continue

            log(f"----- PHASE {MODELS[model_key]['label'].upper()} ({model_key}) : "
                f"{len(pending)} régime(s) à lancer -----")
            vram_before, server, port = gpu_used_mib(), None, pick_free_port(args.host)
            try:
                server = start_server(args, MODELS[model_key]["ckpt"], port, phase_dir / "server.log", log)
                for i, r in pending:
                    run_dir = phase_dir / r
                    run_dir.mkdir(parents=True, exist_ok=True)
                    n_eps = trials_of(r) * n_tasks
                    if server.poll() is not None:
                        raise RuntimeError(f"serveur arrêté de façon inattendue (code={server.returncode})")
                    log(f"[{i}/{len(plan)}] START {model_key}/{r} ({trials_of(r)} ép./tâche = {n_eps} ép.)")
                    t0 = time.time()
                    rc = run_client(build_client_cmd(args, REGIMES[r], trials_of(r), port, run_dir), run_dir, log)
                    dur = time.time() - t0
                    sp = find_summary(run_dir)
                    if rc != 0 or sp is None:
                        log(f"[{i}/{len(plan)}] ÉCHEC {model_key}/{r} (code={rc}) après {fmt_duration(dur)} "
                            f"-> voir {run_dir / 'console_output.log'}")
                        eps_done_total += n_eps
                    else:
                        d = load_json(sp)
                        run_time, eps_done_session = run_time + dur, eps_done_session + n_eps
                        eps_done_total += n_eps
                        log(f"[{i}/{len(plan)}] DONE {model_key}/{r} en {fmt_duration(dur)} | "
                            f"SR={pct(d['total_success_rate'])} | calls/ep={d['avg_server_calls_per_episode']:.1f}")
                    write_report(args.out_dir, args, n_tasks)  # sauvegarde au fil de l'eau
                    eta = (run_time / eps_done_session) * (total_eps - eps_done_total) if eps_done_session else None
                    log(f"Progression : {eps_done_total}/{total_eps} ép. | écoulé {fmt_duration(time.time() - t_global)} | "
                        f"ETA {fmt_duration(eta) if eta is not None else 'n/a'}")
            except Exception:
                log("ERREUR dans la phase " + model_key + " :\n" + traceback.format_exc())
            finally:
                stop_server(server, log)
                wait_vram_released(vram_before, log)
    except KeyboardInterrupt:
        log("INTERRUPTION (Ctrl+C / SIGTERM) : serveur et client arrêtés. Relancer avec --out-dir pour reprendre.")
        write_report(args.out_dir, args, n_tasks)
        sys.exit(130)

    write_report(args.out_dir, args, n_tasks)
    log("=" * 72)
    log(f"TERMINÉ en {fmt_duration(time.time() - t_global)} | récapitulatif : {args.out_dir / 'comparison_summary.md'}")
    log("=" * 72)


if __name__ == "__main__":
    main()
