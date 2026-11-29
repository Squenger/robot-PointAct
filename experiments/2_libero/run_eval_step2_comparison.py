"""Évaluation comparative 3 modèles (Baseline | Étape 1 | Étape 2) sur LIBERO-Spatial (Open-Loop k=8, seed 7).

Ne refait PAS les régimes déjà évalués dans results/step1_vs_baseline_20261126_164746 (chargés comme référence).
7 runs seulement :
  Phase 1 : Étape 2 (checkpoint-final-* détecté)  -> Nominal, Object Shift, Action Noise, Combined, Point Occlusion 3D
  Phase 2 : Étape 1 (checkpoint-final-17040)      -> Point Occlusion 3D
  Phase 3 : Baseline (checkpoint-32000)           -> Point Occlusion 3D
Sortie : <out-dir>/comparison_summary_3way.md + .json (mis à jour après chaque run).

Réutilise les fonctions de run_eval_step1_comparison.py (serveur/VRAM/client/suivi). Bibliothèque standard uniquement.

  python experiments/2_libero/run_eval_step2_comparison.py --dry-run
  python experiments/2_libero/run_eval_step2_comparison.py --smoke-test
  python experiments/2_libero/run_eval_step2_comparison.py
  python experiments/2_libero/run_eval_step2_comparison.py --out-dir results/<dossier existant>   # reprise
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_eval_step1_comparison import (  # noqa: E402  (fonctions éprouvées, mêmes flags client/serveur)
    CLIENT_SCRIPT, ENVS, EXP_DIR, EXP_PREFIX, REPO_ROOT, SERVER_SCRIPT, Logger, find_summary, fmt_duration,
    gpu_used_mib, last_task_line, load_json, make_env, pct, pick_free_port, run_client, start_server, stop_server,
    tcp_up, wait_vram_released,
)

STEP2_RUN_DIR = EXP_DIR / (EXP_PREFIX + "ck16_lr1e-5_gpu1_bs16_epoch6_langpool_pointca_pdrop-freeze.vlm")
DEFAULT_REFERENCE = REPO_ROOT / "results" / "step1_vs_baseline_20261126_164746"
BASELINE_NOMINAL_LOG = (
    EXP_DIR / (EXP_PREFIX + "ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm") / "results" / "checkpoint-32000"
    / "libero_spatial-2026-11-20-09-57-54.log"
)

MODELS = {  # ordre = colonnes du rapport
    "baseline": {"label": "Baseline", "ckpt": EXP_DIR / (EXP_PREFIX + "ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm")
                 / "checkpoint-32000"},
    "step1": {"label": "Étape 1", "ckpt": EXP_DIR / (EXP_PREFIX + "ck16_lr2e-5_gpu1_bs16_epoch10_langpool_pointca-freeze.vlm")
              / "checkpoint-final-17040"},
    "step2": {"label": "Étape 2", "ckpt": None},  # détecté (ou --step2-ckpt)
}
REGIMES = {  # mêmes définitions que run_eval_step1_comparison.py (+ point_occlusion)
    "none": dict(label="Nominal", perturb_type="none", shift_mag=0.0, action_noise_std=0.0, action_noise_duration=6),
    "object_shift": dict(label="Object Shift (3.5 cm)", perturb_type="object_shift", shift_mag=0.035,
                         action_noise_std=0.0, action_noise_duration=6),
    "action_noise": dict(label="Action Noise (std=0.85)", perturb_type="action_noise", shift_mag=0.0,
                         action_noise_std=0.85, action_noise_duration=6),
    "combined": dict(label="Combined (3.5 cm + std=0.60)", perturb_type="combined", shift_mag=0.035,
                     action_noise_std=0.60, action_noise_duration=6),
    "point_occlusion": dict(label="Point Occlusion 3D", perturb_type="point_occlusion", shift_mag=0.0,
                            action_noise_std=0.0, action_noise_duration=6),
}
PHASES = [  # (modèle, régimes à lancer)
    ("step2", ["none", "object_shift", "action_noise", "combined", "point_occlusion"]),
    ("step1", ["point_occlusion"]),
    ("baseline", ["point_occlusion"]),
]
FOCUS_TASKS = ("4", "5")  # tâches difficiles mises en avant


# ----------------------------------------------------------------------------- Étape 2 / référence
def detect_step2_ckpt(user: Path | None) -> Path | None:
    """--step2-ckpt (dossier checkpoint OU dossier de run) sinon checkpoint-final-<N> le plus récent du run Étape 2."""
    base = Path(user) if user else STEP2_RUN_DIR
    if (base / "config.json").exists():
        return base
    finals = [p for p in base.glob("checkpoint-final-*") if (p / "config.json").exists()
              and p.name.rsplit("-", 1)[-1].isdigit()]
    return max(finals, key=lambda p: int(p.name.rsplit("-", 1)[-1])) if finals else None


def parse_nominal_log(path: Path) -> dict:
    """per-task SR du log baseline nominal ('Current task success rate: x' dans l'ordre des tâches)."""
    per_task = {}
    if not path.exists():
        return per_task
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"Current task success rate:\s*([0-9.]+)", line)
        if m:
            per_task[str(len(per_task))] = {"success_rate": float(m.group(1))}
    return per_task


class Results:
    """SR / per-task par (modèle, régime) : out-dir d'abord, sinon run de référence (Étape 1 vs Baseline)."""

    def __init__(self, out_dir: Path, reference_dir: Path | None, nominal_log: Path):
        self.out_dir, self.ref_dir = out_dir, reference_dir
        self.ref_json = {}
        if reference_dir and (reference_dir / "comparison_summary.json").exists():
            self.ref_json = load_json(reference_dir / "comparison_summary.json")
        self.nominal_pt = parse_nominal_log(nominal_log)

    def get(self, model: str, regime: str):
        sp = find_summary(self.out_dir / model / regime)
        if sp:
            return {**load_json(sp), "source": "new"}
        if self.ref_dir and model in ("step1", "baseline"):
            sp = find_summary(self.ref_dir / model / regime)
            if sp:
                return {**load_json(sp), "source": "ref"}
            sr = self.ref_json.get(regime, {}).get(f"{model}_sr")
            if sr is not None:  # ex. Baseline Nominal : valeur de référence (500 ép.) + per-task depuis le log
                return {"total_success_rate": sr, "total_episodes": 500, "source": "ref",
                        "per_task": self.nominal_pt if (model, regime) == ("baseline", "none") else {}}
        return None


# ----------------------------------------------------------------------------- client
def build_client_cmd(args, regime_key: str, trials: int, port: int, run_dir: Path) -> list:
    reg = REGIMES[regime_key]
    cmd = [
        str(args.libero_python), str(CLIENT_SCRIPT),
        "--args.seed", str(args.seed), "--args.host", args.host, "--args.port", str(port),
        "--args.task_suite_name", "libero_spatial", "--args.task_ids", args.task_ids,
        "--args.num_trials_per_task", str(trials), "--args.pred_rot_type", "rot6d",
        "--args.use_depth", "--args.delta_action",
        "--args.replan_steps", "8", "--args.adaptive_mode", "fixed",  # Open-Loop k=8 (comme l'Étape 1 vs Baseline)
        "--args.perturb_type", reg["perturb_type"], "--args.shift_mag", str(reg["shift_mag"]),
        "--args.action_noise_std", str(reg["action_noise_std"]),
        "--args.action_noise_duration", str(reg["action_noise_duration"]),
        "--args.depth_ratio_thresh", "0.010", "--args.cos_sim_thresh", "-0.10", "--args.cooldown_steps", "3",
        "--args.save_dir", str(run_dir),
    ]
    if regime_key == "point_occlusion":  # flags ajoutés uniquement pour ce régime : les 4 autres = commandes identiques
        cmd += ["--args.point_occlusion_radius", str(args.occlusion_radius),
                "--args.point_occlusion_spheres", str(args.occlusion_spheres)]
    return cmd  # pas de --args.save_video : vidéo désactivée par défaut


# ----------------------------------------------------------------------------- rapport
def delta(a, b):
    return None if a is None or b is None else (a - b) * 100


def fmt_delta(d):
    return "—" if d is None else f"{d:+.1f}"


def write_report(out_dir: Path, args, res: Results, regimes_label: dict, n_tasks: int):
    models = list(MODELS)
    data = {r: {m: res.get(m, r) for m in models} for r in REGIMES}
    sr = lambda r, m: data[r][m]["total_success_rate"] if data[r][m] else None
    mark = lambda r, m: "†" if data[r][m] and data[r][m]["source"] == "ref" else ""
    cell = lambda r, m: "—" if sr(r, m) is None else f"{sr(r, m) * 100:.1f}%{mark(r, m)}"

    L = [
        "# Baseline vs Étape 1 vs Étape 2 — LIBERO-Spatial (Open-Loop k=8, sans adaptive horizon ni backtrack)\n",
        f"Seed {args.seed} | tâches {args.task_ids} | généré le {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n",
        f"Baseline = `{MODELS['baseline']['ckpt'].name}` · Étape 1 (LangPool + Gated PointCA) = "
        f"`{MODELS['step1']['ckpt'].name}` · Étape 2 (+ Semantic Point-Dropout) = "
        f"`{MODELS['step2']['ckpt'].name if MODELS['step2']['ckpt'] else 'non détecté'}`\n",
        "## Tableau comparatif (taux de succès)\n",
        "| Régime | Baseline | Étape 1 | Étape 2 | Δ (E2 vs E1) | Δ (E2 vs Base) | Épisodes Base / E1 / E2 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    js = {}
    for r in REGIMES:
        eps = " / ".join(str(data[r][m]["total_episodes"]) if data[r][m] else "—" for m in models)
        d21, d2b = delta(sr(r, "step2"), sr(r, "step1")), delta(sr(r, "step2"), sr(r, "baseline"))
        L.append(f"| {regimes_label[r]} | {cell(r, 'baseline')} | {cell(r, 'step1')} | **{cell(r, 'step2')}** | "
                 f"{fmt_delta(d21)} | {fmt_delta(d2b)} | {eps} |")
        js[r] = {
            "label": regimes_label[r],
            **{f"{m}_sr": sr(r, m) for m in models},
            "delta_e2_vs_e1_pts": d21, "delta_e2_vs_base_pts": d2b,
            "episodes": {m: (data[r][m]["total_episodes"] if data[r][m] else None) for m in models},
            "source": {m: (data[r][m]["source"] if data[r][m] else None) for m in models},
            "per_task": {},
        }
    L.append("\n† valeur reprise du run de référence `" + (args.reference_dir.name if args.reference_dir else "—")
             + "` (non refaite). Baseline Nominal : 500 ép. évalués auparavant.")
    occ = [data["point_occlusion"][m] for m in models if data["point_occlusion"][m]
           and "point_occlusion" in data["point_occlusion"][m]]
    if occ:
        o = occ[0]["point_occlusion"]
        L.append(f"\nPoint Occlusion 3D : rayon {o['radius']} m, 1..{o['max_spheres']} sphère(s) par appel serveur, "
                 f"centres au-dessus de la table, RGB 2D intact ; ≈{o['avg_removed_fraction'] * 100:.1f}% des voxels "
                 f"(1 cm) de la caméra front masqués en moyenne (seed identique pour les 3 modèles).")

    L += ["\n## Focus tâches 4 (tiroir) et 5 (ramequin) — Étape 1 → Étape 2\n",
          "| Régime | T4 Base | T4 E1 | T4 E2 | T5 Base | T5 E1 | T5 E2 |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    pt = lambda r, m, t: (data[r][m].get("per_task", {}).get(t, {}).get("success_rate") if data[r][m] else None)
    for r in REGIMES:
        cells = [pct(pt(r, m, t)) for t in FOCUS_TASKS for m in models]
        L.append(f"| {regimes_label[r]} | " + " | ".join(cells) + " |")

    L.append("\n## Détail par tâche (taux de succès)\n")
    for r in REGIMES:
        if not any(data[r][m] for m in models):
            continue
        L += [f"### {regimes_label[r]}\n", "| Tâche | Description | Baseline | Étape 1 | Étape 2 | Δ (E2 vs E1) |",
              "| :---: | :--- | :---: | :---: | :---: | :---: |"]
        tids = sorted({t for m in models if data[r][m] for t in data[r][m].get("per_task", {})}, key=int)
        for t in tids:
            desc = next((data[r][m]["per_task"][t].get("description", "") for m in models
                         if data[r][m] and t in data[r][m].get("per_task", {})
                         and data[r][m]["per_task"][t].get("description")), "")
            v = {m: pt(r, m, t) for m in models}
            d = delta(v["step2"], v["step1"])
            star = "★ " if t in FOCUS_TASKS else ""
            L.append(f"| {star}{t} | {desc} | {pct(v['baseline'])} | {pct(v['step1'])} | **{pct(v['step2'])}** | {fmt_delta(d)} |")
            js[r]["per_task"][t] = {**{m: v[m] for m in models}, "delta_e2_vs_e1_pts": d}
        L.append("")
    (out_dir / "comparison_summary_3way.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(out_dir / "comparison_summary_3way.json", "w", encoding="utf-8") as f:
        json.dump(js, f, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------------------- orchestration
class PrintLog:  # dry-run : aucun fichier/dossier créé
    def __call__(self, msg):
        print(msg, flush=True)


def preflight(args):
    """-> (erreurs bloquantes pour un vrai run). Les modèles/fichiers manquants + GPU occupé."""
    errors = []
    for key, m in MODELS.items():
        if m["ckpt"] is None:
            errors.append(f"checkpoint {key} introuvable (entraînement en cours ? sinon --step2-ckpt) : "
                          f"cherché checkpoint-final-* dans {args.step2_ckpt or STEP2_RUN_DIR}")
        elif not (m["ckpt"] / "config.json").exists():
            errors.append(f"checkpoint {key} introuvable : {m['ckpt']}")
    for p in (args.server_python, args.libero_python, CLIENT_SCRIPT, SERVER_SCRIPT):
        if not Path(p).exists():
            errors.append(f"fichier introuvable : {p}")
    used = gpu_used_mib()
    if used is not None and used > args.gpu_busy_mib and not args.ignore_gpu_busy:
        errors.append(f"GPU occupé ({used} MiB utilisés > {args.gpu_busy_mib}) : entraînement en cours ? "
                      "attendre la fin ou --ignore-gpu-busy")
    return errors


def sec_per_episode(res: Results):
    """Durée moyenne mesurée par épisode dans le run de référence (pour l'ETA du plan)."""
    tot_t = tot_e = 0
    for m in ("step1", "baseline"):
        for r in ("object_shift", "action_noise", "combined"):
            d = res.get(m, r)
            if d and d.get("wall_time_sec"):
                tot_t, tot_e = tot_t + d["wall_time_sec"], tot_e + d["total_episodes"]
    return tot_t / tot_e if tot_e else None


def main():
    ap = argparse.ArgumentParser(description="Évaluation 3-way Baseline | Étape 1 | Étape 2 (LIBERO-Spatial, k=8)")
    ap.add_argument("--smoke-test", action="store_true", help="1 épisode/tâche sur 2 tâches (0,1), dossier SMOKE séparé")
    ap.add_argument("--dry-run", action="store_true", help="vérifie tout et affiche le plan/commandes, ne lance rien")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="dossier de sortie (défaut : nouveau results/step2_comparison_<date>) ; le réutiliser pour reprendre")
    ap.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE,
                    help="run Étape 1 vs Baseline déjà évalué (régimes non refaits, chargés comme référence)")
    ap.add_argument("--baseline-nominal-log", type=Path, default=BASELINE_NOMINAL_LOG)
    ap.add_argument("--step2-ckpt", type=Path, default=None,
                    help="checkpoint Étape 2 (dossier checkpoint, ou dossier de run -> checkpoint-final-* le plus récent). "
                         "Défaut : détecté dans le dossier _langpool_pointca_pdrop-freeze.vlm")
    ap.add_argument("--task-ids", default=None, help="défaut : 0..9 (0,1 en smoke-test)")
    ap.add_argument("--episodes-nominal", type=int, default=50, help="ép./tâche Nominal (protocole papier : 50)")
    ap.add_argument("--perturb-episodes", "--episodes-perturbed", dest="perturb_episodes", type=int, default=50,
                    help="ép./tâche Object Shift / Action Noise / Combined (défaut 50 = mêmes 500 ép. que la référence)")
    ap.add_argument("--occlusion-episodes", type=int, default=40, help="ép./tâche Point Occlusion 3D (30-40 conseillé)")
    ap.add_argument("--occlusion-radius", type=float, default=0.07, help="rayon des sphères d'occlusion (m)")
    ap.add_argument("--occlusion-spheres", type=int, default=2, help="1..N sphères par appel serveur")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--num-denoise-steps", type=int, default=10)
    ap.add_argument("--server-timeout", type=int, default=900)
    ap.add_argument("--server-python", type=Path, default=ENVS / "pointact" / "bin" / "python")
    ap.add_argument("--libero-python", type=Path, default=ENVS / "libero" / "bin" / "python")
    ap.add_argument("--gpu-busy-mib", type=int, default=2048, help="seuil VRAM au-dessus duquel on refuse de démarrer")
    ap.add_argument("--ignore-gpu-busy", action="store_true")
    args = ap.parse_args()

    if args.task_ids is None:
        args.task_ids = "0,1" if args.smoke_test else "0,1,2,3,4,5,6,7,8,9"
    n_tasks = len([t for t in args.task_ids.split(",") if t.strip()])
    n_eps = {"none": args.episodes_nominal, "object_shift": args.perturb_episodes, "action_noise": args.perturb_episodes,
             "combined": args.perturb_episodes, "point_occlusion": args.occlusion_episodes}
    if args.smoke_test:
        n_eps = {r: 1 for r in n_eps}
    assert max(n_eps.values()) <= 50, "LIBERO fournit 50 états initiaux par tâche"
    trials_of = lambda r: n_eps[r]
    MODELS["step2"]["ckpt"] = detect_step2_ckpt(args.step2_ckpt)

    regimes_label = {r: v["label"] for r, v in REGIMES.items()}
    regimes_label["point_occlusion"] = (f"Point Occlusion 3D (r={args.occlusion_radius * 100:g} cm, "
                                        f"≤{args.occlusion_spheres} sph.)")

    if args.out_dir is None:
        tag = "step2_comparison" + ("_SMOKE" if args.smoke_test else "")
        args.out_dir = REPO_ROOT / "results" / f"{tag}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    if not args.reference_dir.exists():
        print(f"AVERTISSEMENT : dossier de référence introuvable ({args.reference_dir}) : colonnes de référence vides")
        args.reference_dir = None
    if args.dry_run:
        log = PrintLog()
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        log = Logger(args.out_dir / "eval_step2_comparison.log")
    res = Results(args.out_dir, args.reference_dir, args.baseline_nominal_log)

    errors = preflight(args)
    if errors and not args.dry_run:
        for e in errors:
            log(f"ERREUR : {e}")
        sys.exit(1)

    plan = [(m, r) for m, regs in PHASES for r in regs]
    total_eps = sum(trials_of(r) * n_tasks for _, r in plan)
    spe = sec_per_episode(res)
    log("=" * 72)
    log(f"ÉVAL 3-way Baseline | Étape 1 | Étape 2 | {len(plan)} runs | {total_eps} épisodes | tasks={args.task_ids} | "
        f"seed={args.seed} | k=8 open-loop{' | SMOKE-TEST' if args.smoke_test else ''}")
    for key, m in MODELS.items():
        log(f"  {key:<9}: {m['ckpt'] if m['ckpt'] else '<NON DÉTECTÉ>'}")
    log(f"  référence: {args.reference_dir} (SR/per-task chargés, non refaits)")
    log(f"  épisodes/tâche : nominal={n_eps['none']} perturbés={n_eps['object_shift']} occlusion={n_eps['point_occlusion']}"
        f" | occlusion r={args.occlusion_radius} m, ≤{args.occlusion_spheres} sphères")
    if spe:
        log(f"  ETA indicatif : ~{fmt_duration(spe * total_eps)} (≈{spe:.1f} s/ép. mesuré sur la référence) + 3 chargements serveur")
    log(f"Sortie : {args.out_dir}")
    log("=" * 72)

    if args.dry_run:
        for i, (m, r) in enumerate(plan, 1):
            log(f"[{i}/{len(plan)}] {m}/{r} : {trials_of(r)} ép./tâche\n    "
                + " ".join(build_client_cmd(args, r, trials_of(r), 0, args.out_dir / m / r)))
        for e in errors:
            log(f"BLOQUANT pour un vrai run : {e}")
        log("DRY-RUN : rien n'a été lancé." + ("" if not errors else f" ({len(errors)} point(s) bloquant(s) ci-dessus)"))
        return

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    t_global, run_time, eps_session, eps_total, idx = time.time(), 0.0, 0, 0, 0
    try:
        for model_key, regimes in PHASES:
            phase_dir = args.out_dir / model_key
            phase_dir.mkdir(parents=True, exist_ok=True)
            pending = []
            for r in regimes:
                idx += 1
                sp = find_summary(phase_dir / r)
                if sp:
                    eps_total += trials_of(r) * n_tasks
                    log(f"[{idx}/{len(plan)}] SKIP (déjà fait) {model_key}/{r} -> SR={pct(load_json(sp)['total_success_rate'])}")
                else:
                    pending.append((idx, r))
            if not pending:
                continue
            log(f"----- PHASE {MODELS[model_key]['label'].upper()} ({model_key}) : {len(pending)} régime(s) à lancer -----")
            vram_before, server, port = gpu_used_mib(), None, pick_free_port(args.host)
            try:
                server = start_server(args, MODELS[model_key]["ckpt"], port, phase_dir / "server.log", log)
                for i, r in pending:
                    run_dir = phase_dir / r
                    run_dir.mkdir(parents=True, exist_ok=True)
                    n = trials_of(r) * n_tasks
                    if server.poll() is not None:
                        raise RuntimeError(f"serveur arrêté de façon inattendue (code={server.returncode})")
                    log(f"[{i}/{len(plan)}] START {model_key}/{r} ({trials_of(r)} ép./tâche = {n} ép.)")
                    t0 = time.time()
                    rc = run_client(build_client_cmd(args, r, trials_of(r), port, run_dir), run_dir, log)
                    dur, sp = time.time() - t0, find_summary(run_dir)
                    eps_total += n
                    if rc != 0 or sp is None:
                        log(f"[{i}/{len(plan)}] ÉCHEC {model_key}/{r} (code={rc}) après {fmt_duration(dur)} "
                            f"-> voir {run_dir / 'console_output.log'}")
                    else:
                        d = load_json(sp)
                        run_time, eps_session = run_time + dur, eps_session + n
                        log(f"[{i}/{len(plan)}] DONE {model_key}/{r} en {fmt_duration(dur)} | "
                            f"SR={pct(d['total_success_rate'])} | calls/ep={d['avg_server_calls_per_episode']:.1f}")
                    write_report(args.out_dir, args, res, regimes_label, n_tasks)  # sauvegarde au fil de l'eau
                    eta = (run_time / eps_session) * (total_eps - eps_total) if eps_session else None
                    log(f"Progression : {eps_total}/{total_eps} ép. | écoulé {fmt_duration(time.time() - t_global)} | "
                        f"ETA {fmt_duration(eta) if eta is not None else 'n/a'}")
            except Exception:
                log("ERREUR dans la phase " + model_key + " :\n" + traceback.format_exc())
            finally:
                stop_server(server, log)
                wait_vram_released(vram_before, log)
    except KeyboardInterrupt:
        log("INTERRUPTION (Ctrl+C / SIGTERM) : serveur et client arrêtés. Relancer avec --out-dir pour reprendre.")
        write_report(args.out_dir, args, res, regimes_label, n_tasks)
        sys.exit(130)

    write_report(args.out_dir, args, res, regimes_label, n_tasks)
    log("=" * 72)
    log(f"TERMINÉ en {fmt_duration(time.time() - t_global)} | récapitulatif : {args.out_dir / 'comparison_summary_3way.md'}")
    log("=" * 72)


if __name__ == "__main__":
    main()
