#!/usr/bin/env python3
"""Orchestrateur de la suite de visualisations internes PointACT."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))

from common_hooks import CACHE_DIR, RESULT_ROOT, ensure_result_dirs, get_available_models  # noqa: E402

ENVS = Path.home() / "miniconda3" / "envs"

# (id, description, script, needs_gpu, needs_rollouts, extra_args)
STEPS = [
    ("05", "Gated Point CA tanh(g) [CPU]", "viz_05_gated_point_ca.py", False, False, []),
    ("01_04", "Window Pooling Formats A, B, C, A+C [GPU]", "viz_01_04_window_pooling_media.py", True, True, []),
    ("06", "Sélectivité alpha_k 5 étages [GPU]", "viz_06_selectivity_stats.py", True, False, []),
    ("07", "Résilience Point Occlusion 3D [CPU]", "viz_07_point_occlusion_resilience.py", False, True, []),
    ("08", "Pyramide multi-échelle PTv3 & W_k [GPU]", "viz_08_ptv3_multiscale_windows.py", True, True, []),
    ("09", "Attention BWSA a_{t+0} vs a_{t+15} [GPU]", "viz_09_bwsa_action_horizon.py", True, True, []),
    ("10", "Trajectoires 3D Object Shift 3.5 cm [CPU]", "viz_10_object_shift_trajectories.py", False, True, []),
]


def gpu_used_mib() -> int | None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return 0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=15
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def resolve_steps(only: list[str] | None) -> tuple[bool, list[tuple]]:
    if not only:
        return True, list(STEPS)
    tokens = {p.strip() for item in only for p in item.split(",") if p.strip()}
    fmt_map = {"01": "A", "02": "B", "03": "C", "04": "AC"}
    selected = []
    for step in STEPS:
        sid = step[0]
        if sid == "01_04":
            sub = [fmt_map[k] for k in ("01", "02", "03", "04") if k in tokens]
            if "01_04" in tokens:
                selected.append(step)
            elif sub:
                selected.append((sid, step[1], step[2], step[3], step[4], ["--formats"] + sub))
        elif sid in tokens:
            selected.append(step)
    return ("rollouts" in tokens), selected


def run_step(cmd: list[str], env: dict[str, str], label: str, dry_run: bool) -> None:
    print(f"\n>>> {label}\n    CMD: {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    t0 = time.time()
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    print(f"    OK ({time.time() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite de visualisations internes PointACT.")
    ap.add_argument("--only", nargs="+", default=None, help="Étapes : 01..04 01_04 05..10 rollouts")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--skip-rollouts", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--step1-ckpt", type=Path, default=None)
    ap.add_argument("--step2-ckpt", type=Path, default=None)
    ap.add_argument("--hilbert-only", action="store_true")
    ap.add_argument("--pointact-python", type=Path, default=ENVS / "pointact/bin/python")
    ap.add_argument("--libero-python", type=Path, default=ENVS / "libero/bin/python")
    ap.add_argument("--gpu-busy-mib", type=int, default=2048)
    ap.add_argument("--ignore-gpu-busy", action="store_true")
    args = ap.parse_args()

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt, step1_ckpt=args.step1_ckpt)
    explicit_rollouts, selected = resolve_steps(args.only)
    need_rollouts = (not args.skip_rollouts) and (explicit_rollouts or any(s[4] for s in selected))
    need_gpu = need_rollouts or any(s[3] for s in selected)

    print(f"PointACT Viz | modèles={list(models.keys())} | rollouts={need_rollouts} | étapes={[s[0] for s in selected]}")
    if need_gpu and not args.dry_run and not args.ignore_gpu_busy:
        used = gpu_used_mib()
        if used is not None and used > args.gpu_busy_mib:
            sys.exit(f"ERREUR : GPU occupé ({used} MiB > {args.gpu_busy_mib} MiB).")

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{VIZ_ROOT}:{env.get('PYTHONPATH', '')}"
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("HF_DATASETS_OFFLINE", "1")
    env.setdefault("MUJOCO_GL", "egl")
    py_pa = str(args.pointact_python if args.pointact_python.exists() else sys.executable)

    if need_rollouts:
        cmd = [
            sys.executable, str(VIZ_ROOT / "collect_rollout_traces.py"),
            "--server-python", py_pa, "--libero-python", str(args.libero_python),
            "--cache-dir", str(CACHE_DIR),
        ]
        if args.step1_ckpt: cmd += ["--step1-ckpt", str(args.step1_ckpt)]
        if args.step2_ckpt: cmd += ["--step2-ckpt", str(args.step2_ckpt)]
        for flag, active in (("--hilbert-only", args.hilbert_only), ("--smoke-test", args.smoke_test),
                             ("--ignore-gpu-busy", args.ignore_gpu_busy), ("--dry-run", args.dry_run)):
            if active: cmd.append(flag)
        run_step(cmd, env, "[0] Collecte des traces LIBERO", args.dry_run)

    for idx, (sid, desc, script, step_gpu, _, extra) in enumerate(selected, 1):
        cmd = [py_pa, str(VIZ_ROOT / script)] + list(extra)
        if args.step1_ckpt and sid in ("01_04", "05", "06", "08", "09"): cmd += ["--step1-ckpt", str(args.step1_ckpt)]
        if args.step2_ckpt and sid in ("01_04", "05", "06", "08", "09"): cmd += ["--step2-ckpt", str(args.step2_ckpt)]
        if args.hilbert_only and sid in ("01_04", "06", "08", "09"): cmd.append("--hilbert-only")
        if args.smoke_test and sid != "05": cmd.append("--smoke-test")
        if args.no_video and sid in ("01_04", "07", "09", "10"): cmd.append("--no-video")
        if args.dry_run: cmd.append("--dry-run")

        step_env = env.copy()
        if not step_gpu:
            step_env["CUDA_VISIBLE_DEVICES"] = ""
        run_step(cmd, step_env, f"[{idx}/{len(selected)}] {sid} — {desc}", args.dry_run)

    print(f"\n{'DRY-RUN terminé.' if args.dry_run else f'Terminé -> {RESULT_ROOT}'}")


if __name__ == "__main__":
    main()
