#!/usr/bin/env python3
"""Collect targeted LIBERO-Spatial rollout traces (.npz) for the visualization suite.

Clean 2-environment architecture:
  1. Orchestrator mode (runs with any Python):
     Starts `scripts/run_server.py` inside conda env `pointact` (one model at a time,
     clean shutdown + VRAM check), then invokes this same script in `--_worker` mode
     inside conda env `libero` to run targeted episodes and save compact `.npz` traces
     in `visualisation/result/_cache_traces/`.
  2. Worker mode (`--_worker`, runs inside conda env `libero`):
     Drives `LiberoEnv` + `PerturbationManager` (Open-Loop k=8, seed 7) and records
     RGB frames (256x256), depth maps (float16 -> exact 3D point-cloud reconstruction),
     camera intrinsics/extrinsics, EE trajectories, predicted 16-step action chunks,
     replan flags (k=8), object/bowl/plate positions, and exact occlusion / shift events.

NEVER run while a GPU training job is active (preflight checks GPU VRAM by default).

Usage:
  python3 visualisation/collect_rollout_traces.py --dry-run
  python3 visualisation/collect_rollout_traces.py --smoke-test
  python3 visualisation/collect_rollout_traces.py
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    CACHE_DIR,
    LIBERO_SPATIAL_TASKS,
    ensure_result_dirs,
    get_available_models,
)

ENVS = Path.home() / "miniconda3" / "envs"
SERVER_SCRIPT = REPO_ROOT / "scripts" / "run_server.py"
SERVER_SCRIPT_HILBERT = REPO_ROOT / "scripts" / "run_server_hilbert.py"

REGIME_SPECS = {
    "none": dict(perturb_type="none", shift_mag=0.0, action_noise_std=0.0, action_noise_duration=6),
    "object_shift": dict(
        perturb_type="object_shift", shift_mag=0.035, action_noise_std=0.0, action_noise_duration=6
    ),
    "point_occlusion": dict(
        perturb_type="point_occlusion",
        shift_mag=0.0,
        action_noise_std=0.0,
        action_noise_duration=6,
        point_occlusion_radius=0.07,
        point_occlusion_spheres=2,
    ),
}


def trace_path(cache_dir: Path, model_key: str, regime: str, task_id: int, ep_idx: int) -> Path:
    return cache_dir / f"{model_key}__{regime}__task{task_id}__ep{ep_idx}.npz"


def build_collection_plan(
    models: dict[str, dict[str, Any]],
    smoke_test: bool = False,
) -> list[tuple[str, str, int, int]]:
    """Return list of (model_key, regime, task_id, ep_idx) covering all 10 viz categories."""
    plan: list[tuple[str, str, int, int]] = []
    if smoke_test:
        if "step1" in models:
            plan.append(("step1", "none", 0, 0))
        if "step2" in models:
            plan.append(("step2", "none", 0, 0))
        for m in models:
            plan.append((m, "object_shift", 1, 0))
            plan.append((m, "point_occlusion", 4, 0))
        return plan

    # 1) Nominal episodes for Formats A, B, C, A+C, PTv3 multiscale, BWSA attention
    for m in [k for k in ("step1", "step2") if k in models]:
        for tid in (0, 4, 5, 9):
            plan.append((m, "none", tid, 0))
    if "baseline" in models:
        plan.append(("baseline", "none", 0, 0))

    # 2) Object Shift (3.5 cm) on top gain tasks (T0: +14, T1: +20, T9: +20) for viz_10
    for m in models:
        for tid in (0, 1, 9):
            for ep in (0, 1):
                plan.append((m, "object_shift", tid, ep))

    # 3) Point Occlusion 3D on hard tasks (T4 drawer, T5 ramekin) for viz_07
    for m in models:
        for tid in (4, 5):
            for ep in (0, 1):
                plan.append((m, "point_occlusion", tid, ep))

    return plan


# -----------------------------------------------------------------------------
# Server & GPU helpers (stdlib only)
# -----------------------------------------------------------------------------
def tcp_up(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=3):
            return True
    except OSError:
        return False


def pick_free_port(host: str) -> int:
    while True:
        port = random.randint(10500, 19500)
        with socket.socket() as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO_ROOT}:{VIZ_ROOT}:{env.get('PYTHONPATH', '')}"
    env.setdefault("MUJOCO_GL", "egl")
    env.setdefault("SCRATCH", str(REPO_ROOT / "storage"))
    return env


def start_server(
    server_python: Path,
    ckpt: Path,
    host: str,
    port: int,
    seed: int,
    log_path: Path,
    timeout: int = 900,
    hilbert_only: bool = False,
):
    server_script = SERVER_SCRIPT_HILBERT if hilbert_only else SERVER_SCRIPT
    cmd = [
        str(server_python),
        str(server_script),
        "--args.seed",
        str(seed),
        "--args.pretrained_path",
        str(ckpt),
        "--args.num_denoise_steps",
        "10",
        "--args.host",
        host,
        "--args.port",
        str(port),
    ]
    print(f"[server] starting: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=make_env(),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    t0 = time.time()
    while not tcp_up(host, port):
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early (code={proc.returncode}), see {log_path}")
        if time.time() - t0 > timeout:
            stop_server(proc)
            raise RuntimeError(f"Server timeout after {timeout}s, see {log_path}")
        time.sleep(3)
    print(f"[server] ready on port {port} ({time.time() - t0:.1f}s)", flush=True)
    return proc


def stop_server(proc) -> None:
    if proc is None or proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, 25), (signal.SIGKILL, 25)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait)
            break
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue


def wait_vram_released(before_mib: int | None, timeout: int = 120) -> None:
    now = gpu_used_mib()
    if before_mib is None or now is None:
        return
    t0 = time.time()
    while now > before_mib + 512 and time.time() - t0 < timeout:
        time.sleep(3)
        now = gpu_used_mib()
    print(f"[vram] {now} MiB used (before: {before_mib} MiB)", flush=True)


# -----------------------------------------------------------------------------
# Worker Mode (executes inside `libero` conda env)
# -----------------------------------------------------------------------------
def _extract_scene_object_positions(libero_env) -> tuple[dict[str, list[float]], list[str]]:
    """Read free-joint object positions (bowls, plate, ramekin, etc.) from MuJoCo."""
    model = libero_env.env.sim.model
    data = libero_env.env.sim.data
    pos_map: dict[str, list[float]] = {}
    names: list[str] = []
    for j_name in model.joint_names:
        j_id = model.joint_name2id(j_name)
        if int(model.jnt_type[j_id]) == 0:  # mjJNT_FREE
            adr = int(model.jnt_qposadr[j_id])
            pos_map[j_name] = data.qpos[adr : adr + 3].astype(np.float32).tolist()
            names.append(j_name)
    # Also try plate body position (may be fixed on table)
    for b_name in model.body_names:
        if "plate" in b_name.lower() or "ramekin" in b_name.lower():
            b_id = model.body_name2id(b_name)
            pos_map[f"body:{b_name}"] = data.body_xpos[b_id].astype(np.float32).tolist()
    return pos_map, names


def run_worker(args: argparse.Namespace) -> None:
    """Runs inside `libero` env: connects to PolicyClient and collects requested episodes."""
    import collections

    from pointact.robot_envs.libero_utils.environments import LiberoEnv
    from pointact.robot_envs.libero_utils.perturbations import PerturbationManager
    from pointact.utils.rotation import convert_rotation
    from pointact.utils.server_client import PolicyClient
    from pointact.utils.torch_utils import set_seed

    items = json.loads(args.worker_items_json)  # list of [regime, task_id, ep_idx]
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = PolicyClient(args.host, args.port)
    while not client.ping():
        time.sleep(1)

    set_seed(args.seed)
    libero_env = LiberoEnv(
        task_suite_name="libero_spatial",
        seed=args.seed,
        use_depth=True,
        use_point_cloud=True,
        delta_action=True,
        num_steps_wait=10,
        image_resolution=256,
    )

    # Group by task_id to minimize MuJoCo environment rebuilds
    by_task: dict[int, list[tuple[str, int]]] = {}
    for reg, tid, ep in items:
        by_task.setdefault(int(tid), []).append((str(reg), int(ep)))

    max_steps = 220
    replan_steps = 8

    for task_id, pairs in sorted(by_task.items()):
        libero_env.set_task(task_id)
        initial_states = libero_env.initial_states
        task_desc = libero_env.task_description

        for regime, ep_idx in pairs:
            out_file = trace_path(cache_dir, args.model_key, regime, task_id, ep_idx)
            if out_file.exists() and not args.overwrite:
                print(f"[worker] SKIP cached {out_file.name}", flush=True)
                continue

            spec = REGIME_SPECS[regime]
            perturber = PerturbationManager(**spec)
            obs = libero_env.reset(initial_state=initial_states[ep_idx])
            ep_seed = args.seed * 10000 + task_id * 100 + ep_idx
            perturber.reset(episode_seed=ep_seed)

            # Query OSC_POSE delta scale if exposed by robosuite controller
            delta_scale = 0.05
            try:
                ctrl = libero_env.env.env.robots[0].controller
                if hasattr(ctrl, "output_max") and len(ctrl.output_max) >= 3:
                    delta_scale = float(ctrl.output_max[0])
            except Exception:
                pass

            rgb_front_list, depth_front_list = [], []
            ee_pos_list, state_raw_list, exec_act_list = [], [], []
            replan_mask, replan_indices, pred_chunks = [], [], []
            occlusion_events = []
            obj_trajs: dict[str, list[list[float]]] = {}
            shift_event_record: dict[str, Any] | None = None

            intrinsic_front = obs["observation.camera_intrinsics.front"].astype(np.float32)
            extrinsic_front = obs["observation.camera_extrinsics.front"].astype(np.float32)
            table_height = float(obs["table_height"])
            points_workspace = libero_env.get_points_workspace(obs)

            action_plan = collections.deque()
            done = False

            for t in range(max_steps):
                rgb_front_list.append(obs["observation.images.front_image"].astype(np.uint8))
                depth_front_list.append(obs["observation.depths.front"].astype(np.float16))
                ee_pos_list.append(obs["observation.state"][:3].astype(np.float32))
                state_raw_list.append(obs["observation.state"].astype(np.float32))

                pos_map, _ = _extract_scene_object_positions(libero_env)
                for k, v in pos_map.items():
                    obj_trajs.setdefault(k, []).append(v)

                rot6d = convert_rotation(obs["observation.state"][3:7], "quat", "rot6d", quat_order_src="xyzw")
                state = np.concatenate([obs["observation.state"][:3], rot6d, obs["observation.state"][7:]])

                did_replan = not bool(action_plan)
                replan_mask.append(did_replan)

                if did_replan:
                    batch = {
                        "observation.images.front_image": [obs["observation.images.front_image"]],
                        "observation.images.wrist_image": [obs["observation.images.wrist_image"]],
                        "observation.state": [state],
                        "task": [obs["task"]],
                        "repo_id": [None],
                        "observation.points.front": [obs["observation.points.front"]],
                        "observation.points.wrist": [obs["observation.points.wrist"]],
                    }

                    if perturber.occludes_points:
                        raw_front = obs["observation.points.front"]
                        occluded, occ_ev = perturber.occlude_points(
                            {"front": raw_front, "wrist": obs["observation.points.wrist"]},
                            points_workspace,
                            table_height,
                        )
                        batch["observation.points.front"] = [occluded["front"]]
                        batch["observation.points.wrist"] = [occluded["wrist"]]
                        # Record exact occluded 3D points centroid/extent for viz_07
                        hit = (occluded["front"][..., 2] < table_height - 0.5) & (
                            raw_front[..., 2] > table_height
                        )
                        hit_pts = raw_front[hit]
                        occ_rec = {
                            "step": t,
                            "spheres": int(occ_ev["spheres"]),
                            "removed_voxels": int(occ_ev["removed"]),
                            "n_valid_voxels": int(occ_ev["n_valid"]),
                            "radius": float(perturber.point_occlusion_radius),
                            "hit_centroid": hit_pts.mean(axis=0).tolist() if len(hit_pts) > 0 else None,
                            "n_hit_pixels": int(len(hit_pts)),
                        }
                        occlusion_events.append(occ_rec)

                    ov_out = client.get_action(
                        batch,
                        options={
                            "pred_rot_type": "rot6d",
                            "points_workspace": points_workspace,
                            "remove_arm": False,
                        },
                    )
                    chunk = ov_out.action[0].copy()
                    chunk[..., -1] = 2 * (1 - chunk[..., -1]) - 1
                    pred_chunks.append(chunk.astype(np.float32))
                    replan_indices.append(t)
                    action_plan.extend(chunk[:replan_steps])

                raw_action = action_plan.popleft()
                action_rot = convert_rotation(
                    raw_action[3:7], "quat", "axisangle", quat_order_src="xyzw"
                )
                action = np.concatenate([raw_action[:3], action_rot, raw_action[7:]]).astype(np.float32)

                # Snapshot free-joint positions before physical shift
                pre_shift_pos = _extract_scene_object_positions(libero_env)[0] if regime == "object_shift" else None
                action_to_exec, perturb_ev = perturber.maybe_perturb(libero_env, t, obs, action)
                if perturb_ev is not None and perturb_ev.get("event") == "object_shift":
                    j_name = perturb_ev["joint"]
                    post_shift_pos = _extract_scene_object_positions(libero_env)[0]
                    shift_event_record = {
                        "step": t,
                        "joint": j_name,
                        "dx": float(perturb_ev["dx"]),
                        "dy": float(perturb_ev["dy"]),
                        "pos_before": pre_shift_pos.get(j_name) if pre_shift_pos else None,
                        "pos_after": post_shift_pos.get(j_name),
                    }

                exec_act_list.append(action_to_exec.astype(np.float32))
                obs, reward, done, info = libero_env.step(action_to_exec.tolist())
                if done:
                    break

            meta = {
                "model": args.model_key,
                "regime": regime,
                "task_id": task_id,
                "task_description": task_desc,
                "episode_idx": ep_idx,
                "seed": args.seed,
                "episode_seed": ep_seed,
                "success": bool(done),
                "num_steps": len(rgb_front_list),
                "replan_steps": replan_steps,
                "delta_scale": delta_scale,
                "table_height": table_height,
                "points_workspace": points_workspace,
                "shift_event": shift_event_record,
                "object_trajectories": obj_trajs,
                "collected_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }

            def _json_default(obj):
                if isinstance(obj, np.generic):
                    return obj.item()
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

            np.savez_compressed(
                out_file,
                rgb_front=np.stack(rgb_front_list, axis=0),
                depth_front=np.stack(depth_front_list, axis=0),
                intrinsic_front=intrinsic_front,
                extrinsic_front=extrinsic_front,
                ee_pos=np.stack(ee_pos_list, axis=0),
                state_raw=np.stack(state_raw_list, axis=0),
                exec_actions=np.stack(exec_act_list, axis=0),
                replan_mask=np.asarray(replan_mask, dtype=bool),
                replan_step_indices=np.asarray(replan_indices, dtype=np.int32),
                pred_chunks=np.stack(pred_chunks, axis=0) if pred_chunks else np.zeros((0, 16, 8), np.float32),
                occlusion_events_json=json.dumps(occlusion_events, default=_json_default),
                meta_json=json.dumps(meta, default=_json_default),
            )
            print(
                f"[worker] SAVED {out_file.name} | success={done} | steps={len(rgb_front_list)} | "
                f"replans={len(pred_chunks)}",
                flush=True,
            )

        if libero_env.env is not None:
            libero_env.env.close()


# -----------------------------------------------------------------------------
# Orchestrator Mode
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Collect targeted LIBERO-Spatial rollout traces (.npz) for visualization."
    )
    ap.add_argument("--smoke-test", action="store_true", help="Minimal subset (1 ep per regime/model)")
    ap.add_argument("--dry-run", action="store_true", help="Print plan and preflight checks without launching")
    ap.add_argument("--overwrite", action="store_true", help="Re-collect traces even if .npz already exists")
    ap.add_argument("--step1-ckpt", type=Path, default=None, help="Optional explicit best/step1 checkpoint path")
    ap.add_argument("--step2-ckpt", type=Path, default=None, help="Optional explicit Step 2 checkpoint path")
    ap.add_argument("--hilbert-only", action="store_true", help="Use run_server_hilbert.py for step1/step2 models")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--server-python", type=Path, default=ENVS / "pointact" / "bin" / "python")
    ap.add_argument("--libero-python", type=Path, default=ENVS / "libero" / "bin" / "python")
    ap.add_argument("--gpu-busy-mib", type=int, default=2048)
    ap.add_argument("--ignore-gpu-busy", action="store_true")
    # Internal worker flags
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model-key", default="", help=argparse.SUPPRESS)
    ap.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--worker-items-json", default="[]", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._worker:
        run_worker(args)
        return

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt, step1_ckpt=args.step1_ckpt)
    plan = build_collection_plan(models, smoke_test=args.smoke_test)

    print("=" * 72)
    print(f"COLLECT ROLLOUT TRACES | {len(plan)} episodes | hilbert_only={args.hilbert_only} | cache={args.cache_dir}")
    for k, m in models.items():
        print(f"  {k:<9}: {m['ckpt']}")
    if "step2" not in models:
        print("  step2    : <non disponible -> ignoré proprement>")
    print("=" * 72)

    pending_by_model: dict[str, list[list[Any]]] = {}
    for m, reg, tid, ep in plan:
        fp = trace_path(args.cache_dir, m, reg, tid, ep)
        status = "CACHED" if (fp.exists() and not args.overwrite) else "PENDING"
        print(f"  [{status:7s}] {m:<8s} | {reg:<15s} | T{tid} ep{ep} -> {fp.name}")
        if status == "PENDING":
            pending_by_model.setdefault(m, []).append([reg, tid, ep])

    used = gpu_used_mib()
    if args.dry_run:
        if used is not None and used > args.gpu_busy_mib:
            print(f"[DRY-RUN] GPU actuellement occupé ({used} MiB > {args.gpu_busy_mib} MiB).")
        print("[DRY-RUN] Aucune collecte ni serveur lancé.")
        return

    if not pending_by_model:
        print("Toutes les traces demandées sont déjà dans le cache.")
        return

    if used is not None and used > args.gpu_busy_mib and not args.ignore_gpu_busy:
        print(
            f"ERREUR : GPU occupé ({used} MiB > {args.gpu_busy_mib} MiB). "
            "Attendre la fin de l'entraînement ou utiliser --ignore-gpu-busy.",
            file=sys.stderr,
        )
        sys.exit(1)

    for m_key, items in pending_by_model.items():
        vram_before = gpu_used_mib()
        port = pick_free_port(args.host)
        server_log = args.cache_dir / f"_server_{m_key}.log"
        proc = None
        try:
            proc = start_server(
                args.server_python,
                models[m_key]["ckpt"],
                args.host,
                port,
                args.seed,
                server_log,
                hilbert_only=(args.hilbert_only and m_key != "baseline"),
            )
            worker_cmd = [
                str(args.libero_python),
                str(Path(__file__).resolve()),
                "--_worker",
                "--model-key",
                m_key,
                "--host",
                args.host,
                "--port",
                str(port),
                "--seed",
                str(args.seed),
                "--cache-dir",
                str(args.cache_dir),
                "--worker-items-json",
                json.dumps(items),
            ]
            if args.overwrite:
                worker_cmd.append("--overwrite")
            print(f"[collect] running {len(items)} episode(s) for {m_key}...", flush=True)
            subprocess.run(worker_cmd, cwd=str(REPO_ROOT), env=make_env(), check=True)
        finally:
            stop_server(proc)
            wait_vram_released(vram_before)


if __name__ == "__main__":
    main()
