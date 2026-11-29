#!/usr/bin/env python3
"""Visualisation 09 : Attention BWSA interne (a_{t+0} vs a_{t+15}) en 3D et sur RGB."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    CACHE_DIR,
    LIBERO_SPATIAL_SHORT,
    RESULT_ROOT,
    VideoWriter,
    chunk_to_3d_trajectory,
    depth_to_world_grid,
    ensure_result_dirs,
    extract_bwsa_action_maps,
    fig_to_rgb_array,
    find_cached_traces,
    get_available_models,
    load_pointact_model,
    load_trace_npz,
    project_points_to_rgb,
    run_instrumented_forward,
    save_figure,
    select_keyframe_indices,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "09_bwsa_action_horizon_attn"


def _norm_01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.percentile(x, 5)), float(np.percentile(x, 99))
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0)


def _render_bwsa_panel(
    rgb: np.ndarray,
    xyz_w: np.ndarray,
    a0: np.ndarray,
    a15: np.ndarray,
    ee_pos: np.ndarray,
    chunk: np.ndarray,
    delta_scale: float,
    intr: np.ndarray,
    extr: np.ndarray,
    task_short: str,
    t: int,
    stage: int,
    dpi: int = 300,
):
    import matplotlib.pyplot as plt

    n0, n15 = _norm_01(a0), _norm_01(a15)
    diff = n0 - n15
    dmax = max(float(np.percentile(np.abs(diff), 98)), 0.15)
    traj = chunk_to_3d_trajectory(ee_pos, chunk, step_scale=delta_scale)

    u, v, zc, ok = project_points_to_rgb(xyz_w, intr, extr, rgb.shape[0], rgb.shape[1])
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(-zc[idx])]

    fig = plt.figure(figsize=(15.2, 8.6), dpi=dpi)
    gs = fig.add_gridspec(2, 3, hspace=0.22, wspace=0.14)

    # Row 1: 3D point clouds with predicted 16-step chunk
    for col_i, (vals, cmap, vmin, vmax, title) in enumerate(
        [
            (n0, "inferno", 0.0, 1.0, "3D — Attention court terme $a_{t+0}$"),
            (n15, "inferno", 0.0, 1.0, "3D — Attention long terme $a_{t+15}$"),
            (diff, "RdBu_r", -dmax, dmax, "3D — Différence $A(a_{t+0}) - A(a_{t+15})$"),
        ]
    ):
        ax3 = fig.add_subplot(gs[0, col_i], projection="3d")
        sc3 = ax3.scatter(
            xyz_w[:, 0], xyz_w[:, 1], xyz_w[:, 2],
            c=vals, cmap=cmap, vmin=vmin, vmax=vmax, s=4.0 if stage == 0 else 28.0, alpha=0.72,
            depthshade=False, rasterized=True,
        )
        ax3.plot(traj[:9, 0], traj[:9, 1], traj[:9, 2], color="#16a34a", lw=2.2)
        ax3.plot(traj[8:, 0], traj[8:, 1], traj[8:, 2], color="#f97316", lw=1.8, ls="--")
        ax3.scatter([ee_pos[0]], [ee_pos[1]], [ee_pos[2]], color="#22c55e", s=70, marker="*", edgecolors="black", lw=0.6)
        ax3.view_init(elev=32, azim=-55)
        ax3.set_xticklabels([])
        ax3.set_yticklabels([])
        ax3.set_zticklabels([])
        ax3.set_title(title, fontsize=10.5)
        fig.colorbar(sc3, ax=ax3, fraction=0.038, pad=0.04, shrink=0.75)

    # Row 2: Exact 2D RGB overlays
    for col_i, (vals, cmap, vmin, vmax, title) in enumerate(
        [
            (n0, "inferno", 0.0, 1.0, "RGB — Focus $a_{t+0}$ (proche pince / saisie)"),
            (n15, "inferno", 0.0, 1.0, "RGB — Focus $a_{t+15}$ (horizon / cible dépôt)"),
            (diff, "RdBu_r", -dmax, dmax, "RGB — Rouge: $a_{t+0}$ | Bleu: $a_{t+15}$"),
        ]
    ):
        ax2 = fig.add_subplot(gs[1, col_i])
        ax2.imshow(rgb)
        sc2 = ax2.scatter(
            u[order], v[order], c=vals[order], cmap=cmap, vmin=vmin, vmax=vmax,
            s=11.0 if stage == 0 else 45.0, alpha=0.72, edgecolors="none", rasterized=True,
        )
        ax2.set_xlim(0, rgb.shape[1] - 1)
        ax2.set_ylim(rgb.shape[0] - 1, 0)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title(title, fontsize=10.5)
        fig.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.03)

    fig.suptitle(
        f"Attention BWSA interne (Stage {stage}) : $a_{{t+0}}$ vs $a_{{t+15}}$ — {task_short} (t = {t})",
        fontsize=13,
        fontweight="bold",
    )
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize internal BWSA action-to-point attention (a_{t+0} vs a_{t+15}).")
    ap.add_argument("--model", default="step1", choices=["step1", "step2", "baseline"])
    ap.add_argument("--step1-ckpt", type=Path, default=None)
    ap.add_argument("--step2-ckpt", type=Path, default=None)
    ap.add_argument("--hilbert-only", action="store_true", help="Patch PTv3 order to Hilbert-only")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3, 4], help="PTv3 stage for BWSA attention")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt, step1_ckpt=args.step1_ckpt)
    m_key = args.model if args.model in models else next(iter(models))
    traces = find_cached_traces(model=m_key, regime="none", cache_dir=args.cache_dir)
    if not traces:
        traces = find_cached_traces(regime="none", cache_dir=args.cache_dir)

    print(f"[09 BWSA] model={m_key} ({models[m_key]['ckpt']}) | hilbert_only={args.hilbert_only} | stage={args.stage} | traces={len(traces)}")
    if args.dry_run:
        print("[09 BWSA] DRY-RUN complete (no GPU used).")
        return

    if not traces:
        print("ERREUR: aucune trace nominale dans _cache_traces/.", file=sys.stderr)
        sys.exit(1)

    setup_pub_style()
    import matplotlib.pyplot as plt

    model, processor = load_pointact_model(
        models[m_key]["ckpt"], device="cuda", hilbert_only=args.hilbert_only
    )
    use_state = bool(getattr(model.config, "use_robot_state", True))

    tr = load_trace_npz(traces[0])
    tid = int(tr["meta"]["task_id"])
    task_short = LIBERO_SPATIAL_SHORT.get(tid, f"T{tid}")
    intr, extr = tr["intrinsic_front"], tr["extrinsic_front"]
    ws = tr["meta"]["points_workspace"]
    delta_scale = float(tr["meta"].get("delta_scale", 0.05))
    T = int(tr["rgb_front"].shape[0])

    # Static 300 DPI PNGs at 2 key moments (approach + mid-transport)
    k_steps = select_keyframe_indices(T, 4)[:2] if not args.smoke_test else [select_keyframe_indices(T, 4)[0]]
    for t in k_steps:
        pts_hw3 = depth_to_world_grid(tr["depth_front"][t].astype(np.float32), intr, extr)
        chunk, records, _ = run_instrumented_forward(
            model, processor, tr["rgb_front"][t], tr["state_raw"][t], tr["meta"]["task_description"],
            points_front_hw3=pts_hw3, points_workspace=ws, seed=args.seed,
            capture_bwsa=True, bwsa_stages=(args.stage,),
        )
        xyz_w, a0, a15 = extract_bwsa_action_maps(records, stage=args.stage, use_robot_state=use_state)
        fig = _render_bwsa_panel(
            tr["rgb_front"][t], xyz_w, a0, a15, tr["ee_pos"][t], chunk, delta_scale,
            intr, extr, task_short, t, args.stage, dpi=300,
        )
        out_png = save_figure(fig, OUT_DIR / f"bwsa_action_horizon_{m_key}_T{tid}_stage{args.stage}_t{t}.png", dpi=300)
        print(f"[09 BWSA] saved PNG: {out_png}")

    # Short MP4 video across the episode (RGB 3-panel: a_{t+0} | a_{t+15} | diff)
    if not args.no_video:
        step_list = list(range(0, T, max(1, 6 if args.smoke_test else args.stride)))
        if args.smoke_test:
            step_list = step_list[:6]
        mp4_path = OUT_DIR / f"bwsa_action_horizon_{m_key}_T{tid}_stage{args.stage}.mp4"
        with VideoWriter(mp4_path, fps=8) as vw:
            for t in step_list:
                pts_hw3 = depth_to_world_grid(tr["depth_front"][t].astype(np.float32), intr, extr)
                _, records, _ = run_instrumented_forward(
                    model, processor, tr["rgb_front"][t], tr["state_raw"][t], tr["meta"]["task_description"],
                    points_front_hw3=pts_hw3, points_workspace=ws, seed=args.seed,
                    capture_bwsa=True, bwsa_stages=(args.stage,),
                )
                xyz_w, a0, a15 = extract_bwsa_action_maps(records, stage=args.stage, use_robot_state=use_state)
                n0, n15 = _norm_01(a0), _norm_01(a15)
                diff = n0 - n15
                dmax = max(float(np.percentile(np.abs(diff), 98)), 0.15)
                u, v, zc, ok = project_points_to_rgb(xyz_w, intr, extr, 256, 256)
                idx = np.flatnonzero(ok)
                order = idx[np.argsort(-zc[idx])]

                fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=135)
                for ax, vals, cmap, vmin, vmax, ttl in [
                    (axes[0], n0, "inferno", 0.0, 1.0, f"Court terme $a_{{t+0}}$ (t={t})"),
                    (axes[1], n15, "inferno", 0.0, 1.0, f"Long terme $a_{{t+15}}$ (t={t})"),
                    (axes[2], diff, "RdBu_r", -dmax, dmax, "$A(a_{t+0}) - A(a_{t+15})$"),
                ]:
                    ax.imshow(tr["rgb_front"][t])
                    ax.scatter(u[order], v[order], c=vals[order], cmap=cmap, vmin=vmin, vmax=vmax,
                               s=10 if args.stage == 0 else 40, alpha=0.72, edgecolors="none", rasterized=True)
                    ax.set_xlim(0, 255)
                    ax.set_ylim(255, 0)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.set_title(ttl, fontsize=10)
                fig.suptitle(f"BWSA Attention Horizon (Stage {args.stage}) — {task_short}", fontsize=11.5, fontweight="bold")
                fig.tight_layout(rect=[0, 0, 1, 0.92])
                vw.append_data(fig_to_rgb_array(fig))
                plt.close(fig)
        print(f"[09 BWSA] saved video: {mp4_path}")


if __name__ == "__main__":
    main()
