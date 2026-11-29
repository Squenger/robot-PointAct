#!/usr/bin/env python3
"""Visualisation 07 : Résilience 3D vs 2D sous Point Occlusion (PNG 3 panneaux + MP4, CPU)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    CACHE_DIR,
    LIBERO_SPATIAL_SHORT,
    MODEL_META,
    RESULT_ROOT,
    VideoWriter,
    chunk_to_3d_trajectory,
    depth_to_world_grid,
    ensure_result_dirs,
    fig_to_rgb_array,
    find_cached_traces,
    load_trace_npz,
    project_points_to_rgb,
    save_figure,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "07_point_occlusion_resilience"


def _pick_peak_occlusion_step(trace: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    events = trace.get("occlusion_events", [])
    valid = [e for e in events if e.get("spheres", 0) > 0 and e.get("hit_centroid") is not None]
    if not valid:
        t = min(16, int(trace["rgb_front"].shape[0]) - 1)
        return t, None
    # Prefer early-to-mid grasp window (steps 8..80) with highest removed voxels
    mid = [e for e in valid if 8 <= e["step"] <= 90] or valid
    best = max(mid, key=lambda e: e.get("removed_voxels", 0))
    return int(best["step"]), best


def _plot_wireframe_sphere(ax, center: np.ndarray, radius: float, color: str = "#dc2626") -> None:
    u = np.linspace(0, 2 * np.pi, 18)
    v = np.linspace(0, np.pi, 10)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xs, ys, zs, color=color, alpha=0.35, lw=0.7)


def render_three_panel_figure(traces_by_model: dict[str, dict[str, Any]], task_id: int, ep_idx: int) -> None:
    import matplotlib.pyplot as plt

    # Pick reference trace (prefer step2 -> step1 -> baseline) for RGB & occluded cloud snapshot
    ref_key = next(k for k in ("step2", "step1", "baseline") if k in traces_by_model)
    ref_tr = traces_by_model[ref_key]
    t_star, occ_ev = _pick_peak_occlusion_step(ref_tr)

    rgb = ref_tr["rgb_front"][t_star]
    depth = ref_tr["depth_front"][t_star].astype(np.float32)
    intr = ref_tr["intrinsic_front"]
    extr = ref_tr["extrinsic_front"]
    ws = ref_tr["meta"]["points_workspace"]
    pts_hw3 = depth_to_world_grid(depth, intr, extr)
    pts_flat = pts_hw3.reshape(-1, 3)

    in_ws = (
        (pts_flat[:, 0] > ws["X_BBOX"][0]) & (pts_flat[:, 0] < ws["X_BBOX"][1])
        & (pts_flat[:, 1] > ws["Y_BBOX"][0]) & (pts_flat[:, 1] < ws["Y_BBOX"][1])
        & (pts_flat[:, 2] > ws["Z_BBOX"][0]) & (pts_flat[:, 2] < ws["Z_BBOX"][1])
    )
    pts_ws = pts_flat[in_ws]
    # Subsample cleanly for crisp 3D rendering (~3500 pts)
    rng = np.random.default_rng(0)
    if len(pts_ws) > 3500:
        pts_ws = pts_ws[rng.choice(len(pts_ws), 3500, replace=False)]

    if occ_ev is not None and occ_ev.get("hit_centroid") is not None:
        center = np.asarray(occ_ev["hit_centroid"], dtype=np.float32)
        radius = float(occ_ev.get("radius", 0.07))
        masked = np.linalg.norm(pts_ws - center[None, :], axis=1) < radius
    else:
        center, radius = None, 0.07
        masked = np.zeros(len(pts_ws), dtype=bool)

    fig = plt.figure(figsize=(16.2, 5.4), dpi=300)
    ax1 = fig.add_subplot(1, 3, 1)
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")

    # Panel 1: Intact 2D RGB image + projected contour of occluded 3D sphere
    ax1.imshow(rgb)
    if masked.any():
        u, v, _, ok = project_points_to_rgb(pts_ws[masked], intr, extr, rgb.shape[0], rgb.shape[1])
        ax1.scatter(u[ok], v[ok], s=5, c="#ef4444", alpha=0.28, label="Zone masquée en 3D uniquement")
        ax1.legend(loc="lower left", fontsize=8.5)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title(f"(1) Image RGB 2D intacte (t = {t_star})\nVisible par le VLM Qwen2.5-VL")

    # Panel 2: Holed 3D Point Cloud with occluded sphere highlighted in red
    kept = pts_ws[~masked]
    ax2.scatter(kept[:, 0], kept[:, 1], kept[:, 2], c="#64748b", s=2.5, alpha=0.45, rasterized=True, label="Points 3D conservés")
    if masked.any():
        hol = pts_ws[masked]
        ax2.scatter(hol[:, 0], hol[:, 1], hol[:, 2], c="#dc2626", s=6.5, alpha=0.85, rasterized=True, label="Points masqués (occlusion 3D)")
        if center is not None:
            _plot_wireframe_sphere(ax2, center, radius, color="#dc2626")
    ax2.view_init(elev=32, azim=-55)
    ax2.set_xlabel("X (m)", fontsize=8.5)
    ax2.set_ylabel("Y (m)", fontsize=8.5)
    ax2.set_zlabel("Z (m)", fontsize=8.5)
    ax2.tick_params(labelsize=7.5)
    ax2.legend(loc="upper left", fontsize=8)
    ax2.set_title(f"(2) Nuage 3D troué (r = {radius*100:.0f} cm)\nSphère masquée surlignée en rouge")

    # Panel 3: Superimposed 3D trajectories for Baseline vs Étape 1 vs Étape 2
    ax3.scatter(kept[:, 0], kept[:, 1], kept[:, 2], c="#cbd5e1", s=1.5, alpha=0.25, rasterized=True)
    if center is not None:
        _plot_wireframe_sphere(ax3, center, radius, color="#ef4444")

    for m_key in ("baseline", "step1", "step2"):
        if m_key not in traces_by_model:
            continue
        tr = traces_by_model[m_key]
        ee = tr["ee_pos"]
        ok = bool(tr["meta"].get("success"))
        badge = "Succès" if ok else "Échec"
        col = MODEL_META[m_key]["color"]
        ls = "-" if ok else "--"
        ax3.plot(
            ee[:, 0], ee[:, 1], ee[:, 2],
            color=col, lw=2.3, ls=ls, label=f"{MODEL_META[m_key]['short']} ({badge}, {len(ee)} pas)",
        )
        # Overlay predicted chunk at t_star
        r_idxs = tr["replan_step_indices"]
        chunks = tr["pred_chunks"]
        if len(r_idxs) > 0 and len(chunks) > 0:
            pos = max(0, min(int(np.searchsorted(r_idxs, min(t_star, len(ee) - 1), side="right")) - 1, len(chunks) - 1))
            t_c = min(int(r_idxs[pos]), len(ee) - 1)
            traj_c = chunk_to_3d_trajectory(ee[t_c], chunks[pos], step_scale=float(tr["meta"].get("delta_scale", 0.05)))
            ax3.plot(traj_c[:, 0], traj_c[:, 1], traj_c[:, 2], color=col, lw=1.3, alpha=0.55, ls=":")
        ax3.scatter([ee[-1, 0]], [ee[-1, 1]], [ee[-1, 2]], color=col, s=55, marker="o" if ok else "X", edgecolors="black", lw=0.6)

    ax3.view_init(elev=32, azim=-55)
    ax3.set_xlabel("X (m)", fontsize=8.5)
    ax3.set_ylabel("Y (m)", fontsize=8.5)
    ax3.set_zlabel("Z (m)", fontsize=8.5)
    ax3.tick_params(labelsize=7.5)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.set_title("(3) Trajectoires 3D comparées sous occlusion\n(trait plein = Succès, pointillé = Échec)")

    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"T{task_id}")
    fig.suptitle(
        f"Résilience 3D vs 2D sous Point Occlusion — {task_short} (épisode {ep_idx})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = save_figure(fig, OUT_DIR / f"point_occlusion_resilience_T{task_id}_ep{ep_idx}.png", dpi=300)
    print(f"[07 Occlusion] saved 3-panel PNG: {out_png}")


def render_comparison_video(traces_by_model: dict[str, dict[str, Any]], task_id: int, ep_idx: int, stride: int = 2) -> None:
    import matplotlib.pyplot as plt

    ordered = [k for k in ("baseline", "step1", "step2") if k in traces_by_model]
    max_t = max(int(traces_by_model[k]["rgb_front"].shape[0]) for k in ordered)
    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"T{task_id}")
    mp4_path = OUT_DIR / f"point_occlusion_comparison_T{task_id}_ep{ep_idx}.mp4"

    with VideoWriter(mp4_path, fps=10) as vw:
        for t in range(0, max_t, max(1, stride)):
            fig, axes = plt.subplots(1, len(ordered), figsize=(4.5 * len(ordered), 4.6), dpi=135)
            if len(ordered) == 1:
                axes = [axes]
            for ax, m_key in zip(axes, ordered):
                tr = traces_by_model[m_key]
                T = int(tr["rgb_front"].shape[0])
                ti = min(t, T - 1)
                ax.imshow(tr["rgb_front"][ti])
                done_now = ti == T - 1
                ok = bool(tr["meta"].get("success"))
                status_txt = ("SUCCÈS" if ok else "ÉCHEC") if done_now else f"t = {ti}/{T}"
                badge_col = ("#16a34a" if ok else "#dc2626") if done_now else "#1e293b"
                ax.text(
                    0.03, 0.95, status_txt, transform=ax.transAxes, va="top", ha="left",
                    color="white", fontsize=9.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor=badge_col, alpha=0.88),
                )
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(MODEL_META[m_key]["label"], fontsize=9.5, color=MODEL_META[m_key]["edge"])
            fig.suptitle(f"Rollouts sous Point Occlusion 3D (r=7 cm) — {task_short} (ep {ep_idx})", fontsize=11.5, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            vw.append_data(fig_to_rgb_array(fig))
            plt.close(fig)
    print(f"[07 Occlusion] saved comparison video: {mp4_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Point Occlusion resilience 3-panel PNGs & comparison videos.")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--tasks", nargs="+", type=int, default=[4, 5])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_result_dirs()
    traces = find_cached_traces(regime="point_occlusion", cache_dir=args.cache_dir)
    print(f"[07 Occlusion] cached point_occlusion traces: {len(traces)} -> {[p.name for p in traces]}")
    if args.dry_run:
        print("[07 Occlusion] DRY-RUN complete.")
        return

    if not traces:
        print("ERREUR: aucune trace point_occlusion dans _cache_traces/. Lancez collect_rollout_traces.py.", file=sys.stderr)
        sys.exit(1)

    setup_pub_style()
    # Group by (task_id, ep_idx)
    grouped: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for p in traces:
        tr = load_trace_npz(p)
        tid, ep = int(tr["meta"]["task_id"]), int(tr["meta"]["episode_idx"])
        if args.tasks and tid not in args.tasks:
            continue
        grouped.setdefault((tid, ep), {})[tr["meta"]["model"]] = tr

    items = sorted(grouped.items())
    if args.smoke_test:
        items = items[:1]

    for (tid, ep), by_model in items:
        render_three_panel_figure(by_model, tid, ep)
        if not args.no_video:
            render_comparison_video(by_model, tid, ep, stride=4 if args.smoke_test else args.stride)


if __name__ == "__main__":
    main()
