#!/usr/bin/env python3
"""Visualisation 10 : Trajectoires 3D comparatives sous Object Shift (+3.5 cm, k=8)."""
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
    ensure_result_dirs,
    fig_to_rgb_array,
    find_cached_traces,
    load_trace_npz,
    save_figure,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "10_object_shift_trajectories_k8"


def render_trajectory_figure(traces_by_model: dict[str, dict[str, Any]], task_id: int, ep_idx: int) -> None:
    import matplotlib.pyplot as plt

    ordered = [k for k in ("baseline", "step1", "step2") if k in traces_by_model]
    fig = plt.figure(figsize=(14.8, 6.0), dpi=300)
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax_xy = fig.add_subplot(1, 2, 2)

    # Extract shift positions from first trace that recorded a shift event (prefer step1)
    shift_info = None
    for k in ("step1", "step2", "baseline"):
        if k in traces_by_model and traces_by_model[k]["meta"].get("shift_event"):
            shift_info = traces_by_model[k]["meta"]["shift_event"]
            break

    for m_key in ordered:
        tr = traces_by_model[m_key]
        ee = tr["ee_pos"]
        replan_idxs = tr["replan_step_indices"]
        ok = bool(tr["meta"].get("success"))
        badge = "Succès" if ok else "Échec"
        col = MODEL_META[m_key]["color"]
        edge = MODEL_META[m_key]["edge"]
        ls = "-" if ok else "--"
        lbl = f"{MODEL_META[m_key]['label']} ({badge}, {len(ee)} pas)"

        # 3D trajectory + k=8 replan dots
        ax3d.plot(ee[:, 0], ee[:, 1], ee[:, 2], color=col, lw=2.3, ls=ls, label=lbl)
        r_valid = replan_idxs[replan_idxs < len(ee)]
        ax3d.scatter(
            ee[r_valid, 0], ee[r_valid, 1], ee[r_valid, 2],
            color=col, s=26, edgecolors="white", lw=0.5, zorder=6,
        )
        ax3d.scatter([ee[-1, 0]], [ee[-1, 1]], [ee[-1, 2]], color=col, s=70, marker="o" if ok else "X", edgecolors=edge, lw=0.8)

        # XY top-down view + k=8 replan dots
        ax_xy.plot(ee[:, 0], ee[:, 1], color=col, lw=2.3, ls=ls, label=lbl)
        ax_xy.scatter(
            ee[r_valid, 0], ee[r_valid, 1],
            color=col, s=30, edgecolors="white", lw=0.6, zorder=6,
        )
        ax_xy.scatter([ee[0, 0]], [ee[0, 1]], color="#0f172a", s=55, marker="^", zorder=7)
        ax_xy.scatter([ee[-1, 0]], [ee[-1, 1]], color=col, s=80, marker="o" if ok else "X", edgecolors=edge, lw=0.8, zorder=7)

    # Plot initial & shifted target bowl positions + shift arrow (+3.5 cm)
    if shift_info and shift_info.get("pos_before") and shift_info.get("pos_after"):
        p0 = np.asarray(shift_info["pos_before"], dtype=np.float32)
        p1 = np.asarray(shift_info["pos_after"], dtype=np.float32)
        dist_cm = float(np.linalg.norm(p1[:2] - p0[:2]) * 100.0)

        ax3d.scatter([p0[0]], [p0[1]], [p0[2]], facecolors="none", edgecolors="#dc2626", s=110, lw=2.0, label="Bol initial")
        ax3d.scatter([p1[0]], [p1[1]], [p1[2]], color="#dc2626", s=140, marker="*", edgecolors="black", lw=0.7, label=f"Bol décalé (+{dist_cm:.1f} cm)")
        ax3d.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color="#dc2626", lw=2.0, ls=":")

        ax_xy.scatter([p0[0]], [p0[1]], facecolors="none", edgecolors="#dc2626", s=130, lw=2.2, zorder=8, label="Bol initial")
        ax_xy.scatter([p1[0]], [p1[1]], color="#dc2626", s=170, marker="*", edgecolors="black", lw=0.7, zorder=9, label=f"Bol décalé (+{dist_cm:.1f} cm)")
        ax_xy.annotate(
            "", xy=(p1[0], p1[1]), xytext=(p0[0], p0[1]),
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=2.2),
            zorder=8,
        )

    ax3d.view_init(elev=30, azim=-55)
    ax3d.set_xlabel("X (m)")
    ax3d.set_ylabel("Y (m)")
    ax3d.set_zlabel("Z (m)")
    ax3d.set_title("(a) Trajectoires 3D de la pince + points de replanification (k=8)")

    ax_xy.set_xlabel("X (m)")
    ax_xy.set_ylabel("Y (m)")
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.grid(True)
    ax_xy.spines["top"].set_visible(False)
    ax_xy.spines["right"].set_visible(False)
    ax_xy.legend(loc="best", fontsize=8.2)
    ax_xy.set_title("(b) Vue de dessus (XY) — Récupération après Object Shift")

    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"T{task_id}")
    fig.suptitle(
        f"Object Shift (+3.5 cm, Open-Loop k=8) — {task_short} (épisode {ep_idx})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = save_figure(fig, OUT_DIR / f"object_shift_trajectories_T{task_id}_ep{ep_idx}.png", dpi=300)
    print(f"[10 Shift] saved trajectory PNG: {out_png}")


def render_shift_video(traces_by_model: dict[str, dict[str, Any]], task_id: int, ep_idx: int, stride: int = 2) -> None:
    import matplotlib.pyplot as plt

    ordered = [k for k in ("baseline", "step1", "step2") if k in traces_by_model]
    max_t = max(int(traces_by_model[k]["rgb_front"].shape[0]) for k in ordered)
    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"T{task_id}")
    mp4_path = OUT_DIR / f"object_shift_recovery_T{task_id}_ep{ep_idx}.mp4"

    with VideoWriter(mp4_path, fps=10) as vw:
        for t in range(0, max_t, max(1, stride)):
            fig, axes = plt.subplots(1, len(ordered), figsize=(4.5 * len(ordered), 4.7), dpi=135)
            if len(ordered) == 1:
                axes = [axes]
            for ax, m_key in zip(axes, ordered):
                tr = traces_by_model[m_key]
                T = int(tr["rgb_front"].shape[0])
                ti = min(t, T - 1)
                ax.imshow(tr["rgb_front"][ti])
                shift_ev = tr["meta"].get("shift_event")
                shift_t = shift_ev["step"] if shift_ev else None
                if shift_t is not None and shift_t <= ti <= shift_t + 16:
                    ax.text(
                        0.5, 0.08, f"OBJECT SHIFT +3.5 cm @ t={shift_t}",
                        transform=ax.transAxes, ha="center", va="bottom",
                        color="white", fontsize=8.5, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#ea580c", alpha=0.92),
                    )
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
            fig.suptitle(f"Récupération sous Object Shift (+3.5 cm, k=8) — {task_short} (ep {ep_idx})", fontsize=11.5, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.92])
            vw.append_data(fig_to_rgb_array(fig))
            plt.close(fig)
    print(f"[10 Shift] saved video: {mp4_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Object Shift 3D trajectory comparisons & recovery videos.")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--tasks", nargs="+", type=int, default=[0, 1, 9])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_result_dirs()
    traces = find_cached_traces(regime="object_shift", cache_dir=args.cache_dir)
    print(f"[10 Shift] cached object_shift traces: {len(traces)} -> {[p.name for p in traces]}")
    if args.dry_run:
        print("[10 Shift] DRY-RUN complete.")
        return

    if not traces:
        print("ERREUR: aucune trace object_shift dans _cache_traces/. Lancez collect_rollout_traces.py.", file=sys.stderr)
        sys.exit(1)

    setup_pub_style()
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
        render_trajectory_figure(by_model, tid, ep)
        if not args.no_video:
            render_shift_video(by_model, tid, ep, stride=4 if args.smoke_test else args.stride)


if __name__ == "__main__":
    main()
