#!/usr/bin/env python3
"""Visualisation 08 : Pyramide multi-échelle PTv3 (5 étages) & comparatif 3 panneaux Stage 0."""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    BASELINE_CKPT,
    CACHE_DIR,
    LIBERO_SPATIAL_SHORT,
    RESULT_ROOT,
    depth_to_world_grid,
    ensure_result_dirs,
    find_cached_traces,
    get_available_models,
    load_pointact_model,
    load_trace_npz,
    patch_ptv3_hilbert_only,
    project_points_to_rgb,
    run_instrumented_forward,
    save_figure,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "08_ptv3_multiscale_windows"


def _window_colors(k_win: int) -> list:
    import matplotlib.pyplot as plt

    if k_win <= 6:
        return ["#2563eb", "#f97316", "#16a34a", "#9333ea", "#dc2626", "#0891b2"][:k_win]
    cmap = plt.get_cmap("tab20" if k_win <= 20 else "gist_ncar")
    return [cmap(i / max(1, k_win - 1)) for i in range(k_win)]


def _draw_stage0_windows_on_ax(ax, rgb, xyz_w, wids, k_win, intr, extr, title: str, show_legend: bool = False) -> None:
    ax.imshow(rgb)
    u, v, zc, ok = project_points_to_rgb(xyz_w, intr, extr, rgb.shape[0], rgb.shape[1])
    palette = _window_colors(k_win)
    # Paint farther points first
    order = np.flatnonzero(ok)
    order = order[np.argsort(-zc[order])]
    cols = [palette[int(wids[i]) % len(palette)] for i in order]
    ax.scatter(u[order], v[order], s=9.5, alpha=0.72, c=cols, edgecolors="none", rasterized=True)
    if show_legend and k_win <= 8:
        for k in range(k_win):
            m = ok & (wids == k)
            if m.any():
                ax.scatter([], [], s=35, color=palette[k], label=f"$W_{k+1}$ ({int(m.sum())} pts)")
        ax.legend(loc="lower left", fontsize=8.2)
    ax.set_xlim(0, rgb.shape[1] - 1)
    ax.set_ylim(rgb.shape[0] - 1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)


def main() -> None:
    ap = argparse.ArgumentParser(description="Visualize PTv3 5-stage pyramid and 3-way Stage 0 window comparison.")
    ap.add_argument("--model", default="step1", choices=["step1", "step2", "baseline"])
    ap.add_argument("--step1-ckpt", type=Path, default=None)
    ap.add_argument("--step2-ckpt", type=Path, default=None)
    ap.add_argument("--hilbert-only", action="store_true", help="Use Hilbert-only order for the 5-stage pyramid")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--step", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt, step1_ckpt=args.step1_ckpt)
    m_key = args.model if args.model in models else next(iter(models))
    traces = find_cached_traces(model=m_key, regime="none", task_id=args.task_id, cache_dir=args.cache_dir)
    if not traces:
        traces = find_cached_traces(regime="none", cache_dir=args.cache_dir)

    print(
        f"[08 Multiscale] model={m_key} ({models[m_key]['ckpt']}) | hilbert_only={args.hilbert_only} | "
        f"trace={traces[0].name if traces else '<none>'}"
    )
    print(f"[08 Multiscale] 3-panel comparison: Baseline ({BASELINE_CKPT.name}) vs Option B v2 Natif vs Hilbert-seul")
    if args.dry_run:
        print("[08 Multiscale] DRY-RUN complete (no GPU used).")
        return

    if not traces:
        print("ERREUR: aucune trace nominale trouvée dans _cache_traces/.", file=sys.stderr)
        sys.exit(1)

    setup_pub_style()
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import torch

    tr = load_trace_npz(traces[0])
    tid = int(tr["meta"]["task_id"])
    t = min(args.step, int(tr["rgb_front"].shape[0]) - 1)
    rgb = tr["rgb_front"][t]
    intr, extr = tr["intrinsic_front"], tr["extrinsic_front"]
    pts_hw3 = depth_to_world_grid(tr["depth_front"][t].astype(np.float32), intr, extr)
    state_raw = tr["state_raw"][t]
    task_desc = tr["meta"]["task_description"]
    ws = tr["meta"]["points_workspace"]

    # Load Option B v2 natively first (we will also patch it in-place for Panel 3!)
    model, processor = load_pointact_model(models[m_key]["ckpt"], device="cuda", hilbert_only=False)
    _, rec_native, center_native = run_instrumented_forward(
        model, processor, rgb, state_raw, task_desc,
        points_front_hw3=pts_hw3, points_workspace=ws, seed=args.seed, capture_bwsa=False,
    )

    # Patch in-place to Hilbert-only on the exact same model & scene (zero extra load!)
    patch_ptv3_hilbert_only(model)
    _, rec_hilbert, center_hilbert = run_instrumented_forward(
        model, processor, rgb, state_raw, task_desc,
        points_front_hw3=pts_hw3, points_workspace=ws, seed=args.seed, capture_bwsa=False,
    )
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()

    records = rec_hilbert if args.hilbert_only else rec_native
    center = center_hilbert if args.hilbert_only else center_native

    # 1) 5-Stage Pyramid Figure (300 DPI)
    fig = plt.figure(figsize=(18.5, 4.9), dpi=300)
    s0_xyz = records["stages"][0]["coord"] + center[None, :]
    xlim = (float(s0_xyz[:, 0].min()) - 0.03, float(s0_xyz[:, 0].max()) + 0.03)
    ylim = (float(s0_xyz[:, 1].min()) - 0.03, float(s0_xyz[:, 1].max()) + 0.03)
    zlim = (float(s0_xyz[:, 2].min()) - 0.02, float(s0_xyz[:, 2].max()) + 0.04)

    pt_sizes = [2.2, 5.5, 16.0, 42.0, 110.0]
    axes = []
    for s in range(5):
        ax = fig.add_subplot(1, 5, s + 1, projection="3d")
        axes.append(ax)
        st = records["stages"][s]
        xyz = st["coord"] + center[None, :]
        wids = st["window_ids"]
        n_pts, ch, k_win = st["n_pts"], st["channels"], st["num_windows"]

        if k_win > 1 and wids is not None:
            pal = _window_colors(k_win)
            cols = [pal[int(w) % len(pal)] for w in wids]
            ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=cols, s=pt_sizes[s], alpha=0.84, depthshade=False, rasterized=True)
            k_lbl = f"K = {k_win} fenêtres $W_1..W_{{{k_win}}}$"
        else:
            seq_idx = np.linspace(0.0, 1.0, len(xyz))
            ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=seq_idx, cmap="viridis", s=pt_sizes[s], alpha=0.92, depthshade=False, rasterized=True)
            k_lbl = "K = 1 (fenêtre globale)"

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.view_init(elev=33, azim=-55)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        title_col = "#b45309" if s in (3, 4) else "#0f172a"
        ax.set_title(
            f"Stage {s}\n{n_pts:,} pts · {ch} ch\n{k_lbl}",
            fontsize=10,
            color=title_col,
            fontweight="bold",
            pad=4,
        )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.06, wspace=0.03)
    pos3 = axes[3].get_position()
    pos4 = axes[4].get_position()
    rect = patches.FancyBboxPatch(
        (pos3.x0 - 0.006, pos3.y0 - 0.03),
        (pos4.x1 - pos3.x0) + 0.012,
        (pos3.y1 - pos3.y0) + 0.16,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        linewidth=2.2,
        edgecolor="#d97706",
        facecolor="#fef3c7",
        alpha=0.28,
        transform=fig.transFigure,
        zorder=-1,
    )
    fig.patches.append(rect)
    fig.text(
        (pos3.x0 + pos4.x1) / 2,
        pos3.y0 - 0.045,
        "Gated Point Cross-Attention active (Stages 3 & 4)",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#b45309",
    )

    mode_lbl = "Hilbert seul" if args.hilbert_only else "Option B v2"
    fig.suptitle(
        f"Pyramide multi-échelle PTv3 / Concerto ({mode_lbl}) & fenêtres $W_k$ — {LIBERO_SPATIAL_SHORT.get(tid, f'T{tid}')}",
        fontsize=13.5,
        fontweight="bold",
    )
    out_png = save_figure(fig, OUT_DIR / f"ptv3_multiscale_windows_pyramid_T{tid}.png", dpi=300)
    print(f"[08 Multiscale] saved pyramid PNG: {out_png}")

    # 2) Companion 2D RGB projection of Stage 0 windows W_1..W_K
    st0 = records["stages"][0]
    fig_r, ax_r = plt.subplots(figsize=(6.2, 5.8), dpi=300)
    _draw_stage0_windows_on_ax(
        ax_r, rgb, s0_xyz, st0["window_ids"], st0["num_windows"], intr, extr,
        title=f"Fenêtres PTv3 Stage 0 ({mode_lbl}, K = {st0['num_windows']}) sur RGB",
        show_legend=(st0["num_windows"] <= 8),
    )
    save_figure(fig_r, OUT_DIR / f"ptv3_stage0_windows_on_rgb_T{tid}.png", dpi=300)

    # 3) Dedicated 3-panel comparative figure (Stage 0 projected onto RGB, same scene):
    #    Baseline (1024, Z+Hilbert) | Option B v2 Natif (128, Z+Hilbert) | Option B v2 Hilbert seul (128, Hilbert)
    if (BASELINE_CKPT / "config.json").exists():
        b_model, b_proc = load_pointact_model(BASELINE_CKPT, device="cuda", hilbert_only=False)
        _, rec_base, center_base = run_instrumented_forward(
            b_model, b_proc, rgb, state_raw, task_desc,
            points_front_hw3=pts_hw3, points_workspace=ws, seed=args.seed, capture_bwsa=False,
        )
        del b_model, b_proc
        gc.collect()
        torch.cuda.empty_cache()

        st_b = rec_base["stages"][0]
        st_n = rec_native["stages"][0]
        st_h = rec_hilbert["stages"][0]
        ps_b = rec_base["attn"][(0, 0)]["patch_size"]
        ps_n = rec_native["attn"][(0, 0)]["patch_size"]
        ps_h = rec_hilbert["attn"][(0, 0)]["patch_size"]

        fig_3, ax3 = plt.subplots(1, 3, figsize=(15.6, 5.2), dpi=300)
        _draw_stage0_windows_on_ax(
            ax3[0], rgb, st_b["coord"] + center_base[None, :], st_b["window_ids"], st_b["num_windows"],
            intr, extr,
            title=f"(1) Baseline — patch={ps_b}, Z + Hilbert\nK = {st_b['num_windows']} fenêtres ({st_b['n_pts']:,} pts)",
            show_legend=True,
        )
        _draw_stage0_windows_on_ax(
            ax3[1], rgb, st_n["coord"] + center_native[None, :], st_n["window_ids"], st_n["num_windows"],
            intr, extr,
            title=f"(2) Option B v2 Natif — patch={ps_n}, Z + Hilbert\nK = {st_n['num_windows']} fenêtres ({st_n['n_pts']:,} pts)",
            show_legend=False,
        )
        _draw_stage0_windows_on_ax(
            ax3[2], rgb, st_h["coord"] + center_hilbert[None, :], st_h["window_ids"], st_h["num_windows"],
            intr, extr,
            title=f"(3) Option B v2 Hilbert seul — patch={ps_h}, Hilbert\nK = {st_h['num_windows']} fenêtres ({st_h['n_pts']:,} pts)",
            show_legend=False,
        )
        fig_3.suptitle(
            f"Comparaison du découpage en fenêtres PTv3 (Stage 0 sur RGB) — {LIBERO_SPATIAL_SHORT.get(tid, f'T{tid}')}",
            fontsize=13,
            fontweight="bold",
        )
        fig_3.tight_layout(rect=[0, 0, 1, 0.93])
        out_3 = save_figure(fig_3, OUT_DIR / f"ptv3_stage0_windows_comparison_3way_T{tid}.png", dpi=300)
        print(f"[08 Multiscale] saved 3-panel comparison PNG: {out_3}")


if __name__ == "__main__":
    main()
