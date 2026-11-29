#!/usr/bin/env python3
"""Visualizations 01-04: Language-Guided Window Pooling (alpha_k) — Videos MP4 & 300 DPI Poster PNGs.

  01 (Format A):  RGB front view + reprojected 3D point heatmap (alpha_k) + synchronized curves
  02 (Format B):  Split-screen RGB + fixed isometric 3D point cloud (alpha_k) + 16-step action chunk
  03 (Format C):  Counterfactual (EXACT same 3D scene & RGB, 2 different language instructions + Delta alpha_k)
  04 (Format AC): Panoramic 300 DPI Poster PNG (top: counterfactual + baseline uniform; bottom: 4 key phases)
                  + combined A+C MP4 video.

Replays cached rollout traces from `visualisation/result/_cache_traces/` through the instrumented
model inside the `pointact` conda env (GPU).
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    CACHE_DIR,
    DEFAULT_WORKSPACE,
    LIBERO_SPATIAL_SHORT,
    LIBERO_SPATIAL_TASKS,
    MODEL_META,
    RESULT_ROOT,
    VideoWriter,
    aggregate_stage_point_weights,
    chunk_to_3d_trajectory,
    depth_to_world_grid,
    ensure_result_dirs,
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

OUT_A = RESULT_ROOT / "01_window_pooling_format_A_rgb_heatmap"
OUT_B = RESULT_ROOT / "02_window_pooling_format_B_3d_chunk"
OUT_C = RESULT_ROOT / "03_window_pooling_format_C_counterfactual"
OUT_AC = RESULT_ROOT / "04_window_pooling_format_AC_poster"
DATA_YAML = REPO_ROOT / "experiments/2_libero/data_configs/data-libero-spatial-point-frontview.yaml"

PHASE_NAMES = ["Approche", "Pré-saisie", "Saisie / Transport", "Dépôt"]

# Format C — Type A : Comparatif inter-tâches sur leurs VRAIES scènes 3D respectives (pas de Δα_k)
CROSS_TASK_SCENE_PAIRS = [
    (0, 4),  # Vraie scène T0 (bol entre assiette & ramequin) vs vraie scène T4 (bol dans le tiroir ouvert)
    (0, 5),  # Vraie scène T0 (bol entre assiette & ramequin) vs vraie scène T5 (bol sur le ramequin)
]

# Format C — Type B : Vrai test contrefactuel sur la MÊME scène 3D (2 bols réellement présents dans la scène)
COUNTERFACTUAL_PAIRS = [
    (0, 1),  # Scène T0 : bol entre assiette & ramequin (T0) vs bol à côté du ramequin (T1) — 2 bols à droite
    (5, 3),  # Scène T5 : bol sur le ramequin (T5) vs bol sur la boîte à biscuits (T3) — 2 bols visibles
    (4, 9),  # Scène T4 : bol dans le tiroir du haut (T4) vs bol sur le meuble en bois (T9) — 2 bols visibles
]


def _normalize_weights_for_cmap(w: np.ndarray, uniform: float) -> tuple[np.ndarray, float, float]:
    """Return robust (vmin, vmax) around uniform 1/K so subtle and sharp alpha_k contrasts are both visible."""
    lo = float(np.percentile(w, 2))
    hi = float(np.percentile(w, 98))
    span = max(hi - lo, 0.02)
    vmin = max(0.0, min(lo, uniform - 0.5 * span))
    vmax = min(1.0, max(hi, uniform + 0.5 * span))
    if vmax - vmin < 1e-4:
        vmin, vmax = max(0.0, uniform - 0.05), min(1.0, uniform + 0.05)
    return w, vmin, vmax


def _draw_rgb_heatmap_overlay(
    ax,
    rgb: np.ndarray,
    xyz_world: np.ndarray,
    weights: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str = "turbo",
    title: str = "",
    point_size: float = 10.0,
    alpha_pts: float = 0.72,
):
    ax.imshow(rgb)
    u, v, z_cam, valid = project_points_to_rgb(xyz_world, intrinsic, extrinsic, rgb.shape[0], rgb.shape[1])
    # Draw farther points first, high-weight / closer points on top
    idx = np.flatnonzero(valid)
    order = idx[np.argsort(-z_cam[idx])]
    sc = ax.scatter(
        u[order],
        v[order],
        c=weights[order],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=point_size,
        alpha=alpha_pts,
        edgecolors="none",
        rasterized=True,
    )
    ax.set_xlim(0, rgb.shape[1] - 1)
    ax.set_ylim(rgb.shape[0] - 1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.5, pad=6)
    return sc


def _reconstruct_frame_inputs(trace: dict[str, Any], t: int):
    rgb = trace["rgb_front"][t]
    intr = trace["intrinsic_front"]
    extr = trace["extrinsic_front"]
    if trace.get("points_n6_list") is not None:
        pts_hw3 = None
        pts_n6 = trace["points_n6_list"][t]
    else:
        depth = trace["depth_front"][t].astype(np.float32)
        pts_hw3 = depth_to_world_grid(depth, intr, extr)
        pts_n6 = None
    state_raw = trace["state_raw"][t]
    ws = trace["meta"]["points_workspace"]
    return rgb, pts_hw3, pts_n6, state_raw, intr, extr, ws


def _run_forward_with_ctx_capture(
    model,
    processor,
    rgb: np.ndarray,
    state_raw: np.ndarray,
    task_text: str,
    *,
    points_front_hw3: np.ndarray | None = None,
    points_n6: np.ndarray | None = None,
    points_workspace: dict | None = None,
    seed: int = 7,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray, dict[str, Any]]:
    """Run deterministic forward pass while capturing VLM `input_ids`, `point.context`, and `context_lang`."""
    captured: dict[str, Any] = {
        "input_ids": None,
        "ctx_lang": None,
        "ctx_mean": None,
        "ctx_len": 0,
    }
    handles = []

    def _emb_pre_hook(_mod, args):
        if args and args[0] is not None:
            captured["input_ids"] = args[0][0].detach().cpu().numpy().copy()

    def _ptv3_pre_hook(_mod, args):
        if args and isinstance(args[0], dict):
            batch_d = args[0]
            ctx = batch_d.get("context")
            if ctx is not None:
                captured["ctx_mean"] = ctx.detach().float().mean(dim=0).cpu().numpy().copy()
                captured["ctx_len"] = int(ctx.shape[0])
            ctx_lang = batch_d.get("context_lang")
            if ctx_lang is not None:
                captured["ctx_lang"] = ctx_lang[0].detach().float().cpu().numpy().copy()

    try:
        emb_mod = model.get_input_embeddings()
        if emb_mod is not None:
            handles.append(emb_mod.register_forward_pre_hook(_emb_pre_hook))
        handles.append(model.ptv3_model.ptv3_model.register_forward_pre_hook(_ptv3_pre_hook))
        pred_chunk, records, point_center = run_instrumented_forward(
            model,
            processor,
            rgb,
            state_raw,
            task_text,
            points_front_hw3=points_front_hw3,
            points_n6=points_n6,
            points_workspace=points_workspace,
            seed=seed,
            capture_bwsa=False,
        )
    finally:
        for h in handles:
            h.remove()

    # Effective context vector fed to LangWindowPool (ctx_lang for v2, else mean point.context)
    captured["ctx_effective"] = (
        captured["ctx_lang"] if captured["ctx_lang"] is not None else captured["ctx_mean"]
    )
    return pred_chunk, records, point_center, captured


def _log_counterfactual_audit(
    t1_id: int,
    t2_id: int,
    rec1: dict[str, Any],
    rec2: dict[str, Any],
    ctx1_info: dict[str, Any],
    ctx2_info: dict[str, Any],
    stages: tuple[int, ...] = (0, 1, 2, 3),
) -> dict[str, Any]:
    """Audit counterfactual VLM encoding (`input_ids` & `||ctx_1 - ctx_2||_2`) and per-stage `max(|Δα_k|)`."""
    ids1, ids2 = ctx1_info.get("input_ids"), ctx2_info.get("input_ids")
    same_ids = (ids1 is not None and ids2 is not None and np.array_equal(ids1, ids2))
    len1 = int(len(ids1)) if ids1 is not None else -1
    len2 = int(len(ids2)) if ids2 is not None else -1

    c1, c2 = ctx1_info.get("ctx_effective"), ctx2_info.get("ctx_effective")
    cm1, cm2 = ctx1_info.get("ctx_mean"), ctx2_info.get("ctx_mean")
    ctx_l2 = float(np.linalg.norm(c1 - c2)) if (c1 is not None and c2 is not None) else 0.0
    ctx_mean_l2 = float(np.linalg.norm(cm1 - cm2)) if (cm1 is not None and cm2 is not None) else 0.0

    stage_max_deltas: dict[int, float] = {}
    for s in stages:
        _, w1_s, _, _ = aggregate_stage_point_weights(rec1, stage=s)
        _, w2_s, _, _ = aggregate_stage_point_weights(rec2, stage=s)
        stage_max_deltas[s] = float(np.max(np.abs(w1_s - w2_s)))

    stage_str = " | ".join(f"S{s}: max|Δα_k|={stage_max_deltas[s]:.5f}" for s in stages)
    print(
        f"[03 Format C | Audit Contrefactuel T{t1_id} vs T{t2_id}] "
        f"input_ids_diff={not same_ids} (len {len1} vs {len2}) | "
        f"||ctx_1 - ctx_2||_2 = {ctx_l2:.6f} (ctx_mean L2 = {ctx_mean_l2:.6f}) | {stage_str}"
    )

    if ctx_l2 == 0.0 or same_ids:
        msg = (
            f"[03 Format C | WARNING] Contexte VLM identique entre Pass 1 (T{t1_id}) et Pass 2 (T{t2_id}) ! "
            f"||ctx_1 - ctx_2||_2 = {ctx_l2:.6f}, same_input_ids = {same_ids}."
        )
        print(msg, file=sys.stderr)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    return {
        "same_ids": same_ids,
        "ctx_l2": ctx_l2,
        "ctx_mean_l2": ctx_mean_l2,
        "stage_max_deltas": stage_max_deltas,
    }


def _load_lmdb_trace_for_task(
    task_id: int,
    ref_trace: dict[str, Any],
    max_steps: int = 80,
) -> dict[str, Any] | None:
    """Fallback loader: extract one real episode for `task_id` from LeRobot LMDB dataset."""
    if not DATA_YAML.exists():
        return None
    try:
        os.environ.setdefault("DATASET_NUM_PROCESSES", "1")
        from pointact.data.robot.multi_data import MultiLeRobotDataset
        from pointact.data.schema import DataConfig

        data_cfg = DataConfig.from_yaml(str(DATA_YAML))
        ds = MultiLeRobotDataset(
            data_configs=data_cfg.lerobot_datasets,
            image_transforms=None,
            video_backend="torchcodec",
            chunk_size=16,
            max_state_dim=64,
        )
        sub = ds._datasets[0]
        hf = sub.hf_dataset
        task_col = hf["task_index"]
        ep_col = hf["episode_index"]
        tasks_meta = getattr(sub.meta, "tasks", {})
        text_to_tid = {v.strip().lower(): k for k, v in LIBERO_SPATIAL_TASKS.items()}

        target_ep = None
        for idx in range(0, len(hf), max(1, len(hf) // 2000)):
            t_idx = int(task_col[idx].item()) if hasattr(task_col[idx], "item") else int(task_col[idx])
            t_str = str(tasks_meta.get(t_idx, "")).strip().lower()
            tid = text_to_tid.get(t_str, t_idx % 10)
            if tid == task_id:
                target_ep = int(ep_col[idx].item()) if hasattr(ep_col[idx], "item") else int(ep_col[idx])
                break
        if target_ep is None:
            return None

        ep_indices = [
            i for i in range(len(hf))
            if (int(ep_col[i].item()) if hasattr(ep_col[i], "item") else int(ep_col[i])) == target_ep
        ]
        if len(ep_indices) > max_steps:
            sel = np.linspace(0, len(ep_indices) - 1, max_steps, dtype=int)
            ep_indices = [ep_indices[int(k)] for k in sel]

        rgbs, pcs, states = [], [], []
        for idx in ep_indices:
            row = hf[idx]
            fr_idx = int(row["frame_index"].item())
            item = sub.add_video_frames(dict(row), target_ep, {})
            img_t = item[sub.select_video_keys_for_vlm[0]]
            if hasattr(img_t, "numpy"):
                rgb = (img_t.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            else:
                rgb = np.asarray(img_t, dtype=np.uint8)
            pc = sub.filter_point_cloud_by_workspace(sub.load_point_cloud(target_ep, fr_idx))
            rgbs.append(rgb)
            pcs.append(pc)
            states.append(np.asarray(row["observation.state"], dtype=np.float32))

        states_arr = np.stack(states, axis=0)
        return {
            "rgb_front": np.stack(rgbs, axis=0),
            "points_n6_list": pcs,
            "state_raw": states_arr,
            "ee_pos": states_arr[:, :3],
            "intrinsic_front": ref_trace["intrinsic_front"],
            "extrinsic_front": ref_trace["extrinsic_front"],
            "replan_step_indices": np.array([], dtype=np.int32),
            "pred_chunks": np.zeros((0, 16, 8), dtype=np.float32),
            "meta": {
                "task_id": task_id,
                "episode_idx": target_ep,
                "task_description": LIBERO_SPATIAL_TASKS[task_id],
                "points_workspace": sub.points_workspace or DEFAULT_WORKSPACE,
                "source": "lmdb",
            },
        }
    except Exception as exc:
        print(f"[03 Format C] LMDB fallback unavailable for T{task_id}: {exc}", file=sys.stderr)
        return None


def _resolve_trace_for_task(
    task_id: int,
    model_key: str,
    cache_dir: Path,
    ref_trace: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve a real nominal trace for `task_id` from `_cache_traces/` (or LMDB fallback)."""
    for m_filter in (model_key, None):
        found = find_cached_traces(model=m_filter, regime="none", task_id=task_id, cache_dir=cache_dir)
        if found:
            return load_trace_npz(found[0])
    return _load_lmdb_trace_for_task(task_id, ref_trace)


def _nearest_chunk_for_step(trace: dict[str, Any], t: int) -> tuple[np.ndarray | None, int]:
    replan_idxs = trace["replan_step_indices"]
    chunks = trace["pred_chunks"]
    if len(replan_idxs) == 0 or len(chunks) == 0:
        return None, 0
    pos = int(np.searchsorted(replan_idxs, t, side="right")) - 1
    pos = max(0, min(pos, len(chunks) - 1))
    return chunks[pos], int(replan_idxs[pos])


def analyze_trace_sequence(
    model,
    processor,
    trace: dict[str, Any],
    task_override: str | None = None,
    stride: int = 2,
    max_frames: int | None = None,
    seed: int = 7,
) -> list[dict[str, Any]]:
    """Replay frames of a trace through instrumented forward pass and collect per-frame alpha_k data."""
    num_steps = int(trace["rgb_front"].shape[0])
    step_list = list(range(0, num_steps, max(1, stride)))
    if (num_steps - 1) not in step_list:
        step_list.append(num_steps - 1)
    if max_frames is not None:
        step_list = step_list[:max_frames]

    task_text = task_override or trace["meta"]["task_description"]
    results = []
    for t in step_list:
        rgb, pts_hw3, pts_n6, state_raw, intr, extr, ws = _reconstruct_frame_inputs(trace, t)
        pred_chunk, records, _ = run_instrumented_forward(
            model,
            processor,
            rgb,
            state_raw,
            task_text,
            points_front_hw3=pts_hw3,
            points_n6=pts_n6,
            points_workspace=ws,
            seed=seed,
            capture_bwsa=False,
        )
        xyz_w, w_pts, alphas, summary = aggregate_stage_point_weights(records, stage=0)
        results.append(
            {
                "t": t,
                "rgb": rgb,
                "xyz_world": xyz_w,
                "weights": w_pts,
                "alphas": alphas,
                "summary": summary,
                "ee_pos": trace["ee_pos"][t],
                "pred_chunk": pred_chunk,
                "intrinsic": intr,
                "extrinsic": extr,
            }
        )
    return results


# -----------------------------------------------------------------------------
# Format A: RGB + 3D Heatmap Overlay + Synchronized Curves
# -----------------------------------------------------------------------------
def render_format_A(seq: list[dict[str, Any]], trace: dict[str, Any], tag: str, make_video: bool = True) -> None:
    import matplotlib.pyplot as plt

    times = np.array([f["t"] for f in seq])
    max_alphas = np.array([f["summary"]["max_alpha"] for f in seq])
    uniforms = np.array([f["summary"]["uniform"] for f in seq])
    norm_ents = np.array([f["summary"]["norm_entropy"] for f in seq])
    all_w = np.concatenate([f["weights"] for f in seq])
    _, vmin, vmax = _normalize_weights_for_cmap(all_w, float(np.median(uniforms)))
    task_id = int(trace["meta"]["task_id"])
    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"Task {task_id}")
    status = "Succès" if trace["meta"].get("success") else "Échec"

    def build_frame_fig(idx: int):
        f = seq[idx]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.05, 1.15]})
        sc = _draw_rgb_heatmap_overlay(
            axes[0],
            f["rgb"],
            f["xyz_world"],
            f["weights"],
            f["intrinsic"],
            f["extrinsic"],
            vmin,
            vmax,
            cmap="turbo",
            title=f"RGB + Pondération 3D $\\alpha_k$ (t = {f['t']}, K = {f['summary']['K']})",
        )
        cbar = fig.colorbar(sc, ax=axes[0], fraction=0.046, pad=0.03)
        cbar.set_label("Poids de fenêtre $\\alpha_k$", fontsize=9)
        cbar.ax.axhline(f["summary"]["uniform"], color="white", lw=1.4, ls="--")

        ax_r = axes[1]
        ax_r.plot(times, max_alphas, color="#dc2626", lw=2.0, label="$\\max_k \\alpha_k$ (LangPool)")
        ax_r.plot(times, uniforms, color="#64748b", lw=1.5, ls="--", label="Uniforme $1/K$ (Baseline)")
        ax_r.axvline(f["t"], color="#0f172a", lw=1.3, ls=":")
        ax_r.scatter([f["t"]], [max_alphas[idx]], color="#dc2626", s=50, zorder=5)
        ax_r.set_xlabel("Pas de temps $t$")
        ax_r.set_ylabel("Concentration $\\max_k \\alpha_k$", color="#dc2626")
        ax_r.set_ylim(0.0, min(1.05, max(0.65, float(max_alphas.max()) * 1.18)))
        ax_r.grid(True)
        ax_r.spines["top"].set_visible(False)

        ax_r2 = ax_r.twinx()
        ax_r2.plot(times, norm_ents, color="#2563eb", lw=1.8, ls="-.", label="$H(\\alpha)/\\log(K)$")
        ax_r2.axhline(1.0, color="#93c5fd", lw=1.0, ls=":")
        ax_r2.scatter([f["t"]], [norm_ents[idx]], color="#2563eb", s=40, zorder=5)
        ax_r2.set_ylabel("Entropie normalisée $H(\\alpha)/\\log(K)$", color="#2563eb")
        ax_r2.set_ylim(0.0, 1.08)
        ax_r2.spines["top"].set_visible(False)

        h1, l1 = ax_r.get_legend_handles_labels()
        h2, l2 = ax_r2.get_legend_handles_labels()
        ax_r.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8.5)
        ax_r.set_title("Sélectivité temporelle — LangPool vs Mean Pooling", fontsize=10.5)

        fig.suptitle(
            f"Format A — Language-Guided Window Pooling | {task_short} ({status})",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig

    if make_video:
        mp4_path = OUT_A / f"format_A_{tag}.mp4"
        with VideoWriter(mp4_path, fps=8) as vw:
            for i in range(len(seq)):
                fig = build_frame_fig(i)
                vw.append_data(fig_to_rgb_array(fig))
                plt.close(fig)
        print(f"[01 Format A] saved video: {mp4_path}")

    # 4-keyframe poster strip + individual high-res keyframes (300 DPI)
    kidxs = select_keyframe_indices(len(seq), 4)
    fig_strip, axes = plt.subplots(1, len(kidxs), figsize=(4.0 * len(kidxs), 4.3), dpi=300)
    if len(kidxs) == 1:
        axes = [axes]
    sc_last = None
    for j, ki in enumerate(kidxs):
        f = seq[ki]
        phase = PHASE_NAMES[min(j, len(PHASE_NAMES) - 1)]
        sc_last = _draw_rgb_heatmap_overlay(
            axes[j],
            f["rgb"],
            f["xyz_world"],
            f["weights"],
            f["intrinsic"],
            f["extrinsic"],
            vmin,
            vmax,
            title=f"{phase} (t={f['t']})\nmax $\\alpha_k$={f['summary']['max_alpha']:.2f} vs 1/K={f['summary']['uniform']:.2f}",
        )
        # Also save individual keyframe PNG at 300 DPI
        fig_ind, ax_ind = plt.subplots(figsize=(4.8, 4.6), dpi=300)
        sc_i = _draw_rgb_heatmap_overlay(
            ax_ind,
            f["rgb"],
            f["xyz_world"],
            f["weights"],
            f["intrinsic"],
            f["extrinsic"],
            vmin,
            vmax,
            title=f"{task_short} — {phase} (t={f['t']})",
            point_size=12.0,
        )
        cb_i = fig_ind.colorbar(sc_i, ax=ax_ind, fraction=0.046, pad=0.03)
        cb_i.set_label("Poids $\\alpha_k$")
        save_figure(fig_ind, OUT_A / f"format_A_{tag}_keyframe{j}_t{f['t']}.png")

    fig_strip.subplots_adjust(right=0.91, wspace=0.08, top=0.80)
    cax = fig_strip.add_axes([0.925, 0.14, 0.015, 0.64])
    cb = fig_strip.colorbar(sc_last, cax=cax)
    cb.set_label("Poids de fenêtre $\\alpha_k$")
    fig_strip.suptitle(
        f"Format A — Évolution de $\\alpha_k$ (Language-Guided Window Pooling) | {task_short}",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig_strip, OUT_A / f"format_A_{tag}_keyframes_strip.png")
    print(f"[01 Format A] saved strip & keyframes in {OUT_A}")


# -----------------------------------------------------------------------------
# Format B: Split-Screen RGB + Fixed Isometric 3D Cloud + 16-Step Action Chunk
# -----------------------------------------------------------------------------
def render_format_B(seq: list[dict[str, Any]], trace: dict[str, Any], tag: str, make_video: bool = True) -> None:
    import matplotlib.pyplot as plt

    all_w = np.concatenate([f["weights"] for f in seq])
    uniform = float(np.median([f["summary"]["uniform"] for f in seq]))
    _, vmin, vmax = _normalize_weights_for_cmap(all_w, uniform)

    # Fixed 3D bounding box across entire episode to eliminate camera jitter
    all_xyz = np.concatenate([f["xyz_world"] for f in seq[:: max(1, len(seq) // 8)]], axis=0)
    xlim = (float(np.percentile(all_xyz[:, 0], 1)) - 0.04, float(np.percentile(all_xyz[:, 0], 99)) + 0.04)
    ylim = (float(np.percentile(all_xyz[:, 1], 1)) - 0.04, float(np.percentile(all_xyz[:, 1], 99)) + 0.04)
    zlim = (float(trace["meta"].get("table_height", 0.907)) - 0.02, float(np.percentile(all_xyz[:, 2], 99.5)) + 0.08)

    delta_scale = float(trace["meta"].get("delta_scale", 0.05))
    task_id = int(trace["meta"]["task_id"])
    task_short = LIBERO_SPATIAL_SHORT.get(task_id, f"Task {task_id}")

    def build_frame_fig(idx: int):
        f = seq[idx]
        chunk, replan_t = _nearest_chunk_for_step(trace, f["t"])
        if chunk is None:
            chunk = f["pred_chunk"]
        traj = chunk_to_3d_trajectory(f["ee_pos"], chunk, step_scale=delta_scale)

        fig = plt.figure(figsize=(12.2, 5.2), dpi=150)
        ax_rgb = fig.add_subplot(1, 2, 1)
        ax_3d = fig.add_subplot(1, 2, 2, projection="3d")

        ax_rgb.imshow(f["rgb"])
        u_ee, v_ee, _, valid_ee = project_points_to_rgb(
            f["ee_pos"][None, :], f["intrinsic"], f["extrinsic"], f["rgb"].shape[0], f["rgb"].shape[1]
        )
        if valid_ee[0]:
            ax_rgb.scatter([u_ee[0]], [v_ee[0]], c="#22c55e", s=95, marker="*", edgecolors="black", lw=0.7)
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])
        ax_rgb.set_title(f"Vue simulateur RGB (t = {f['t']}, replan @ t={replan_t})", fontsize=10.5)

        xyz = f["xyz_world"]
        w = f["weights"]
        sc = ax_3d.scatter(
            xyz[:, 0],
            xyz[:, 1],
            xyz[:, 2],
            c=w,
            cmap="turbo",
            vmin=vmin,
            vmax=vmax,
            s=3.5,
            alpha=0.58,
            depthshade=False,
            rasterized=True,
        )
        # 16-step chunk: first 8 executed (solid green), next 8 horizon (dashed orange)
        ax_3d.plot(
            traj[:9, 0], traj[:9, 1], traj[:9, 2],
            color="#16a34a", lw=2.8, label="Exécuté (pas 1–8, k=8)"
        )
        ax_3d.plot(
            traj[8:, 0], traj[8:, 1], traj[8:, 2],
            color="#f97316", lw=2.2, ls="--", label="Horizon futur (pas 9–16)"
        )
        ax_3d.scatter(
            [f["ee_pos"][0]], [f["ee_pos"][1]], [f["ee_pos"][2]],
            color="#16a34a", s=90, marker="*", edgecolors="black", lw=0.7, zorder=10, label="Pince (EE)"
        )
        ax_3d.set_xlim(*xlim)
        ax_3d.set_ylim(*ylim)
        ax_3d.set_zlim(*zlim)
        ax_3d.view_init(elev=32, azim=-55)
        ax_3d.set_xlabel("X (m)", fontsize=8.5, labelpad=2)
        ax_3d.set_ylabel("Y (m)", fontsize=8.5, labelpad=2)
        ax_3d.set_zlabel("Z (m)", fontsize=8.5, labelpad=2)
        ax_3d.tick_params(labelsize=7.5)
        ax_3d.legend(loc="upper left", fontsize=8)
        ax_3d.set_title("Nuage 3D ($\\alpha_k$) + Chunk prédit (H = 16)", fontsize=10.5)

        cbar = fig.colorbar(sc, ax=ax_3d, fraction=0.036, pad=0.06, shrink=0.78)
        cbar.set_label("Poids $\\alpha_k$", fontsize=9)
        fig.suptitle(f"Format B — RGB + Nuage 3D & Chunk 16 actions | {task_short}", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        return fig

    if make_video:
        mp4_path = OUT_B / f"format_B_{tag}.mp4"
        with VideoWriter(mp4_path, fps=8) as vw:
            for i in range(len(seq)):
                fig = build_frame_fig(i)
                vw.append_data(fig_to_rgb_array(fig))
                plt.close(fig)
        print(f"[02 Format B] saved video: {mp4_path}")

    kidxs = select_keyframe_indices(len(seq), 4)
    for j, ki in enumerate(kidxs):
        fig = build_frame_fig(ki)
        save_figure(fig, OUT_B / f"format_B_{tag}_keyframe{j}_t{seq[ki]['t']}.png", dpi=300)
    print(f"[02 Format B] saved keyframes in {OUT_B}")


# -----------------------------------------------------------------------------
# Format C — Type A: Cross-Task Real Scenes (Side-by-Side PNG + MP4, NO Δα_k)
# -----------------------------------------------------------------------------
def render_format_C_cross_task_scenes(
    model,
    processor,
    trace1: dict[str, Any],
    trace2: dict[str, Any],
    tag: str,
    stride: int = 2,
    max_frames: int | None = None,
    make_video: bool = True,
    seed: int = 7,
) -> None:
    """Compare LangWindowPool (alpha_k) across 2 DIFFERENT tasks on their REAL respective 3D scenes.

    No point-wise subtraction Δα_k is computed because the two 3D point clouds differ.
    """
    import matplotlib.pyplot as plt

    t1_id = int(trace1["meta"]["task_id"])
    t2_id = int(trace2["meta"]["task_id"])
    inst1 = trace1["meta"]["task_description"]
    inst2 = trace2["meta"]["task_description"]
    s1_short = LIBERO_SPATIAL_SHORT.get(t1_id, f"T{t1_id}")
    s2_short = LIBERO_SPATIAL_SHORT.get(t2_id, f"T{t2_id}")

    seq1 = analyze_trace_sequence(model, processor, trace1, task_override=inst1, stride=stride, max_frames=max_frames, seed=seed)
    seq2 = analyze_trace_sequence(model, processor, trace2, task_override=inst2, stride=stride, max_frames=max_frames, seed=seed)

    all_w = np.concatenate([f["weights"] for f in seq1] + [f["weights"] for f in seq2])
    unif1 = float(np.median([f["summary"]["uniform"] for f in seq1]))
    unif2 = float(np.median([f["summary"]["uniform"] for f in seq2]))
    _, vmin, vmax = _normalize_weights_for_cmap(all_w, 0.5 * (unif1 + unif2))

    # 1) Static 300 DPI Side-by-Side PNG (representative approach frame of each real scene)
    f1_rep = seq1[select_keyframe_indices(len(seq1), 4)[0]]
    f2_rep = seq2[select_keyframe_indices(len(seq2), 4)[0]]

    fig = plt.figure(figsize=(11.2, 5.1), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.14)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    sc0 = _draw_rgb_heatmap_overlay(
        ax0, f1_rep["rgb"], f1_rep["xyz_world"], f1_rep["weights"],
        f1_rep["intrinsic"], f1_rep["extrinsic"], vmin, vmax,
        title=(
            f"Scène réelle {s1_short} (t={f1_rep['t']})\n"
            f"H={f1_rep['summary']['norm_entropy']:.2f} | max $\\alpha_k$={f1_rep['summary']['max_alpha']:.3f} "
            f"(1/K={f1_rep['summary']['uniform']:.3f})"
        ),
    )
    _draw_rgb_heatmap_overlay(
        ax1, f2_rep["rgb"], f2_rep["xyz_world"], f2_rep["weights"],
        f2_rep["intrinsic"], f2_rep["extrinsic"], vmin, vmax,
        title=(
            f"Scène réelle {s2_short} (t={f2_rep['t']})\n"
            f"H={f2_rep['summary']['norm_entropy']:.2f} | max $\\alpha_k$={f2_rep['summary']['max_alpha']:.3f} "
            f"(1/K={f2_rep['summary']['uniform']:.3f})"
        ),
    )
    cb = fig.colorbar(sc0, cax=cax)
    cb.set_label("Poids de fenêtre $\\alpha_k$ (Stage 0)")
    fig.suptitle(
        f"Format C (Inter-tâches) — Vraies scènes 3D respectives : T{t1_id} vs T{t2_id}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.03, right=0.92, top=0.84, bottom=0.04)
    out_png = save_figure(fig, OUT_C / f"format_C_intertask_scenes_{tag}_T{t1_id}_vs_T{t2_id}.png", dpi=300)
    print(f"[03 Format C | Inter-tâches] saved real-scenes PNG: {out_png}")

    # 2) Side-by-side MP4 video (synchronized normalized progress across both real rollouts)
    if make_video:
        n_vid = max(len(seq1), len(seq2))
        idx1 = np.linspace(0, len(seq1) - 1, n_vid).round().astype(int)
        idx2 = np.linspace(0, len(seq2) - 1, n_vid).round().astype(int)
        mp4_path = OUT_C / f"format_C_intertask_scenes_{tag}_T{t1_id}_vs_T{t2_id}.mp4"
        with VideoWriter(mp4_path, fps=8) as vw:
            for i1, i2 in zip(idx1, idx2):
                f1, f2 = seq1[int(i1)], seq2[int(i2)]
                fig_v = plt.figure(figsize=(10.8, 4.7), dpi=135)
                gs_v = fig_v.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.045], wspace=0.14)
                ax_l = fig_v.add_subplot(gs_v[0, 0])
                ax_r = fig_v.add_subplot(gs_v[0, 1])
                cax_v = fig_v.add_subplot(gs_v[0, 2])
                sc_v = _draw_rgb_heatmap_overlay(
                    ax_l, f1["rgb"], f1["xyz_world"], f1["weights"],
                    f1["intrinsic"], f1["extrinsic"], vmin, vmax,
                    title=f"{s1_short} (t={f1['t']}) | max $\\alpha_k$={f1['summary']['max_alpha']:.3f}",
                )
                _draw_rgb_heatmap_overlay(
                    ax_r, f2["rgb"], f2["xyz_world"], f2["weights"],
                    f2["intrinsic"], f2["extrinsic"], vmin, vmax,
                    title=f"{s2_short} (t={f2['t']}) | max $\\alpha_k$={f2['summary']['max_alpha']:.3f}",
                )
                cb_v = fig_v.colorbar(sc_v, cax=cax_v)
                cb_v.set_label("$\\alpha_k$")
                fig_v.suptitle(
                    f"Format C (Inter-tâches) — Vraies scènes 3D : T{t1_id} vs T{t2_id}",
                    fontsize=11.5,
                    fontweight="bold",
                )
                fig_v.subplots_adjust(left=0.03, right=0.92, top=0.84, bottom=0.04)
                vw.append_data(fig_to_rgb_array(fig_v))
                plt.close(fig_v)
        print(f"[03 Format C | Inter-tâches] saved real-scenes video: {mp4_path}")


# -----------------------------------------------------------------------------
# Format C — Type B: True Counterfactual (EXACT Same 3D Scene, 2 Valid Bowls)
# -----------------------------------------------------------------------------
def render_format_C_and_AC(
    model,
    processor,
    trace: dict[str, Any],
    alt_task_id: int,
    tag: str,
    stride: int = 2,
    max_frames: int | None = None,
    make_video: bool = True,
    make_poster_ac: bool = True,
    seed: int = 7,
) -> None:
    import matplotlib.pyplot as plt

    t1_id = int(trace["meta"]["task_id"])
    inst1 = trace["meta"]["task_description"]
    inst2 = LIBERO_SPATIAL_TASKS[alt_task_id]
    s1_short = LIBERO_SPATIAL_SHORT.get(t1_id, f"T{t1_id}")
    s2_short = LIBERO_SPATIAL_SHORT.get(alt_task_id, f"T{alt_task_id}")

    # Explicit VLM encoding audit on the representative frame (checks input_ids, ||ctx_1 - ctx_2||_2, and S0..S3)
    T = int(trace["rgb_front"].shape[0])
    t_audit = select_keyframe_indices(T, 4)[0]
    rgb_a, pts_hw3_a, pts_n6_a, state_a, _, _, ws_a = _reconstruct_frame_inputs(trace, t_audit)
    _, rec1_a, _, ctx1_a = _run_forward_with_ctx_capture(
        model, processor, rgb_a, state_a, inst1,
        points_front_hw3=pts_hw3_a, points_n6=pts_n6_a, points_workspace=ws_a, seed=seed,
    )
    _, rec2_a, _, ctx2_a = _run_forward_with_ctx_capture(
        model, processor, rgb_a, state_a, inst2,
        points_front_hw3=pts_hw3_a, points_n6=pts_n6_a, points_workspace=ws_a, seed=seed,
    )
    _log_counterfactual_audit(t1_id, alt_task_id, rec1_a, rec2_a, ctx1_a, ctx2_a, stages=(0, 1, 2, 3))

    seq1 = analyze_trace_sequence(model, processor, trace, task_override=inst1, stride=stride, max_frames=max_frames, seed=seed)
    seq2 = analyze_trace_sequence(model, processor, trace, task_override=inst2, stride=stride, max_frames=max_frames, seed=seed)

    all_w = np.concatenate([f["weights"] for f in seq1] + [f["weights"] for f in seq2])
    uniform = float(np.median([f["summary"]["uniform"] for f in seq1]))
    _, vmin, vmax = _normalize_weights_for_cmap(all_w, uniform)
    all_diff = np.concatenate([f1["weights"] - f2["weights"] for f1, f2 in zip(seq1, seq2)])
    v_vid = max(1e-4, float(np.max(np.abs(all_diff))) * 1.05)

    # 1) Static 300 DPI Counterfactual PNG on representative early/approach frame
    rep_i = select_keyframe_indices(len(seq1), 4)[0]
    f1_rep, f2_rep = seq1[rep_i], seq2[rep_i]
    diff_rep = f1_rep["weights"] - f2_rep["weights"]
    max_abs_rep = float(np.max(np.abs(diff_rep)))
    v_rep = max(1e-4, max_abs_rep * 1.05)

    fig_c = plt.figure(figsize=(15.4, 5.0), dpi=300)
    gs_c = fig_c.add_gridspec(1, 6, width_ratios=[1.0, 1.0, 0.045, 0.08, 1.0, 0.045], wspace=0.14)
    ax_c0 = fig_c.add_subplot(gs_c[0, 0])
    ax_c1 = fig_c.add_subplot(gs_c[0, 1])
    cax_c1 = fig_c.add_subplot(gs_c[0, 2])
    ax_c2 = fig_c.add_subplot(gs_c[0, 4])
    cax_c2 = fig_c.add_subplot(gs_c[0, 5])

    sc1 = _draw_rgb_heatmap_overlay(
        ax_c0, f1_rep["rgb"], f1_rep["xyz_world"], f1_rep["weights"],
        f1_rep["intrinsic"], f1_rep["extrinsic"], vmin, vmax,
        title=f"Inst. 1 : {s1_short}\nmax $\\alpha_k$={f1_rep['summary']['max_alpha']:.3f} (1/K={uniform:.3f})",
    )
    _draw_rgb_heatmap_overlay(
        ax_c1, f2_rep["rgb"], f2_rep["xyz_world"], f2_rep["weights"],
        f2_rep["intrinsic"], f2_rep["extrinsic"], vmin, vmax,
        title=f"Inst. 2 : {s2_short}\nmax $\\alpha_k$={f2_rep['summary']['max_alpha']:.3f} (1/K={uniform:.3f})",
    )
    sc_d = _draw_rgb_heatmap_overlay(
        ax_c2, f1_rep["rgb"], f1_rep["xyz_world"], diff_rep,
        f1_rep["intrinsic"], f1_rep["extrinsic"], -v_rep, v_rep, cmap="RdBu_r",
        title=(
            f"$\\Delta \\alpha_k = \\alpha_k^{{(1)}} - \\alpha_k^{{(2)}}$ "
            f"(max $|\\Delta \\alpha_k|$={max_abs_rep:.4f})\n"
            f"(Rouge: Inst. 1 > Inst. 2 | Bleu: inverse)"
        ),
    )
    cb1 = fig_c.colorbar(sc1, cax=cax_c1)
    cb1.set_label("Poids $\\alpha_k$")
    cb2 = fig_c.colorbar(sc_d, cax=cax_c2)
    cb2.set_label("$\\Delta \\alpha_k$")
    fig_c.suptitle(
        f"Format C — Vrai Contrefactuel (même scène 3D T{t1_id}, 2 bols valides, t = {f1_rep['t']})",
        fontsize=12.5,
        fontweight="bold",
    )
    fig_c.subplots_adjust(left=0.02, right=0.94, top=0.83, bottom=0.04)
    out_png = save_figure(fig_c, OUT_C / f"format_C_counterfactual_{tag}_T{t1_id}_vs_T{alt_task_id}.png", dpi=300)
    print(f"[03 Format C | Contrefactuel] saved PNG: {out_png} (max|Δα_k|={max_abs_rep:.5f}, scale=±{v_rep:.5f})")

    # 2) Counterfactual MP4 video (Format C) with auto-scaled symmetric Δα_k colorbar
    if make_video:
        mp4_c = OUT_C / f"format_C_counterfactual_{tag}_T{t1_id}_vs_T{alt_task_id}.mp4"
        with VideoWriter(mp4_c, fps=8) as vw:
            for f1, f2 in zip(seq1, seq2):
                diff_f = f1["weights"] - f2["weights"]
                max_f = float(np.max(np.abs(diff_f)))
                fig = plt.figure(figsize=(14.4, 4.6), dpi=135)
                gs_v = fig.add_gridspec(1, 6, width_ratios=[1.0, 1.0, 0.045, 0.08, 1.0, 0.045], wspace=0.14)
                ax0 = fig.add_subplot(gs_v[0, 0])
                ax1 = fig.add_subplot(gs_v[0, 1])
                cax1 = fig.add_subplot(gs_v[0, 2])
                ax2 = fig.add_subplot(gs_v[0, 4])
                cax2 = fig.add_subplot(gs_v[0, 5])

                sc_l = _draw_rgb_heatmap_overlay(
                    ax0, f1["rgb"], f1["xyz_world"], f1["weights"],
                    f1["intrinsic"], f1["extrinsic"], vmin, vmax,
                    title=f"Inst. 1 ({s1_short}) | t={f1['t']}",
                )
                _draw_rgb_heatmap_overlay(
                    ax1, f2["rgb"], f2["xyz_world"], f2["weights"],
                    f2["intrinsic"], f2["extrinsic"], vmin, vmax,
                    title=f"Inst. 2 ({s2_short}) | t={f2['t']}",
                )
                sc_r = _draw_rgb_heatmap_overlay(
                    ax2, f1["rgb"], f1["xyz_world"], diff_f,
                    f1["intrinsic"], f1["extrinsic"], -v_vid, v_vid, cmap="RdBu_r",
                    title=f"$\\Delta \\alpha_k$ | max $|\\Delta \\alpha_k|$={max_f:.4f}",
                )
                fig.colorbar(sc_l, cax=cax1).set_label("$\\alpha_k$")
                fig.colorbar(sc_r, cax=cax2).set_label("$\\Delta \\alpha_k$")
                fig.suptitle(
                    f"Format C — Contrefactuel dynamique (scène T{t1_id} : T{t1_id} vs T{alt_task_id})",
                    fontsize=11.5,
                    fontweight="bold",
                )
                fig.subplots_adjust(left=0.02, right=0.94, top=0.84, bottom=0.04)
                vw.append_data(fig_to_rgb_array(fig))
                plt.close(fig)
        print(f"[03 Format C | Contrefactuel] saved video: {mp4_c} (scale=±{v_vid:.5f})")

    if not make_poster_ac:
        return

    # 3) Format A+C Combined Panoramic Poster PNG (300 DPI)
    kidxs = select_keyframe_indices(len(seq1), 4)
    fig_p = plt.figure(figsize=(16.5, 8.6), dpi=300)
    gs = fig_p.add_gridspec(2, 4, hspace=0.30, wspace=0.18)

    # Top row: Inst 1 | Inst 2 | Delta alpha_k | Bar comparison vs Baseline Uniform (1/K)
    ax_t0 = fig_p.add_subplot(gs[0, 0])
    ax_t1 = fig_p.add_subplot(gs[0, 1])
    ax_t2 = fig_p.add_subplot(gs[0, 2])
    ax_t3 = fig_p.add_subplot(gs[0, 3])

    sc_top = _draw_rgb_heatmap_overlay(
        ax_t0, f1_rep["rgb"], f1_rep["xyz_world"], f1_rep["weights"],
        f1_rep["intrinsic"], f1_rep["extrinsic"], vmin, vmax,
        title=f"(a) Inst. 1 : {s1_short}",
    )
    _draw_rgb_heatmap_overlay(
        ax_t1, f2_rep["rgb"], f2_rep["xyz_world"], f2_rep["weights"],
        f2_rep["intrinsic"], f2_rep["extrinsic"], vmin, vmax,
        title=f"(b) Inst. 2 : {s2_short}",
    )
    sc_diff = _draw_rgb_heatmap_overlay(
        ax_t2, f1_rep["rgb"], f1_rep["xyz_world"], diff_rep,
        f1_rep["intrinsic"], f1_rep["extrinsic"], -v_rep, v_rep, cmap="RdBu_r",
        title=f"(c) $\\Delta \\alpha_k$ (max={max_abs_rep:.4f})",
    )
    fig_p.colorbar(sc_diff, ax=ax_t2, fraction=0.046, pad=0.03)

    # Panel (d): Window weights bar chart (Block 0) comparing Inst 1 vs Inst 2 vs Baseline uniform 1/K
    a1 = f1_rep["alphas"][0]
    a2 = f2_rep["alphas"][0]
    K = len(a1)
    x_k = np.arange(K)
    w_bar = 0.34
    ax_t3.bar(x_k - w_bar / 2, a1, w_bar, color="#2563eb", edgecolor="#1e3a8a", label="Inst. 1 ($\\alpha_k$)")
    ax_t3.bar(x_k + w_bar / 2, a2[:K], w_bar, color="#f97316", edgecolor="#9a3412", label="Inst. 2 ($\\alpha_k$)")
    ax_t3.axhline(1.0 / K, color="#64748b", lw=1.6, ls="--", label=f"Baseline Uniforme (1/K={1.0/K:.2f})")
    tick_step = max(1, K // 8)
    ax_t3.set_xticks(x_k[::tick_step])
    ax_t3.set_xticklabels([f"$W_{{{k+1}}}$" for k in x_k[::tick_step]], fontsize=8)
    ax_t3.set_ylabel("Poids $\\alpha_k$")
    ax_t3.set_ylim(0, min(1.0, max(float(a1.max()), float(a2.max()), 1.0 / K) * 1.35))
    ax_t3.set_title("(d) LangPool vs Mean Pooling", fontsize=10.5)
    ax_t3.legend(loc="upper right", fontsize=7.8)
    ax_t3.grid(axis="y")
    ax_t3.spines["top"].set_visible(False)
    ax_t3.spines["right"].set_visible(False)

    # Bottom row: 4 temporal keyframes of Instruction 1 (Approach -> Grasp -> Transport -> Place)
    for j, ki in enumerate(kidxs):
        ax_b = fig_p.add_subplot(gs[1, j])
        fk = seq1[ki]
        phase = PHASE_NAMES[min(j, len(PHASE_NAMES) - 1)]
        _draw_rgb_heatmap_overlay(
            ax_b, fk["rgb"], fk["xyz_world"], fk["weights"],
            fk["intrinsic"], fk["extrinsic"], vmin, vmax,
            title=f"({chr(101+j)}) {phase} (t={fk['t']})\nmax $\\alpha_k$={fk['summary']['max_alpha']:.3f}",
        )

    cax = fig_p.add_axes([0.92, 0.12, 0.014, 0.74])
    cb = fig_p.colorbar(sc_top, cax=cax)
    cb.set_label("Poids de fenêtre $\\alpha_k$ (Stage 0)", fontsize=10)
    fig_p.subplots_adjust(right=0.90, top=0.90)
    fig_p.suptitle(
        "Language-Guided Window Pooling ($\\alpha_k$) — Preuve Contrefactuelle (haut) & Évolution Temporelle (bas)",
        fontsize=14,
        fontweight="bold",
    )
    save_figure(fig_p, OUT_AC / f"format_AC_poster_{tag}_T{t1_id}_vs_T{alt_task_id}.png", dpi=300)
    print(f"[04 Format AC] saved panoramic poster PNG in {OUT_AC}")

    # 4) Combined A+C MP4 Video (Inst 1 | Inst 2 | Live alpha_k bars & max_alpha curve)
    if make_video:
        times = np.array([f["t"] for f in seq1])
        m1 = np.array([f["summary"]["max_alpha"] for f in seq1])
        m2 = np.array([f["summary"]["max_alpha"] for f in seq2])
        mp4_ac = OUT_AC / f"format_AC_combined_{tag}_T{t1_id}_vs_T{alt_task_id}.mp4"
        with VideoWriter(mp4_ac, fps=8) as vw:
            for i, (f1, f2) in enumerate(zip(seq1, seq2)):
                fig = plt.figure(figsize=(14.5, 4.8), dpi=135)
                gs_v = fig.add_gridspec(2, 3, width_ratios=[1.05, 1.05, 1.15], hspace=0.45, wspace=0.18)
                ax0 = fig.add_subplot(gs_v[:, 0])
                ax1 = fig.add_subplot(gs_v[:, 1])
                ax_bar = fig.add_subplot(gs_v[0, 2])
                ax_cur = fig.add_subplot(gs_v[1, 2])

                _draw_rgb_heatmap_overlay(
                    ax0, f1["rgb"], f1["xyz_world"], f1["weights"],
                    f1["intrinsic"], f1["extrinsic"], vmin, vmax,
                    title=f"Inst. 1 ({s1_short}) | t={f1['t']}",
                )
                _draw_rgb_heatmap_overlay(
                    ax1, f2["rgb"], f2["xyz_world"], f2["weights"],
                    f2["intrinsic"], f2["extrinsic"], vmin, vmax,
                    title=f"Inst. 2 ({s2_short}) | t={f2['t']}",
                )
                b1, b2 = f1["alphas"][0], f2["alphas"][0]
                Kk = len(b1)
                xk = np.arange(Kk)
                ax_bar.bar(xk - 0.18, b1, 0.34, color="#2563eb", label="Inst. 1")
                ax_bar.bar(xk + 0.18, b2[:Kk], 0.34, color="#f97316", label="Inst. 2")
                ax_bar.axhline(1.0 / Kk, color="#64748b", ls="--", lw=1.2)
                step_b = max(1, Kk // 8)
                ax_bar.set_xticks(xk[::step_b])
                ax_bar.set_xticklabels([f"W{k+1}" for k in xk[::step_b]], fontsize=8)
                ax_bar.set_ylim(0, min(1.0, max(float(b1.max()), float(b2.max()), 1.0 / Kk) * 1.4))
                ax_bar.set_title("Poids $\\alpha_k$ en direct", fontsize=9.5)
                ax_bar.legend(loc="upper right", fontsize=7.5)

                ax_cur.plot(times, m1, color="#2563eb", lw=1.8, label="Inst. 1")
                ax_cur.plot(times, m2, color="#f97316", lw=1.8, label="Inst. 2")
                ax_cur.axhline(f1["summary"]["uniform"], color="#64748b", ls="--", lw=1.2, label="1/K")
                ax_cur.axvline(f1["t"], color="#0f172a", ls=":", lw=1.2)
                ax_cur.set_xlabel("Temps $t$", fontsize=8.5)
                ax_cur.set_ylabel("$\\max_k \\alpha_k$", fontsize=8.5)
                ax_cur.set_ylim(0, min(1.05, max(float(m1.max()), float(m2.max())) * 1.2))
                ax_cur.grid(True)

                fig.suptitle("Format A+C — Contrefactuel & Concentration temporelle en direct", fontsize=12, fontweight="bold")
                vw.append_data(fig_to_rgb_array(fig))
                plt.close(fig)
        print(f"[04 Format AC] saved video: {mp4_ac}")


def render_format_C_multistage(
    model,
    processor,
    trace: dict[str, Any],
    alt_task_id: int,
    tag: str,
    seed: int = 7,
) -> None:
    """Multi-stage counterfactual comparison (Stages 0, 1, 2, 3) on the exact same valid scene."""
    import matplotlib.pyplot as plt

    t1_id = int(trace["meta"]["task_id"])
    inst1 = trace["meta"]["task_description"]
    inst2 = LIBERO_SPATIAL_TASKS[alt_task_id]
    s1_short = LIBERO_SPATIAL_SHORT.get(t1_id, f"T{t1_id}")
    s2_short = LIBERO_SPATIAL_SHORT.get(alt_task_id, f"T{alt_task_id}")

    T = int(trace["rgb_front"].shape[0])
    t_rep = select_keyframe_indices(T, 4)[0]
    rgb, pts_hw3, pts_n6, state_raw, intr, extr, ws = _reconstruct_frame_inputs(trace, t_rep)

    _, rec1, _, ctx1 = _run_forward_with_ctx_capture(
        model, processor, rgb, state_raw, inst1,
        points_front_hw3=pts_hw3, points_n6=pts_n6, points_workspace=ws, seed=seed,
    )
    _, rec2, _, ctx2 = _run_forward_with_ctx_capture(
        model, processor, rgb, state_raw, inst2,
        points_front_hw3=pts_hw3, points_n6=pts_n6, points_workspace=ws, seed=seed,
    )
    _log_counterfactual_audit(t1_id, alt_task_id, rec1, rec2, ctx1, ctx2, stages=(0, 1, 2, 3))

    stages = [0, 1, 2, 3]
    pt_sizes = {0: 9.0, 1: 18.0, 2: 42.0, 3: 95.0}
    fig = plt.figure(figsize=(15.4, 16.0), dpi=300)
    gs = fig.add_gridspec(
        len(stages), 6,
        width_ratios=[1.0, 1.0, 0.045, 0.09, 1.0, 0.045],
        hspace=0.30,
        wspace=0.14,
    )

    for row_i, s in enumerate(stages):
        xyz1, w1, _, sum1 = aggregate_stage_point_weights(rec1, stage=s)
        xyz2, w2, _, sum2 = aggregate_stage_point_weights(rec2, stage=s)
        k_win = sum1["K"]
        unif = sum1["uniform"]
        _, vmin, vmax = _normalize_weights_for_cmap(np.concatenate([w1, w2]), unif)
        diff = w1 - w2
        max_abs_s = float(np.max(np.abs(diff)))
        v_s = max(1e-4, max_abs_s * 1.05)
        ps = pt_sizes[s]

        ax0 = fig.add_subplot(gs[row_i, 0])
        ax1 = fig.add_subplot(gs[row_i, 1])
        cax1 = fig.add_subplot(gs[row_i, 2])
        ax2 = fig.add_subplot(gs[row_i, 4])
        cax2 = fig.add_subplot(gs[row_i, 5])

        sc1 = _draw_rgb_heatmap_overlay(
            ax0, rgb, xyz1, w1, intr, extr, vmin, vmax, point_size=ps,
            title=f"Stage {s} (K={k_win}) — {s1_short}\nH={sum1['norm_entropy']:.2f} | max $\\alpha_k$={sum1['max_alpha']:.3f}",
        )
        _draw_rgb_heatmap_overlay(
            ax1, rgb, xyz2, w2, intr, extr, vmin, vmax, point_size=ps,
            title=f"Stage {s} (K={k_win}) — {s2_short}\nH={sum2['norm_entropy']:.2f} | max $\\alpha_k$={sum2['max_alpha']:.3f}",
        )
        sc_d = _draw_rgb_heatmap_overlay(
            ax2, rgb, xyz1, diff, intr, extr, -v_s, v_s, cmap="RdBu_r", point_size=ps,
            title=f"Stage {s} — $\\Delta\\alpha_k = \\alpha_k^{{(1)}} - \\alpha_k^{{(2)}}$\nmax $|\\Delta\\alpha_k|$={max_abs_s:.4f}",
        )
        fig.colorbar(sc1, cax=cax1).set_label("$\\alpha_k$", fontsize=8.5)
        fig.colorbar(sc_d, cax=cax2).set_label("$\\Delta\\alpha_k$", fontsize=8.5)

    fig.suptitle(
        f"Format C Multi-Étages (S0 → S3) — Vrai Contrefactuel sur scène T{t1_id} : {s1_short} vs {s2_short} (t = {t_rep})",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.02, right=0.94, top=0.945, bottom=0.02)
    out_png = save_figure(fig, OUT_C / f"format_C_multistage_counterfactual_{tag}_T{t1_id}_vs_T{alt_task_id}.png", dpi=300)
    print(f"[03 Format C | Multi-Étages] saved S0-S3 counterfactual PNG: {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Formats A, B, C, and A+C Window Pooling figures & videos.")
    ap.add_argument("--formats", nargs="+", default=["A", "B", "C", "AC"], choices=["A", "B", "C", "AC"])
    ap.add_argument("--model", default="step1", choices=["step1", "step2"], help="Model with LangWindowPool")
    ap.add_argument("--step1-ckpt", type=Path, default=None)
    ap.add_argument("--step2-ckpt", type=Path, default=None)
    ap.add_argument("--hilbert-only", action="store_true", help="Patch PTv3 order to Hilbert-only")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--stride", type=int, default=2, help="Frame stride for replay videos")
    ap.add_argument("--smoke-test", action="store_true", help="Fast check (1 trace, max 8 frames)")
    ap.add_argument("--no-video", action="store_true", help="Skip MP4 generation (PNGs only)")
    ap.add_argument("--dry-run", action="store_true", help="Check inputs and print plan without touching GPU")
    args = ap.parse_args()

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt, step1_ckpt=args.step1_ckpt)
    model_key = args.model if args.model in models else "step1"
    traces = find_cached_traces(model=model_key, regime="none", cache_dir=args.cache_dir)
    if not traces:
        traces = find_cached_traces(regime="none", cache_dir=args.cache_dir)

    print(
        f"[viz_01_04] model={model_key} ({models.get(model_key, {}).get('ckpt')}) | "
        f"hilbert_only={args.hilbert_only} | formats={args.formats}"
    )
    print(f"[viz_01_04] nominal traces found: {len(traces)} -> {[p.name for p in traces]}")
    print(f"[viz_01_04] Format C — Type A (inter-tâches vraies scènes): {CROSS_TASK_SCENE_PAIRS}")
    print(f"[viz_01_04] Format C — Type B (vrai contrefactuel même scène): {COUNTERFACTUAL_PAIRS}")
    if args.dry_run:
        print("[viz_01_04] DRY-RUN complete (no GPU used).")
        return

    if not traces:
        print("ERREUR: aucune trace nominale dans _cache_traces/. Lancez d'abord collect_rollout_traces.py.", file=sys.stderr)
        sys.exit(1)

    setup_pub_style()
    model, processor = load_pointact_model(
        models[model_key]["ckpt"], device="cuda", hilbert_only=args.hilbert_only
    )

    max_frames = 8 if args.smoke_test else None
    stride = 6 if args.smoke_test else args.stride
    selected_traces = traces[:1] if args.smoke_test else traces[:3]

    if "A" in args.formats or "B" in args.formats:
        for tp in selected_traces:
            trace = load_trace_npz(tp)
            tid = int(trace["meta"]["task_id"])
            tag = f"{model_key}_T{tid}_ep{trace['meta']['episode_idx']}"
            seq = analyze_trace_sequence(model, processor, trace, stride=stride, max_frames=max_frames)
            if "A" in args.formats:
                render_format_A(seq, trace, tag, make_video=not args.no_video)
            if "B" in args.formats:
                render_format_B(seq, trace, tag, make_video=not args.no_video)

    # Format C (Type A: Inter-task real scenes + Type B: Valid same-scene counterfactuals) & Format A+C
    if "C" in args.formats or "AC" in args.formats:
        ref_trace = load_trace_npz(traces[0])
        resolved_cache: dict[int, dict[str, Any] | None] = {}

        def get_real_trace(tid_req: int) -> dict[str, Any] | None:
            if tid_req not in resolved_cache:
                resolved_cache[tid_req] = _resolve_trace_for_task(tid_req, model_key, args.cache_dir, ref_trace)
            return resolved_cache[tid_req]

        # Type A: Cross-task comparison on REAL respective scenes (T0 vs T4, T0 vs T5)
        if "C" in args.formats:
            cross_pairs = CROSS_TASK_SCENE_PAIRS[:1] if args.smoke_test else CROSS_TASK_SCENE_PAIRS
            for t_a, t_b in cross_pairs:
                tr_a = get_real_trace(t_a)
                tr_b = get_real_trace(t_b)
                if tr_a is None or tr_b is None:
                    print(
                        f"[03 Format C | Inter-tâches] SKIP T{t_a} vs T{t_b}: trace manquante "
                        f"(T{t_a}={'OK' if tr_a else 'NONE'}, T{t_b}={'OK' if tr_b else 'NONE'})",
                        file=sys.stderr,
                    )
                    continue
                tag_ab = f"{model_key}_ep{tr_a['meta']['episode_idx']}"
                render_format_C_cross_task_scenes(
                    model,
                    processor,
                    tr_a,
                    tr_b,
                    tag=tag_ab,
                    stride=stride,
                    max_frames=max_frames,
                    make_video=not args.no_video,
                )

        # Type B: True counterfactual on the EXACT same 3D scene (both bowls physically present)
        cf_pairs = COUNTERFACTUAL_PAIRS[:1] if args.smoke_test else COUNTERFACTUAL_PAIRS
        for idx_p, (t_src, t_alt) in enumerate(cf_pairs):
            tr = get_real_trace(t_src)
            if tr is None:
                print(
                    f"[03 Format C | Contrefactuel] SKIP T{t_src} vs T{t_alt}: trace T{t_src} introuvable.",
                    file=sys.stderr,
                )
                continue
            tag = f"{model_key}_ep{tr['meta']['episode_idx']}"
            make_c_video = (not args.no_video) and (idx_p == 0)
            render_format_C_and_AC(
                model,
                processor,
                tr,
                alt_task_id=t_alt,
                tag=tag,
                stride=stride,
                max_frames=max_frames,
                make_video=make_c_video,
                make_poster_ac=("AC" in args.formats) and (idx_p == 0),
            )
            if idx_p == 0:
                render_format_C_multistage(model, processor, tr, alt_task_id=t_alt, tag=tag)


if __name__ == "__main__":
    main()
