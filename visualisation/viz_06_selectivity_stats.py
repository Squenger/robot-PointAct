#!/usr/bin/env python3
"""Visualisation 06 : Profil statistique de sélectivité LangWindowPool (alpha_k) sur 5 étages PTv3."""
from __future__ import annotations

import argparse
import csv
import os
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
    DEFAULT_WORKSPACE,
    LIBERO_SPATIAL_SHORT,
    LIBERO_SPATIAL_TASKS,
    MODEL_META,
    RESULT_ROOT,
    depth_to_world_grid,
    ensure_result_dirs,
    find_cached_traces,
    get_available_models,
    load_pointact_model,
    load_trace_npz,
    run_instrumented_forward,
    save_figure,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "06_window_pooling_selectivity_stats"
DATA_YAML = REPO_ROOT / "experiments/2_libero/data_configs/data-libero-spatial-point-frontview.yaml"


def sample_diverse_frames_from_lmdb(n_frames: int = 100, seed: int = 7) -> list[dict[str, Any]]:
    """Sample `n_frames` balanced across all 10 LIBERO-Spatial tasks directly from LeRobot LMDB."""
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
    rng = np.random.default_rng(seed)

    # Map task text -> canonical task_id (0..9)
    text_to_tid = {v.strip().lower(): k for k, v in LIBERO_SPATIAL_TASKS.items()}
    by_task: dict[int, list[int]] = {k: [] for k in range(10)}

    # Scan episode task index cleanly from hf_dataset metadata
    hf = sub.hf_dataset
    task_col = hf["task_index"]
    tasks_meta = getattr(sub.meta, "tasks", {})
    for idx in range(0, len(hf), max(1, len(hf) // 4000)):
        t_idx = int(task_col[idx].item()) if hasattr(task_col[idx], "item") else int(task_col[idx])
        t_str = str(tasks_meta.get(t_idx, "")).strip().lower()
        tid = text_to_tid.get(t_str, t_idx % 10)
        by_task[tid].append(idx)

    per_task = max(1, n_frames // 10)
    chosen: list[tuple[int, int]] = []
    for tid in range(10):
        pool = by_task[tid]
        if not pool:
            continue
        picks = rng.choice(pool, size=min(per_task, len(pool)), replace=False).tolist()
        chosen.extend((tid, int(i)) for i in picks)

    samples = []
    for tid, idx in chosen[:n_frames]:
        row = hf[idx]
        ep_idx = int(row["episode_index"].item())
        fr_idx = int(row["frame_index"].item())
        # Load raw RGB frame via dataset helper
        item = sub.add_video_frames(dict(row), ep_idx, {})
        img_t = item[sub.select_video_keys_for_vlm[0]]
        if hasattr(img_t, "numpy"):
            rgb = (img_t.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        else:
            rgb = np.asarray(img_t, dtype=np.uint8)
        pc = sub.filter_point_cloud_by_workspace(sub.load_point_cloud(ep_idx, fr_idx))
        state_raw = np.asarray(row["observation.state"], dtype=np.float32)
        samples.append(
            {
                "task_id": tid,
                "task_text": LIBERO_SPATIAL_TASKS[tid],
                "rgb": rgb,
                "points_n6": pc,
                "points_hw3": None,
                "state_raw": state_raw,
                "workspace": sub.points_workspace or DEFAULT_WORKSPACE,
                "frame_ref": f"lmdb_ep{ep_idx}_f{fr_idx}",
            }
        )
    return samples


def sample_frames_from_traces(n_frames: int = 100, cache_dir: Path = CACHE_DIR) -> list[dict[str, Any]]:
    """Fallback frame sampler from cached rollout traces."""
    traces = find_cached_traces(cache_dir=cache_dir)
    if not traces:
        return []
    per_trace = max(1, n_frames // len(traces))
    samples = []
    for tp in traces:
        tr = load_trace_npz(tp)
        T = int(tr["rgb_front"].shape[0])
        idxs = np.linspace(0, T - 1, min(per_trace, T), dtype=int)
        for t in idxs:
            pts_hw3 = depth_to_world_grid(
                tr["depth_front"][t].astype(np.float32), tr["intrinsic_front"], tr["extrinsic_front"]
            )
            samples.append(
                {
                    "task_id": int(tr["meta"]["task_id"]),
                    "task_text": tr["meta"]["task_description"],
                    "rgb": tr["rgb_front"][t],
                    "points_n6": None,
                    "points_hw3": pts_hw3,
                    "state_raw": tr["state_raw"][t],
                    "workspace": tr["meta"]["points_workspace"],
                    "frame_ref": f"{tp.stem}_t{t}",
                }
            )
    return samples[:n_frames]


def evaluate_model_selectivity(
    model_key: str,
    ckpt_path: Path,
    samples: list[dict[str, Any]],
    seed: int = 7,
    hilbert_only: bool = False,
) -> list[dict[str, Any]]:
    import torch

    model, processor = load_pointact_model(ckpt_path, device="cuda", hilbert_only=hilbert_only)
    rows: list[dict[str, Any]] = []
    for s_idx, samp in enumerate(samples):
        _, records, _ = run_instrumented_forward(
            model,
            processor,
            samp["rgb"],
            samp["state_raw"],
            samp["task_text"],
            points_front_hw3=samp["points_hw3"],
            points_n6=samp["points_n6"],
            points_workspace=samp["workspace"],
            seed=seed + s_idx,
            capture_bwsa=False,
        )
        for (stage, blk), rec in sorted(records["attn"].items()):
            m = rec["metrics"]
            rows.append(
                {
                    "model": model_key,
                    "sample_idx": s_idx,
                    "frame_ref": samp["frame_ref"],
                    "task_id": samp["task_id"],
                    "stage": stage,
                    "block": blk,
                    "n_pts": rec["n_pts"],
                    "K": m["K"],
                    "uniform": m["uniform"],
                    "max_alpha": m["max_alpha"],
                    "ratio": m["ratio"],
                    "norm_entropy": m["norm_entropy"],
                }
            )
    del model, processor
    torch.cuda.empty_cache()
    return rows


def save_and_plot(all_rows: list[dict[str, Any]], evaluated_models: list[str]) -> None:
    import matplotlib.pyplot as plt

    setup_pub_style()

    # 1) Save raw & aggregated CSVs
    raw_csv = OUT_DIR / "selectivity_stats_raw.csv"
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary_rows = []
    for m_key in evaluated_models:
        for stage in range(5):
            sub = [r for r in all_rows if r["model"] == m_key and r["stage"] == stage]
            if not sub:
                continue
            ks = np.array([r["K"] for r in sub], dtype=float)
            npts = np.array([r["n_pts"] for r in sub], dtype=float)
            ma = np.array([r["max_alpha"] for r in sub], dtype=float)
            rat = np.array([r["ratio"] for r in sub], dtype=float)
            ne = np.array([r["norm_entropy"] for r in sub], dtype=float)
            valid_ne = ne[~np.isnan(ne)]
            summary_rows.append(
                {
                    "model": m_key,
                    "stage": stage,
                    "n_records": len(sub),
                    "mean_n_pts": float(npts.mean()),
                    "mean_K": float(ks.mean()),
                    "frac_multi_window": float((ks > 1).mean()),
                    "mean_max_alpha": float(ma.mean()),
                    "std_max_alpha": float(ma.std()),
                    "mean_ratio": float(rat.mean()),
                    "std_ratio": float(rat.std()),
                    "mean_norm_entropy": float(valid_ne.mean()) if len(valid_ne) else float("nan"),
                    "std_norm_entropy": float(valid_ne.std()) if len(valid_ne) else float("nan"),
                }
            )

    sum_csv = OUT_DIR / "selectivity_stats_summary.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[06 Selectivity] saved CSVs: {sum_csv}, {raw_csv}")

    # 2) Multi-panel Figure 1: Stage curves (Mean +/- Std) + Stage 0/1 Boxplots
    stages = np.arange(5)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=300)

    # Panel A: Normalized Entropy H(alpha)/log(K) across stages
    ax = axes[0]
    ax.axhline(1.0, color="#64748b", ls="--", lw=1.6, label="Baseline (Mean Pooling = 1.0)")
    for m_key in evaluated_models:
        ms = [r for r in summary_rows if r["model"] == m_key]
        xs = [r["stage"] for r in ms if not np.isnan(r["mean_norm_entropy"])]
        ys = [r["mean_norm_entropy"] for r in ms if not np.isnan(r["mean_norm_entropy"])]
        es = [r["std_norm_entropy"] for r in ms if not np.isnan(r["mean_norm_entropy"])]
        col = MODEL_META[m_key]["color"]
        ax.errorbar(xs, ys, yerr=es, marker="o", lw=2.2, capsize=4, color=col, label=MODEL_META[m_key]["label"])
    ax.set_xticks(stages)
    ax.set_xticklabels([f"Stage {s}\n(K≈{[r['mean_K'] for r in summary_rows if r['model']==evaluated_models[0] and r['stage']==s][0]:.1f})" for s in stages])
    ax.set_ylabel("Entropie normalisée $H(\\alpha) / \\log(K)$")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("(a) Entropie normalisée par étage\n(K=1 aux étages 2–4 : fenêtre globale)")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: Concentration Ratio max(alpha_k) / (1/K) across stages
    ax = axes[1]
    ax.axhline(1.0, color="#64748b", ls="--", lw=1.6, label="Baseline (ratio = 1.0)")
    for m_key in evaluated_models:
        ms = [r for r in summary_rows if r["model"] == m_key]
        xs = [r["stage"] for r in ms]
        ys = [r["mean_ratio"] for r in ms]
        es = [r["std_ratio"] for r in ms]
        col = MODEL_META[m_key]["color"]
        ax.errorbar(xs, ys, yerr=es, marker="s", lw=2.2, capsize=4, color=col, label=MODEL_META[m_key]["label"])
    ax.set_xticks(stages)
    ax.set_xticklabels([f"Stage {s}" for s in stages])
    ax.set_ylabel("Ratio de concentration $\\max_k \\alpha_k / (1/K)$")
    ax.set_title("(b) Concentration du pic sur la fenêtre dominante")
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: Boxplots of Stage 0 (multi-window K>=2) max_alpha & norm_entropy
    ax = axes[2]
    box_data, box_labels, box_colors = [], [], []
    for m_key in evaluated_models:
        vals = [r["ratio"] for r in all_rows if r["model"] == m_key and r["stage"] == 0 and r["K"] > 1]
        if vals:
            box_data.append(vals)
            box_labels.append(MODEL_META[m_key]["short"] + "\n(Stage 0)")
            box_colors.append(MODEL_META[m_key]["color"])
        vals1 = [r["ratio"] for r in all_rows if r["model"] == m_key and r["stage"] == 1 and r["K"] > 1]
        if vals1:
            box_data.append(vals1)
            box_labels.append(MODEL_META[m_key]["short"] + "\n(Stage 1, K>1)")
            box_colors.append(MODEL_META[m_key]["color"])
    if box_data:
        bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True, widths=0.5, showfliers=False)
        for patch, col in zip(bp["boxes"], box_colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.65)
    ax.axhline(1.0, color="#64748b", ls="--", lw=1.4, label="Uniforme (1.0)")
    ax.set_ylabel("Ratio $\\max_k \\alpha_k / (1/K)$")
    ax.set_title("(c) Distribution multi-fenêtres (Stages 0 & 1)")
    ax.grid(axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    n_samples = len({r["sample_idx"] for r in all_rows})
    fig.suptitle(
        f"Profil statistique de sélectivité LangWindowPool ($\\alpha_k$) — {n_samples} frames LIBERO-Spatial",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, OUT_DIR / "selectivity_stats_by_stage.png", dpi=300)

    # 3) Per-task Stage 0 selectivity bar chart across all 10 LIBERO-Spatial tasks
    fig_t, ax_t = plt.subplots(figsize=(13.5, 4.8), dpi=300)
    tids = sorted({r["task_id"] for r in all_rows})
    x = np.arange(len(tids))
    w = 0.36 if len(evaluated_models) > 1 else 0.55
    for idx_m, m_key in enumerate(evaluated_models):
        means, stds = [], []
        for tid in tids:
            vals = [r["ratio"] for r in all_rows if r["model"] == m_key and r["stage"] == 0 and r["task_id"] == tid]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals)) if vals else 0.0)
        shift = (idx_m - (len(evaluated_models) - 1) / 2) * w
        ax_t.bar(
            x + shift, means, w, yerr=stds, capsize=3,
            color=MODEL_META[m_key]["color"], edgecolor=MODEL_META[m_key]["edge"], lw=0.7,
            label=MODEL_META[m_key]["label"],
        )
    ax_t.axhline(1.0, color="#64748b", ls="--", lw=1.5, label="Baseline Uniforme (1.0)")
    ax_t.set_xticks(x)
    ax_t.set_xticklabels([f"T{tid}" for tid in tids])
    ax_t.set_ylabel("Ratio $\\max_k \\alpha_k / (1/K)$ (Stage 0)")
    ax_t.set_xlabel("Tâches LIBERO-Spatial (T0–T9)")
    ax_t.set_title("Sélectivité Stage 0 par tâche LIBERO-Spatial (moyenne ± écart-type)")
    ax_t.grid(axis="y")
    ax_t.spines["top"].set_visible(False)
    ax_t.spines["right"].set_visible(False)
    ax_t.legend(loc="upper right")
    save_figure(fig_t, OUT_DIR / "selectivity_stats_per_task_stage0.png", dpi=300)
    print(f"[06 Selectivity] saved figures in {OUT_DIR}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute LangWindowPool alpha_k selectivity statistics across 5 stages.")
    ap.add_argument("--num-frames", type=int, default=100, help="Number of frames across 10 LIBERO-Spatial tasks")
    ap.add_argument("--source", choices=["lmdb", "traces"], default="lmdb")
    ap.add_argument("--step1-ckpt", type=Path, default=None, help="Optional override for Étape 1 checkpoint (e.g. Phase 1 audit)")
    ap.add_argument("--step2-ckpt", type=Path, default=None)
    ap.add_argument("--hilbert-only", action="store_true", help="Patch PTv3 order to Hilbert-only")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--smoke-test", action="store_true", help="Fast check (10 frames = 1 per task)")
    ap.add_argument("--dry-run", action="store_true", help="Print plan without touching GPU")
    args = ap.parse_args()

    ensure_result_dirs()
    models = get_available_models(args.step2_ckpt)
    if args.step1_ckpt is not None:
        models["step1"] = {**MODEL_META["step1"], "ckpt": args.step1_ckpt}
        # When auditing a single explicit checkpoint, skip unrelated step2 unless explicitly passed
        if args.step2_ckpt is None:
            models.pop("step2", None)
    eval_models = [k for k in ("step1", "step2") if k in models]
    n_frames = 10 if args.smoke_test else args.num_frames

    print(f"[06 Selectivity] models={eval_models} | source={args.source} | num_frames={n_frames}")
    if args.dry_run:
        print("[06 Selectivity] DRY-RUN complete (no GPU used).")
        return

    if args.source == "lmdb" and DATA_YAML.exists():
        samples = sample_diverse_frames_from_lmdb(n_frames=n_frames, seed=args.seed)
    else:
        samples = sample_frames_from_traces(n_frames=n_frames, cache_dir=args.cache_dir)
    if not samples:
        print("ERREUR: aucune frame disponible (ni LMDB ni _cache_traces).", file=sys.stderr)
        sys.exit(1)

    all_rows = []
    for m_key in eval_models:
        print(f"[06 Selectivity] evaluating {m_key} (hilbert_only={args.hilbert_only}) on {len(samples)} frames...")
        all_rows.extend(
            evaluate_model_selectivity(
                m_key, models[m_key]["ckpt"], samples, seed=args.seed, hilbert_only=args.hilbert_only
            )
        )

    save_and_plot(all_rows, eval_models)


if __name__ == "__main__":
    main()
