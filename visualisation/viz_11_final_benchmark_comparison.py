#!/usr/bin/env python3
"""Visualisation 11 : Comparatif final des benchmarks longs LIBERO-Spatial (PNG 300 DPI, CPU)."""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# -----------------------------------------------------------------------------
# Paths & Constants
# -----------------------------------------------------------------------------
VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
RESULTS_ROOT = REPO_ROOT / "results"
EXP_DIR = REPO_ROOT / "storage/datasets/PointAct_exprs/libero/pointact"
EXP_PREFIX = (
    "VLAEncDec3DWithActionRegressionModel-concerto-data-libero-spatial-point-"
    "frontview-rot6d-image.frontview_"
)

STEP1_VS_BASE_DIR = RESULTS_ROOT / "step1_vs_baseline_20261126_164746"
BASELINE_LOG_DIR = EXP_DIR / (EXP_PREFIX + "ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm") / "results/checkpoint-32000"
OPTBV2_NATIVE_LOG_DIR = (
    EXP_DIR
    / (EXP_PREFIX + "ck16_lr2e-5_new3e-4_gpu1_bs16_epoch6_step1v2_p2_joint-freeze.vlm")
    / "results/checkpoint-final-10224"
)
OUT_DIR = VIZ_ROOT / "result/11_final_benchmark_comparison"

PAPER_REF_NOMINAL = 97.4  # PointACT paper reference on LIBERO-Spatial (Nominal)

REGIMES = [
    ("none", "Nominal", "Nominal\n(500 ép.)"),
    ("object_shift", "Object Shift (3.5 cm)", "Object Shift\n(3.5 cm)"),
    ("action_noise", "Action Noise (std=0.85)", "Action Noise\n(std=0.85)"),
    ("combined", "Combined (3.5 cm + std=0.60)", "Combined\n(3.5 cm + 0.60)"),
]

SHORT_TASK_LABELS = {
    "0": "T0\nbetween plate\n& ramekin",
    "1": "T1\nnext to\nramekin",
    "2": "T2\nfrom table\ncenter",
    "3": "T3\non cookie\nbox",
    "4": "T4\ntop drawer\nof cabinet",
    "5": "T5\non\nramekin",
    "6": "T6\nnext to\ncookie box",
    "7": "T7\non\nstove",
    "8": "T8\nnext to\nplate",
    "9": "T9\non wooden\ncabinet",
}

COMPACT_TASK_LABELS = {
    "0": "T0\nplate/ram.",
    "1": "T1\nnext ram.",
    "2": "T2\ntable ctr.",
    "3": "T3\ncookie",
    "4": "T4\ndrawer",
    "5": "T5\non ram.",
    "6": "T6\nnext cook.",
    "7": "T7\nstove",
    "8": "T8\nnext plate",
    "9": "T9\ncabinet",
}

# Exact base color palette inherited from plot_step1_vs_baseline.py
MODEL_STYLES = {
    "baseline": {
        "label": "Baseline (ckpt-32000, 2 000 ép.)",
        "short": "Baseline",
        "color": "#94a3b8",
        "edge": "#475569",
        "text": "#334155",
    },
    "step1_v1": {
        "label": "Étape 1 v1 — FT 1024 (ckpt-17040, 2 000 ép.)",
        "short": "Étape 1 v1 (FT 1024)",
        "color": "#2563eb",
        "edge": "#1e40af",
        "text": "#1e3a8a",
    },
    "optb_native": {
        "label": "Option B v2 — Natif Z+Hilbert (ckpt-10224, 500 ép. Nom.)",
        "short": "Option B v2 Natif",
        "color": "#059669",
        "edge": "#065f46",
        "text": "#065f46",
    },
    "optb_hilbert": {
        "label": "Option B v2 + Hilbert seul (ckpt-10224, 1 400 ép.)",
        "short": "Option B v2 + Hilbert",
        "color": "#d97706",
        "edge": "#92400e",
        "text": "#92400e",
    },
}


# -----------------------------------------------------------------------------
# Parsers (Markdown, JSON, and LIBERO .log files)
# -----------------------------------------------------------------------------
def _parse_pct(cell: str) -> float | None:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", cell)
    return float(m.group(1)) if m else None


def parse_libero_nominal_log(log_dir: Path) -> tuple[dict[str, Any] | None, Path | None]:
    """Find the most complete `libero_spatial-*.log` in `log_dir` and parse T0..T9 + total SR (%)."""
    if not log_dir.exists():
        return None, None
    candidates = sorted(log_dir.glob("libero_spatial-*.log"))
    best: tuple[int, dict[str, Any], Path] | None = None

    for lp in candidates:
        per_task: dict[str, float] = {}
        task_idx = 0
        total_sr: float | None = None
        total_eps: int | None = None
        with open(lp, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m_sr = re.search(r"Current task success rate:\s*([0-9.]+)", line)
                if m_sr:
                    per_task[str(task_idx)] = float(m_sr.group(1)) * 100.0
                    task_idx += 1
                m_tot = re.search(r"Total success rate:\s*([0-9.]+)", line)
                if m_tot:
                    total_sr = float(m_tot.group(1)) * 100.0
                m_ep = re.search(r"Total episodes:\s*([0-9]+)", line)
                if m_ep:
                    total_eps = int(m_ep.group(1))
        score = len(per_task) * 1000 + (total_eps or 0)
        if len(per_task) == 10 and total_sr is not None:
            parsed = {
                "overall": total_sr,
                "per_task": per_task,
                "episodes": total_eps or 500,
            }
            if best is None or score >= best[0]:
                best = (score, parsed, lp)

    if best is None:
        return None, None
    return best[1], best[2]


def parse_step1_vs_baseline_md(md_path: Path, json_path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Parse `comparison_summary.md` (and cross-check `comparison_summary.json`) for Baseline & Étape 1 v1."""
    regime_name_map = {
        "nominal": "none",
        "object shift": "object_shift",
        "action noise": "action_noise",
        "combined": "combined",
    }
    out: dict[str, dict[str, Any]] = {
        "baseline": {"overall": {}, "per_task": {r: {} for r, _, _ in REGIMES}},
        "step1_v1": {"overall": {}, "per_task": {r: {} for r, _, _ in REGIMES}},
    }

    current_section: str | None = None
    in_global_table = False

    with open(md_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line.startswith("## Tableau comparatif"):
                in_global_table = True
                current_section = None
                continue
            if line.startswith("## Détail par tâche"):
                in_global_table = False
                continue
            if line.startswith("### "):
                in_global_table = False
                sec_lower = line[4:].strip().lower()
                current_section = None
                for key_prefix, r_key in regime_name_map.items():
                    if sec_lower.startswith(key_prefix):
                        current_section = r_key
                        break
                continue

            if not line.startswith("|"):
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if not parts or parts[0].startswith(":---") or parts[0].startswith("---"):
                continue

            if in_global_table and len(parts) >= 3:
                row_lower = parts[0].lower()
                for key_prefix, r_key in regime_name_map.items():
                    if row_lower.startswith(key_prefix):
                        e1_v = _parse_pct(parts[1])
                        bs_v = _parse_pct(parts[2])
                        if e1_v is not None:
                            out["step1_v1"]["overall"][r_key] = e1_v
                        if bs_v is not None:
                            out["baseline"]["overall"][r_key] = bs_v
                        break
            elif current_section is not None and len(parts) >= 4 and re.fullmatch(r"\d+", parts[0]):
                tid = parts[0]
                e1_v = _parse_pct(parts[2])
                bs_v = _parse_pct(parts[3])
                if e1_v is not None:
                    out["step1_v1"]["per_task"][current_section][tid] = e1_v
                if bs_v is not None:
                    out["baseline"]["per_task"][current_section][tid] = bs_v

    # Optional cross-check with comparison_summary.json
    if json_path is not None and json_path.exists():
        with open(json_path, "r", encoding="utf-8") as fj:
            jdata = json.load(fj)
        for r_key, vals in jdata.items():
            if r_key in out["step1_v1"]["overall"]:
                out["step1_v1"]["overall"][r_key] = vals["step1_sr"] * 100.0
                out["baseline"]["overall"][r_key] = vals["baseline_sr"] * 100.0

    return out


def find_latest_hilbert_summary(results_root: Path) -> Path:
    matches = sorted(glob.glob(str(results_root / "eval_step1v2_hilbert_reduced_*/robustness_summary.md")))
    if not matches:
        raise FileNotFoundError(
            f"No `eval_step1v2_hilbert_reduced_*/robustness_summary.md` found under {results_root}"
        )
    return Path(matches[-1])


def parse_hilbert_robustness_md(md_path: Path) -> dict[str, Any]:
    """Parse `robustness_summary.md` for Option B v2 + Hilbert seul (4 regimes + T0..T9)."""
    regime_name_map = {
        "nominal": "none",
        "object shift": "object_shift",
        "action noise": "action_noise",
        "combined": "combined",
    }
    data: dict[str, Any] = {
        "overall": {},
        "per_task": {r: {} for r, _, _ in REGIMES},
    }
    mode: str | None = None

    with open(md_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if line.startswith("## Tableau comparatif"):
                mode = "global"
                continue
            if line.startswith("## Détail par tâche"):
                mode = "tasks"
                continue
            if not line.startswith("|"):
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if not parts or parts[0].startswith(":---") or parts[0].startswith("---"):
                continue

            if mode == "global" and len(parts) >= 4:
                row_lower = parts[0].lower()
                for key_prefix, r_key in regime_name_map.items():
                    if row_lower.startswith(key_prefix):
                        v = _parse_pct(parts[3])
                        if v is not None:
                            data["overall"][r_key] = v
                        break
            elif mode == "tasks" and len(parts) >= 6:
                m_t = re.fullmatch(r"T?(\d+)", parts[0])
                if m_t:
                    tid = m_t.group(1)
                    for col_idx, r_key in zip((2, 3, 4, 5), ("none", "object_shift", "action_noise", "combined")):
                        v = _parse_pct(parts[col_idx])
                        if v is not None:
                            data["per_task"][r_key][tid] = v
    return data


def load_all_benchmark_data() -> tuple[dict[str, Any], dict[str, str]]:
    """Load all 4 long-benchmark models strictly from disk and return `(models_data, sources)`."""
    sources: dict[str, str] = {}

    comp_md = STEP1_VS_BASE_DIR / "comparison_summary.md"
    comp_json = STEP1_VS_BASE_DIR / "comparison_summary.json"
    s1_base = parse_step1_vs_baseline_md(comp_md, comp_json)
    sources["baseline_perturb"] = str(comp_md)
    sources["step1_v1"] = str(comp_md)

    base_nom, base_nom_path = parse_libero_nominal_log(BASELINE_LOG_DIR)
    if base_nom is not None:
        s1_base["baseline"]["overall"]["none"] = base_nom["overall"]
        s1_base["baseline"]["per_task"]["none"] = base_nom["per_task"]
        sources["baseline_nominal"] = str(base_nom_path)
    else:
        sources["baseline_nominal"] = f"{comp_md} (global 93.6% uniquement — log T0–T9 non trouvé)"

    optb_nom, optb_nom_path = parse_libero_nominal_log(OPTBV2_NATIVE_LOG_DIR)
    if optb_nom is None:
        raise FileNotFoundError(f"Could not find complete Nominal log in {OPTBV2_NATIVE_LOG_DIR}")
    sources["optb_native"] = str(optb_nom_path)

    hilb_md = find_latest_hilbert_summary(RESULTS_ROOT)
    hilb_data = parse_hilbert_robustness_md(hilb_md)
    sources["optb_hilbert"] = str(hilb_md)

    models_data = {
        "baseline": s1_base["baseline"],
        "step1_v1": s1_base["step1_v1"],
        "optb_native": {
            "overall": {"none": optb_nom["overall"]},
            "per_task": {"none": optb_nom["per_task"]},
        },
        "optb_hilbert": hilb_data,
    }
    return models_data, sources


def print_parsed_summary_table(models_data: dict[str, Any], sources: dict[str, str]) -> None:
    """Print parsed values & consistency cross-check to stdout."""
    print("=" * 96)
    print("RÉCAPITULATIF DES DONNÉES PARSÉES — BENCHMARKS LONGS LIBERO-SPATIAL")
    print("=" * 96)
    for k, src in sources.items():
        print(f"  [Source] {k:<18s}: {src}")
    print("-" * 96)
    hdr = f"{'Modèle':<28s} | {'Nominal':>8s} | {'ObjShift':>8s} | {'ActNoise':>8s} | {'Combined':>8s} | {'Moy. 4R':>8s} | {'Max err T0-9':>12s}"
    print(hdr)
    print("-" * 96)
    for m_key in ("baseline", "step1_v1", "optb_native", "optb_hilbert"):
        m = models_data[m_key]
        vals = []
        errs = []
        for r_key, _, _ in REGIMES:
            ov = m["overall"].get(r_key)
            vals.append(f"{ov:7.1f}%" if ov is not None else "       —")
            pt = m["per_task"].get(r_key, {})
            if ov is not None and len(pt) == 10:
                mean_pt = float(np.mean([pt[str(i)] for i in range(10)]))
                errs.append(abs(ov - mean_pt))
        complete_vals = [m["overall"][r] for r, _, _ in REGIMES if r in m["overall"]]
        avg4 = f"{float(np.mean(complete_vals)):7.2f}%" if len(complete_vals) == 4 else "       —"
        err_str = f"{max(errs):10.4f}%" if errs else "           —"
        print(f"{MODEL_STYLES[m_key]['short']:<28s} | {' | '.join(vals)} | {avg4} | {err_str}")
    print("=" * 96)


# -----------------------------------------------------------------------------
# Plotting Helpers (Style matched to plot_step1_vs_baseline.py)
# -----------------------------------------------------------------------------
def _fmt_task_val(v: float) -> str:
    return f"{v:.0f}" if abs(v - 100.0) < 0.05 else f"{v:.1f}"


def _style_axis_base(ax, ylabel: str = "Success Rate (%)") -> None:
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(0, 114)
    ax.set_yticks(np.arange(0, 101, 20))
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# -----------------------------------------------------------------------------
# Figure 01: Global 4 Regimes + Mean (left) & Δ vs Baseline (right)
# -----------------------------------------------------------------------------
def plot_global_4_regimes(models_data: dict[str, Any], out_path: Path) -> Path:
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(17.2, 6.6), dpi=300, gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.16}
    )

    # X positions: 4 regimes at 0, 1, 2, 3; separator at 3.65; Mean (4 regimes) at 4.30
    x_reg = np.array([0.0, 1.0, 2.0, 3.0])
    x_mean = 4.30
    all_x = np.append(x_reg, x_mean)
    x_labels = [lbl_short for _, _, lbl_short in REGIMES] + ["Moyenne\n(4 régimes)"]

    # --- Left Panel: Success Rates (%) ---
    ax_l.axvspan(x_mean - 0.52, x_mean + 0.52, color="#f1f5f9", alpha=0.88, zorder=0)
    ax_l.axvline(3.65, color="#475569", linestyle="--", linewidth=1.4, zorder=2)

    # Nominal group (x = 0.0): 4 models (Baseline, Étape 1 v1, Option B v2 Natif, Option B v2 + Hilbert)
    nom_keys = ["baseline", "step1_v1", "optb_native", "optb_hilbert"]
    w4 = 0.20
    offs4 = np.array([-1.5, -0.5, 0.5, 1.5]) * w4
    for m_key, off in zip(nom_keys, offs4):
        val = models_data[m_key]["overall"]["none"]
        st = MODEL_STYLES[m_key]
        bar = ax_l.bar(
            x_reg[0] + off, val, w4,
            color=st["color"], edgecolor=st["edge"], linewidth=0.85, zorder=3,
        )[0]
        ax_l.text(
            bar.get_x() + bar.get_width() / 2, val + 1.5,
            f"{val:.1f}", ha="center", va="bottom",
            fontsize=7.6, color=st["text"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=6,
        )

    # Perturbed regimes (x = 1, 2, 3) + Mean (4 regimes) (x = 4.30): 3 complete models
    comp_keys = ["baseline", "step1_v1", "optb_hilbert"]
    w3 = 0.25
    offs3 = np.array([-1.0, 0.0, 1.0]) * w3

    reg_keys_only = [r for r, _, _ in REGIMES]
    means_4 = {
        m_key: float(np.mean([models_data[m_key]["overall"][r] for r in reg_keys_only]))
        for m_key in comp_keys
    }

    for j_r, r_key in enumerate(reg_keys_only[1:], start=1):
        for m_key, off in zip(comp_keys, offs3):
            val = models_data[m_key]["overall"][r_key]
            st = MODEL_STYLES[m_key]
            bar = ax_l.bar(
                x_reg[j_r] + off, val, w3,
                color=st["color"], edgecolor=st["edge"], linewidth=0.85, zorder=3,
            )[0]
            ax_l.text(
                bar.get_x() + bar.get_width() / 2, val + 1.4,
                f"{val:.1f}", ha="center", va="bottom",
                fontsize=8.1, color=st["text"], fontweight="bold",
            )

    # 5th group: Mean (4 regimes)
    w3_m = 0.275
    offs3_m = np.array([-1.0, 0.0, 1.0]) * w3_m
    for m_key, off in zip(comp_keys, offs3_m):
        val = means_4[m_key]
        st = MODEL_STYLES[m_key]
        bar = ax_l.bar(
            x_mean + off, val, w3_m,
            color=st["color"], edgecolor=st["edge"], linewidth=1.15, zorder=4,
        )[0]
        ax_l.text(
            bar.get_x() + bar.get_width() / 2, val + 1.6,
            f"{val:.1f}%", ha="center", va="bottom",
            fontsize=7.8, color=st["text"], fontweight="bold",
        )

    # Paper reference horizontal line (97.4% Nominal)
    ax_l.axhline(
        PAPER_REF_NOMINAL, color="#dc2626", linestyle="--", linewidth=1.5, zorder=5, alpha=0.90,
    )
    ax_l.text(
        4.84, PAPER_REF_NOMINAL + 2.0,
        f"Papier PointACT : {PAPER_REF_NOMINAL:.1f}% (Nominal)",
        ha="right", va="bottom", fontsize=8.3, color="#b91c1c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        zorder=6,
    )

    _style_axis_base(ax_l, ylabel="Success Rate (%)")
    ax_l.set_xticks(all_x)
    ax_l.set_xticklabels(x_labels, fontsize=9.2)
    ax_l.get_xticklabels()[-1].set_fontweight("bold")
    ax_l.set_xlim(-0.56, 4.88)
    ax_l.set_title("Taux de succès par régime & Moyenne globale", fontsize=12.2, fontweight="bold", pad=10)

    # --- Right Panel: Gain Δ vs Baseline (pts) ---
    ax_r.axvspan(x_mean - 0.52, x_mean + 0.52, color="#f1f5f9", alpha=0.88, zorder=0)
    ax_r.axvline(3.65, color="#475569", linestyle="--", linewidth=1.4, zorder=2)
    ax_r.axhline(0.0, color="#334155", linewidth=1.1, zorder=2)

    delta_models = ["step1_v1", "optb_hilbert"]
    wd = 0.34
    offs_d = np.array([-0.5, 0.5]) * wd

    all_deltas = []
    for m_key, off in zip(delta_models, offs_d):
        st = MODEL_STYLES[m_key]
        deltas = [
            models_data[m_key]["overall"][r] - models_data["baseline"]["overall"][r]
            for r in reg_keys_only
        ]
        deltas.append(means_4[m_key] - means_4["baseline"])
        all_deltas.extend(deltas)

        bars = ax_r.bar(
            all_x + off, deltas, wd,
            color=st["color"], edgecolor=st["edge"], linewidth=0.95, zorder=3,
        )
        for idx_b, (bar, dval) in enumerate(zip(bars, deltas)):
            sign = "+" if dval >= 0 else ""
            y_txt = dval + 0.25 if dval >= 0 else dval - 0.25
            va = "bottom" if dval >= 0 else "top"
            ax_r.text(
                bar.get_x() + bar.get_width() / 2, y_txt,
                f"{sign}{dval:.1f}", ha="center", va=va,
                fontsize=8.8 if idx_b == 4 else 8.4,
                color=st["text"], fontweight="bold",
            )

    d_min = min(0.0, min(all_deltas))
    d_max = max(all_deltas)
    ax_r.set_ylim(d_min - 1.2, d_max + 2.0)
    ax_r.set_ylabel("Gain Δ vs Baseline (pts)", fontsize=11)
    ax_r.set_xticks(all_x)
    ax_r.set_xticklabels(x_labels, fontsize=9.0)
    ax_r.get_xticklabels()[-1].set_fontweight("bold")
    ax_r.set_xlim(-0.56, 4.88)
    ax_r.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.set_title("Gain de robustesse Δ vs Baseline (points de %)", fontsize=12.2, fontweight="bold", pad=10)

    # Shared top legend
    handles = [
        Patch(facecolor=MODEL_STYLES[k]["color"], edgecolor=MODEL_STYLES[k]["edge"], linewidth=0.9, label=MODEL_STYLES[k]["label"])
        for k in ("baseline", "step1_v1", "optb_native", "optb_hilbert")
    ]
    handles.append(
        Line2D([0], [0], color="#dc2626", linestyle="--", linewidth=1.6, label=f"Référence Papier PointACT ({PAPER_REF_NOMINAL:.1f}% Nominal)")
    )
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=3, frameon=False, fontsize=9.4, columnspacing=1.6,
    )
    fig.suptitle(
        "LIBERO-Spatial — Comparatif Global des Benchmarks Longs (4 Régimes + Moyenne)",
        fontsize=14.0, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.79, bottom=0.12)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# Per-Task Bar Chart Engine (shared by Figs 02–05 and 2x2 Poster Fig 06)
# -----------------------------------------------------------------------------
def _draw_regime_per_task_ax(
    ax,
    regime_key: str,
    regime_title: str,
    models_data: dict[str, Any],
    model_keys: list[str],
    *,
    compact: bool = False,
    show_legend: bool = True,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    task_ids = [str(i) for i in range(10)]
    n_models = len(model_keys)

    # Tasks T0..T9 on left (x = 0..9), separator at 9.65, "Moy." on right (x = 10.35)
    x_tasks = np.arange(10, dtype=float)
    x_mean = 10.38
    all_x = np.append(x_tasks, x_mean)

    lbl_map = COMPACT_TASK_LABELS if compact else SHORT_TASK_LABELS
    x_labels = [lbl_map[tid] for tid in task_ids] + ["Moy."]

    # Shaded background & dashed separator for "Moy." column (exact style of plot_step1_vs_baseline.py)
    ax.axvspan(x_mean - 0.56, x_mean + 0.56, color="#f1f5f9", alpha=0.88, zorder=0)
    ax.axvline(9.68, color="#475569", linestyle="--", linewidth=1.35, zorder=2)

    if n_models == 4:
        task_w = 0.20
        mean_w = 0.215
        offs_t = np.array([-1.5, -0.5, 0.5, 1.5]) * task_w
        offs_m = np.array([-1.5, -0.5, 0.5, 1.5]) * mean_w
    else:
        task_w = 0.265
        mean_w = 0.295
        offs_t = np.array([-1.0, 0.0, 1.0]) * task_w
        offs_m = np.array([-1.0, 0.0, 1.0]) * mean_w

    task_txt_fs = (5.9 if n_models == 4 else 6.4) if compact else (7.0 if n_models == 4 else 7.8)
    mean_txt_fs = (6.3 if n_models == 4 else 6.5) if compact else (8.2 if n_models == 4 else 8.4)
    rotate_task_lbl = (n_models == 4)

    for m_key, ot, om in zip(model_keys, offs_t, offs_m):
        st = MODEL_STYLES[m_key]
        pt_dict = models_data[m_key]["per_task"].get(regime_key, {})
        ov_val = models_data[m_key]["overall"][regime_key]

        # Per-task bars (if per-task data exists for this model/regime)
        if len(pt_dict) == 10:
            vals_t = [pt_dict[tid] for tid in task_ids]
            bars_t = ax.bar(
                x_tasks + ot, vals_t, task_w,
                label=st["label"],
                color=st["color"], edgecolor=st["edge"], linewidth=0.65, zorder=3,
            )
            for bar, h in zip(bars_t, vals_t):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + (1.3 if not rotate_task_lbl else 1.2),
                    _fmt_task_val(h),
                    ha="center", va="bottom",
                    fontsize=task_txt_fs,
                    color=st["text"],
                    fontweight="bold" if m_key != "baseline" else "normal",
                    rotation=90 if rotate_task_lbl else 0,
                    zorder=6,
                )
            mean_label = None
        else:
            mean_label = st["label"]

        # "Moy." bar on the right
        bar_m = ax.bar(
            x_mean + om, ov_val, mean_w,
            label=mean_label,
            color=st["color"], edgecolor=st["edge"], linewidth=1.1, zorder=4,
        )[0]
        mean_lbl_str = f"{ov_val:.1f}" if (compact and not rotate_task_lbl) else f"{ov_val:.1f}%"
        ax.text(
            bar_m.get_x() + bar_m.get_width() / 2,
            ov_val + 1.5,
            mean_lbl_str,
            ha="center", va="bottom",
            fontsize=mean_txt_fs,
            color=st["text"],
            fontweight="bold",
            rotation=90 if rotate_task_lbl else 0,
            zorder=6,
        )

    # Paper reference horizontal line on Nominal
    if regime_key == "none":
        ax.axhline(
            PAPER_REF_NOMINAL, color="#dc2626", linestyle="--", linewidth=1.45, zorder=5,
            label=f"Référence Papier PointACT ({PAPER_REF_NOMINAL:.1f}% Nominal)",
        )
        if not compact:
            ax.annotate(
                f"Papier PointACT : {PAPER_REF_NOMINAL:.1f}%",
                xy=(9.68, PAPER_REF_NOMINAL),
                xytext=(9.48, 114.5),
                ha="right", va="center",
                fontsize=8.4, color="#b91c1c", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#fef2f2", edgecolor="#fca5a5", linewidth=0.8),
                arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
                zorder=7,
            )

    # Build informative subtitle line with exact overall percentages
    summary_parts = [
        f"{MODEL_STYLES[k]['short']}: {models_data[k]['overall'][regime_key]:.1f}%"
        for k in model_keys
    ]
    if compact:
        ax.set_title(
            f"{regime_title}\n" + "  |  ".join(summary_parts),
            fontsize=10.6, fontweight="bold", pad=8,
        )
    else:
        title_pad = 48 if (show_legend and n_models == 4) else (30 if show_legend else 12)
        ax.set_title(
            f"LIBERO-Spatial — {regime_title}\n" + "   |   ".join(summary_parts),
            fontsize=13.0, fontweight="bold", pad=title_pad,
        )

    _style_axis_base(ax, ylabel="Success Rate (%)" if show_ylabel else "")
    ax.set_ylim(0, 122 if rotate_task_lbl else 114)
    ax.set_xticks(all_x)
    ax.set_xticklabels(x_labels, fontsize=7.6 if compact else 8.6)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_fontsize(8.6 if compact else 9.8)
    ax.set_xlim(-0.58, 11.08)

    if show_xlabel:
        ax.set_xlabel(
            'Tâches LIBERO-Spatial ("pick up the black bowl <...> and place it on the plate")',
            fontsize=9.6 if compact else 10.2,
            labelpad=6,
        )

    if show_legend:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.015),
            ncol=3,
            frameon=False,
            fontsize=9.0,
            columnspacing=1.5,
        )


def plot_single_regime_detail(
    regime_key: str,
    regime_title: str,
    models_data: dict[str, Any],
    model_keys: list[str],
    out_path: Path,
) -> Path:
    figsize = (17.4, 7.2) if len(model_keys) == 4 else (16.4, 6.5)
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    _draw_regime_per_task_ax(
        ax, regime_key, regime_title, models_data, model_keys,
        compact=False, show_legend=True, show_xlabel=True, show_ylabel=True,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# Figure 06: 2x2 High-Resolution Poster Synthesis (All 4 Regimes)
# -----------------------------------------------------------------------------
def plot_poster_2x2_synthesis(models_data: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(21.5, 12.4), dpi=300)
    flat_axes = axes.ravel()

    for idx, (r_key, r_title, _) in enumerate(REGIMES):
        ax = flat_axes[idx]
        m_keys = (
            ["baseline", "step1_v1", "optb_native", "optb_hilbert"]
            if r_key == "none"
            else ["baseline", "step1_v1", "optb_hilbert"]
        )
        _draw_regime_per_task_ax(
            ax, r_key, r_title, models_data, m_keys,
            compact=True,
            show_legend=False,
            show_xlabel=(idx >= 2),
            show_ylabel=(idx % 2 == 0),
        )

    # Single shared clean legend at the top
    handles = [
        Patch(facecolor=MODEL_STYLES[k]["color"], edgecolor=MODEL_STYLES[k]["edge"], linewidth=0.9, label=MODEL_STYLES[k]["label"])
        for k in ("baseline", "step1_v1", "optb_native", "optb_hilbert")
    ]
    handles.append(
        Line2D([0], [0], color="#dc2626", linestyle="--", linewidth=1.6, label=f"Référence Papier PointACT ({PAPER_REF_NOMINAL:.1f}% Nominal)")
    )
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
        ncol=3, frameon=False, fontsize=10.5, columnspacing=1.8,
    )
    fig.suptitle(
        "LIBERO-Spatial — Synthèse Complète par Tâche (T0–T9 + Moyenne) sur les 4 Régimes",
        fontsize=16.0, fontweight="bold", y=0.982,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.855, bottom=0.075, wspace=0.11, hspace=0.31)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Generate final LIBERO-Spatial long-benchmark comparison PNGs (300 DPI).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models_data, sources = load_all_benchmark_data()
    print_parsed_summary_table(models_data, sources)

    generated: list[Path] = []
    generated.append(plot_global_4_regimes(models_data, args.out_dir / "01_comparatif_global_4_regimes.png"))
    generated.append(
        plot_single_regime_detail(
            "none", "Nominal (500 ép./modèle)", models_data,
            ["baseline", "step1_v1", "optb_native", "optb_hilbert"],
            args.out_dir / "02_detail_taches_nominal.png",
        )
    )
    generated.append(
        plot_single_regime_detail(
            "object_shift", "Object Shift (3.5 cm)", models_data,
            ["baseline", "step1_v1", "optb_hilbert"],
            args.out_dir / "03_detail_taches_object_shift.png",
        )
    )
    generated.append(
        plot_single_regime_detail(
            "action_noise", "Action Noise (std=0.85)", models_data,
            ["baseline", "step1_v1", "optb_hilbert"],
            args.out_dir / "04_detail_taches_action_noise.png",
        )
    )
    generated.append(
        plot_single_regime_detail(
            "combined", "Combined (3.5 cm + std=0.60)", models_data,
            ["baseline", "step1_v1", "optb_hilbert"],
            args.out_dir / "05_detail_taches_combined.png",
        )
    )
    generated.append(plot_poster_2x2_synthesis(models_data, args.out_dir / "06_poster_synthese_4_regimes.png"))

    print(f"\nFigures PNG 300 DPI générées ({len(generated)}) dans {args.out_dir} :")
    for p in generated:
        size_kb = p.stat().st_size / 1024.0
        print(f"  - {p.name} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
