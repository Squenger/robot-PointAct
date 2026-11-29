#!/usr/bin/env python3
"""Visualisation 05 : Ouverture des portes Gated Point CA tanh(g) (Stages 3 & 4, CPU pur)."""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from pathlib import Path

# Enforce CPU-only execution before any torch/safetensors import
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
sys.path.insert(0, str(VIZ_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from common_hooks import (  # noqa: E402
    MODEL_META,
    RESULT_ROOT,
    STEP1_CKPT,
    detect_step2_ckpt,
    ensure_result_dirs,
    save_figure,
    setup_pub_style,
)

OUT_DIR = RESULT_ROOT / "05_gated_point_ca_gates"
GATE_KEY_RE = re.compile(r"enc\.enc(\d+)\.ca_block(\d+)\.point_ca_gate$")


def _find_safetensor_files(ckpt_dir: Path) -> list[Path]:
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        return [single]
    return sorted(ckpt_dir.glob("*.safetensors"))


def read_point_ca_gates_cpu(ckpt_dir: Path) -> list[dict]:
    """Read only `*.point_ca_gate` scalar tensors from safetensors on pure CPU."""
    from safetensors import safe_open

    rows = []
    for sf in _find_safetensor_files(ckpt_dir):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for key in f.keys():
                m = GATE_KEY_RE.search(key)
                if not m:
                    continue
                stage, blk = int(m.group(1)), int(m.group(2))
                raw_val = float(f.get_tensor(key).float().reshape(-1)[0].item())
                rows.append(
                    {
                        "stage": stage,
                        "block": blk,
                        "label": f"S{stage}-B{blk}",
                        "key": key,
                        "raw": raw_val,
                        "tanh": math.tanh(raw_val),
                    }
                )
    rows.sort(key=lambda r: (r["stage"], r["block"]))
    return rows


def write_csv_and_md(step1_rows: list[dict], step2_rows: list[dict] | None, step1_ckpt: Path, step2_ckpt: Path | None) -> None:
    s2_map = {(r["stage"], r["block"]): r for r in (step2_rows or [])}
    csv_path = OUT_DIR / "gated_point_ca_gates.csv"
    md_path = OUT_DIR / "gated_point_ca_gates.md"

    fieldnames = ["stage", "block", "label", "key", "init_raw", "init_tanh", "step1_raw", "step1_tanh"]
    if step2_rows:
        fieldnames += ["step2_raw", "step2_tanh", "delta_tanh_e2_e1"]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in step1_rows:
            row = {
                "stage": r["stage"],
                "block": r["block"],
                "label": r["label"],
                "key": r["key"],
                "init_raw": 0.0,
                "init_tanh": 0.0,
                "step1_raw": f"{r['raw']:.8f}",
                "step1_tanh": f"{r['tanh']:.8f}",
            }
            if step2_rows and (r["stage"], r["block"]) in s2_map:
                r2 = s2_map[(r["stage"], r["block"])]
                row["step2_raw"] = f"{r2['raw']:.8f}"
                row["step2_tanh"] = f"{r2['tanh']:.8f}"
                row["delta_tanh_e2_e1"] = f"{r2['tanh'] - r['tanh']:+.8f}"
            w.writerow(row)

    # Markdown report
    s1_vals = np.array([r["tanh"] for r in step1_rows], dtype=np.float64)
    lines = [
        "# Ouverture des portes Gated Point Cross-Attention — $\\tanh(g)$ (Étages 3 et 4)\n",
        f"- **Init (warm-start)** : $g = 0 \\Rightarrow \\tanh(g) = 0.0$ (identité exacte au pas 0)",
        f"- **Étape 1** : `{step1_ckpt.name}` — 14 portes actives (Stage 3 : 12 blocs, Stage 4 : 2 blocs ; `enc4.ca_block2` sans branche point)",
    ]
    if step2_rows and step2_ckpt is not None:
        s2_vals = np.array([r["tanh"] for r in step2_rows], dtype=np.float64)
        lines.append(f"- **Étape 2** : `{step2_ckpt.name}` — 14 portes actives")
    else:
        lines.append("- **Étape 2** : *checkpoint non encore disponible — sera intégré automatiquement dès fin d'entraînement*")

    lines.append("\n## Statistiques globales\n")
    lines.append("| Modèle | Moyenne $\\tanh(g)$ | Moyenne $|\\tanh(g)|$ | Max $|\\tanh(g)|$ | Min $\\tanh(g)$ | Max $\\tanh(g)$ |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    lines.append("| Init (warm-start) | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |")
    lines.append(
        f"| Étape 1 (LangPool + Gated PointCA) | {s1_vals.mean():+.6f} | {np.abs(s1_vals).mean():.6f} | "
        f"{np.abs(s1_vals).max():.6f} | {s1_vals.min():+.6f} | {s1_vals.max():+.6f} |"
    )
    if step2_rows:
        s2_vals = np.array([r["tanh"] for r in step2_rows], dtype=np.float64)
        lines.append(
            f"| Étape 2 (+ Semantic Point-Dropout) | {s2_vals.mean():+.6f} | {np.abs(s2_vals).mean():.6f} | "
            f"{np.abs(s2_vals).max():.6f} | {s2_vals.min():+.6f} | {s2_vals.max():+.6f} |"
        )

    lines.append("\n## Valeurs exactes par bloc\n")
    if step2_rows:
        lines.append("| Bloc | Étage | Init $\\tanh(g)$ | Étape 1 $g$ | Étape 1 $\\tanh(g)$ | Étape 2 $g$ | Étape 2 $\\tanh(g)$ | $\\Delta \\tanh(g)$ |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        lines.append("| Bloc | Étage | Init $\\tanh(g)$ | Étape 1 $g$ | Étape 1 $\\tanh(g)$ |")
        lines.append("| :---: | :---: | :---: | :---: | :---: |")

    for r in step1_rows:
        if step2_rows and (r["stage"], r["block"]) in s2_map:
            r2 = s2_map[(r["stage"], r["block"])]
            lines.append(
                f"| `{r['label']}` | Stage {r['stage']} | 0.000000 | {r['raw']:+.6f} | **{r['tanh']:+.6f}** | "
                f"{r2['raw']:+.6f} | **{r2['tanh']:+.6f}** | {r2['tanh'] - r['tanh']:+.6f} |"
            )
        else:
            lines.append(f"| `{r['label']}` | Stage {r['stage']} | 0.000000 | {r['raw']:+.6f} | **{r['tanh']:+.6f}** |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[05 Gates] saved CSV: {csv_path}")
    print(f"[05 Gates] saved MD:  {md_path}")


def plot_gates_figure(
    step1_rows: list[dict],
    step2_rows: list[dict] | None,
    step1_ckpt: Path | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    setup_pub_style()
    labels = [r["label"] for r in step1_rows]
    s1 = np.array([r["tanh"] for r in step1_rows], dtype=np.float64)
    has_s2 = bool(step2_rows)
    s2_map = {(r["stage"], r["block"]): r["tanh"] for r in (step2_rows or [])}
    s2 = np.array([s2_map.get((r["stage"], r["block"]), np.nan) for r in step1_rows], dtype=np.float64) if has_s2 else None

    all_vals = np.concatenate([s1, s2[~np.isnan(s2)]]) if has_s2 else s1
    max_abs = max(float(np.max(np.abs(all_vals))), 1e-6)
    # Choose human-friendly units: x1e-4 when all gates are < 5e-3, else raw tanh(g)
    if max_abs < 0.005:
        scale = 1e4
        unit_str = "$\\times 10^{-4}$"
        fmt_val = lambda v: f"{v * scale:+.2f}"
    else:
        scale = 1.0
        unit_str = ""
        fmt_val = lambda v: f"{v:+.3f}"

    scaled_all = all_vals * scale
    y_min_v = float(np.min(scaled_all))
    y_max_v = float(np.max(scaled_all))
    peak = max(abs(y_min_v), abs(y_max_v), 1e-5)

    # Tight auto-zoom around real values (no hardcoded [-1, 1] floor)
    if y_min_v >= -0.002 * scale:
        ylim_lo = min(-0.005 * scale, y_min_v - 0.16 * peak)
        ylim_hi = y_max_v * 1.38
    elif y_max_v <= 0.002 * scale:
        ylim_lo = y_min_v * 1.38
        ylim_hi = max(0.005 * scale, y_max_v + 0.16 * peak)
    else:
        ylim_lo = y_min_v - 0.30 * peak
        ylim_hi = y_max_v + 0.36 * peak
    y_range = max(ylim_hi - ylim_lo, 1e-5)

    x = np.arange(len(labels))
    fig, (ax_bar, ax_hist) = plt.subplots(
        1, 2, figsize=(14.6, 5.4), dpi=300, gridspec_kw={"width_ratios": [2.25, 1.0]}
    )

    # Left: Bar chart per block across Stage 3 & Stage 4
    ax_bar.axhline(0.0, color="#334155", lw=1.1, zorder=2, label="Init warm-start ($\\tanh(0)=0$)")
    if has_s2:
        w = 0.38
        b1 = ax_bar.bar(
            x - w / 2, s1 * scale, w,
            color=MODEL_META["step1"]["color"], edgecolor=MODEL_META["step1"]["edge"], lw=0.7,
            label=MODEL_META["step1"]["label"], zorder=3,
        )
        b2 = ax_bar.bar(
            x + w / 2, s2 * scale, w,
            color=MODEL_META["step2"]["color"], edgecolor=MODEL_META["step2"]["edge"], lw=0.7,
            label=MODEL_META["step2"]["label"], zorder=3,
        )
        bars_to_annotate = [(b1, s1, "#1e3a8a", 0), (b2, s2, "#065f46", 1)]
    else:
        w = 0.58
        pos_mask = s1 >= 0
        neg_mask = ~pos_mask
        b1_pos = ax_bar.bar(
            x[pos_mask], s1[pos_mask] * scale, w,
            color=MODEL_META["step1"]["color"], edgecolor=MODEL_META["step1"]["edge"], lw=0.8, zorder=3,
            label=f"{MODEL_META['step1']['label']} ($>0$)",
        )
        b1_neg = ax_bar.bar(
            x[neg_mask], s1[neg_mask] * scale, w,
            color="#dc2626", edgecolor="#991b1b", lw=0.8, zorder=3,
            label=f"{MODEL_META['step1']['label']} ($<0$)",
        )
        bars_to_annotate = [(b1_pos, s1[pos_mask], "#1e3a8a", 0), (b1_neg, s1[neg_mask], "#991b1b", 0)]

    base_off = 0.022 * y_range
    for bars, vals, col, series_idx in bars_to_annotate:
        for bi, (bar, v) in enumerate(zip(bars, vals)):
            if np.isnan(v):
                continue
            # Slight vertical stagger between paired series / adjacent bars to prevent overlap
            extra_stagger = (0.040 * y_range) if (has_s2 and series_idx == 1) else (
                (0.022 * y_range) if (not has_s2 and bi % 2 == 1) else 0.0
            )
            off = base_off + extra_stagger
            y_pos = v * scale + (off if v >= 0 else -off)
            va = "bottom" if v >= 0 else "top"
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                fmt_val(v),
                ha="center",
                va=va,
                fontsize=6.8 if has_s2 else 7.4,
                color=col,
                fontweight="bold",
            )

    # Separator between Stage 3 (12 blocks) and Stage 4 (2 blocks)
    n_s3 = sum(1 for r in step1_rows if r["stage"] == 3)
    if 0 < n_s3 < len(step1_rows):
        ax_bar.axvline(n_s3 - 0.5, color="#475569", ls="--", lw=1.2, zorder=2)
        ax_bar.axvspan(n_s3 - 0.5, len(step1_rows) - 0.3, color="#f1f5f9", alpha=0.65, zorder=0)
        y_top_lbl = ylim_hi - 0.03 * y_range
        ax_bar.text((n_s3 - 1) / 2, y_top_lbl, "Stage 3 (512 ch, 12 blocs)", ha="center", va="top",
                    fontsize=9, fontweight="bold", color="#334155")
        ax_bar.text(n_s3 + (len(step1_rows) - n_s3 - 1) / 2 + 0.05, y_top_lbl, "Stage 4\n(768 ch, 2 bl.*)",
                    ha="center", va="top", fontsize=8.2, fontweight="bold", color="#334155")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax_bar.set_ylabel(f"Ouverture de porte $\\tanh(g)$ {unit_str}")
    ax_bar.set_xlabel("Blocs de Gated Point Cross-Attention (*S4-B2 sans branche point)")
    ax_bar.set_ylim(ylim_lo, ylim_hi)
    ax_bar.grid(axis="y")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right" if y_min_v < 0 else "upper left", fontsize=8.2)
    ax_bar.set_title("Valeurs de $\\tanh(g)$ par bloc (Étages 3 et 4)")

    # Right: Distribution histogram + quantitative summary box
    h_lo = min(0.0, y_min_v) - 0.12 * peak
    h_hi = max(0.0, y_max_v) + 0.12 * peak
    bins = np.linspace(h_lo, h_hi, 11)
    counts, _, _ = ax_hist.hist(
        s1 * scale, bins=bins, color=MODEL_META["step1"]["color"], alpha=0.72, edgecolor="white",
        label=f"{MODEL_META['step1']['short']} (mean $|\\tanh g|$={np.abs(s1).mean():.2e})",
    )
    max_c = float(counts.max()) if len(counts) else 1.0
    if has_s2:
        c2, _, _ = ax_hist.hist(
            s2 * scale, bins=bins, color=MODEL_META["step2"]["color"], alpha=0.62, edgecolor="white",
            label=f"Étape 2 (mean $|\\tanh g|$={np.abs(s2).mean():.2e})",
        )
        max_c = max(max_c, float(c2.max()) if len(c2) else 1.0)
    ax_hist.set_ylim(0, max_c * 1.45)
    ax_hist.axvline(0.0, color="#334155", ls="--", lw=1.2, label="Init = 0.0")
    ax_hist.set_xlabel(f"$\\tanh(g)$ {unit_str}")
    ax_hist.set_ylabel("Nombre de blocs")
    ax_hist.set_title("Distribution des portes")
    ax_hist.grid(axis="y")
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.legend(loc="upper left", fontsize=7.8)

    note = (
        f"{MODEL_META['step1']['short']} (14 portes) :\n"
        f"  mean |tanh(g)| = {np.abs(s1).mean():.2e}\n"
        f"  max  |tanh(g)| = {np.abs(s1).max():.2e}\n"
        f"  (>0 : {int((s1 > 0).sum())}/14, <0 : {int((s1 < 0).sum())}/14)\n"
        f"Saturation théorique : ±1.0"
    )
    if has_s2:
        note += (
            f"\nÉtape 2 (14 portes) :\n"
            f"  mean |tanh(g)| = {np.abs(s2).mean():.2e}\n"
            f"  max  |tanh(g)| = {np.abs(s2).max():.2e}"
        )
    ax_hist.text(
        0.97, 0.56, note, transform=ax_hist.transAxes, ha="right", va="top",
        fontsize=8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )

    ckpt_tag = step1_ckpt.name if step1_ckpt is not None else "Option B v2"
    title_models = (
        f"Init vs {MODEL_META['step1']['short']} vs Étape 2"
        if has_s2
        else f"Init (0.0) vs {MODEL_META['step1']['short']} ({ckpt_tag})"
    )
    fig.suptitle(
        f"Gated Point Cross-Attention — Ouverture des portes $\\tanh(g)$ ({title_models})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = save_figure(fig, OUT_DIR / "gated_point_ca_gates_overview.png", dpi=300)
    print(f"[05 Gates] saved PNG: {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser(description="CPU-only extraction and plotting of Gated Point CA tanh(g) gates.")
    ap.add_argument("--step1-ckpt", type=Path, default=STEP1_CKPT)
    ap.add_argument("--step2-ckpt", type=Path, default=None, help="Optional Step 2 checkpoint (auto-detected if present)")
    ap.add_argument("--dry-run", action="store_true", help="Check checkpoints without reading tensors")
    args = ap.parse_args()

    ensure_result_dirs()
    s1_ckpt = args.step1_ckpt
    s2_ckpt = detect_step2_ckpt(args.step2_ckpt)

    print(f"[05 Gates | CPU-only] Étape 1: {s1_ckpt} (exists={s1_ckpt.exists()})")
    print(f"[05 Gates | CPU-only] Étape 2: {s2_ckpt if s2_ckpt else '<non encore présent>'}")
    if args.dry_run:
        print("[05 Gates] DRY-RUN complete.")
        return

    if not s1_ckpt.exists():
        print(f"ERREUR: checkpoint Étape 1 introuvable : {s1_ckpt}", file=sys.stderr)
        sys.exit(1)

    step1_rows = read_point_ca_gates_cpu(s1_ckpt)
    step2_rows = read_point_ca_gates_cpu(s2_ckpt) if s2_ckpt is not None else None

    print(f"\n[05 Gates] {len(step1_rows)} portes extraites pour Étape 1 :")
    for r in step1_rows:
        print(f"  {r['label']:<6s} ({r['key']}): g={r['raw']:+.6f}  tanh(g)={r['tanh']:+.6f}")

    write_csv_and_md(step1_rows, step2_rows, s1_ckpt, s2_ckpt)
    plot_gates_figure(step1_rows, step2_rows, step1_ckpt=s1_ckpt)


if __name__ == "__main__":
    main()
