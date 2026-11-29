"""Shared utilities, checkpoint discovery, 3D-to-2D projection, video/figure helpers,
and non-intrusive PyTorch forward hooks for PointACT internal visualizations.

Zero modifications to `pointact/` are required:
- `LangWindowPool` already populates `last_window_weights` in eval mode.
- `SerializedAttentionWithAction` exposes `qkv`, `scale`, `num_heads`, `channels`,
  `order_index`, `patch_size`, and `get_padding_and_inverse(point)` so both exact
  window assignments `W_k` and exact BWSA action-to-point attention maps can be
  captured cleanly from pure PyTorch pre/post forward hooks.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # allow stdlib-only orchestrators (system python3) to import paths/checkpoint helpers
    np = None  # type: ignore[assignment]

# -----------------------------------------------------------------------------
# Paths & Checkpoints
# -----------------------------------------------------------------------------
VIZ_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VIZ_ROOT.parent
RESULT_ROOT = VIZ_ROOT / "result"
CACHE_DIR = RESULT_ROOT / "_cache_traces"

EXP_DIR = REPO_ROOT / "storage/datasets/PointAct_exprs/libero/pointact"
EXP_PREFIX = (
    "VLAEncDec3DWithActionRegressionModel-concerto-data-libero-spatial-point-"
    "frontview-rot6d-image.frontview_"
)

BASELINE_CKPT = (
    EXP_DIR / (EXP_PREFIX + "ck16_lr5e-5_gpu1_bs32_epoch50-freeze.vlm") / "checkpoint-32000"
)
STEP1_CKPT = (
    EXP_DIR
    / (EXP_PREFIX + "ck16_lr2e-5_new3e-4_gpu1_bs16_epoch6_step1v2_p2_joint-freeze.vlm")
    / "checkpoint-final-10224"
)
LEGACY_STEP1_CKPT = (
    EXP_DIR
    / (EXP_PREFIX + "ck16_lr2e-5_gpu1_bs16_epoch10_langpool_pointca-freeze.vlm")
    / "checkpoint-final-17040"
)
STEP2_RUN_DIR = EXP_DIR / (
    EXP_PREFIX + "ck16_lr1e-5_gpu1_bs16_epoch6_langpool_pointca_pdrop-freeze.vlm"
)

RESULT_SUBDIRS = [
    "_cache_traces",
    "01_window_pooling_format_A_rgb_heatmap",
    "02_window_pooling_format_B_3d_chunk",
    "03_window_pooling_format_C_counterfactual",
    "04_window_pooling_format_AC_poster",
    "05_gated_point_ca_gates",
    "06_window_pooling_selectivity_stats",
    "07_point_occlusion_resilience",
    "08_ptv3_multiscale_windows",
    "09_bwsa_action_horizon_attn",
    "10_object_shift_trajectories_k8",
]

MODEL_META = {
    "baseline": {
        "label": "Baseline",
        "short": "Baseline",
        "color": "#64748b",
        "edge": "#334155",
    },
    "step1": {
        "label": "Option B v2 (LangPool v2 + Gated PointCA)",
        "short": "Option B v2",
        "color": "#2563eb",
        "edge": "#1e3a8a",
    },
    "step2": {
        "label": "Étape 2 (+ Semantic Point-Dropout)",
        "short": "Étape 2",
        "color": "#059669",
        "edge": "#065f46",
    },
}

LIBERO_SPATIAL_TASKS = {
    0: "pick up the black bowl between the plate and the ramekin and place it on the plate",
    1: "pick up the black bowl next to the ramekin and place it on the plate",
    2: "pick up the black bowl from table center and place it on the plate",
    3: "pick up the black bowl on the cookie box and place it on the plate",
    4: "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    5: "pick up the black bowl on the ramekin and place it on the plate",
    6: "pick up the black bowl next to the cookie box and place it on the plate",
    7: "pick up the black bowl on the stove and place it on the plate",
    8: "pick up the black bowl next to the plate and place it on the plate",
    9: "pick up the black bowl on the wooden cabinet and place it on the plate",
}

LIBERO_SPATIAL_SHORT = {
    0: "T0: between plate & ramekin",
    1: "T1: next to ramekin",
    2: "T2: from table center",
    3: "T3: on cookie box",
    4: "T4: top drawer of cabinet",
    5: "T5: on ramekin",
    6: "T6: next to cookie box",
    7: "T7: on stove",
    8: "T8: next to plate",
    9: "T9: on wooden cabinet",
}

DEFAULT_WORKSPACE = {
    "X_BBOX": [-0.5, 0.5],
    "Y_BBOX": [-0.5, 0.5],
    "Z_BBOX": [0.907, 2.0],
}


def ensure_result_dirs() -> None:
    for sub in RESULT_SUBDIRS:
        (RESULT_ROOT / sub).mkdir(parents=True, exist_ok=True)


def detect_step2_ckpt(user_path: str | Path | None = None) -> Path | None:
    """Resolve Step 2 checkpoint: explicit checkpoint dir, run dir, or latest checkpoint-final-*."""
    base = Path(user_path) if user_path else STEP2_RUN_DIR
    if not base.exists():
        return None
    if (base / "config.json").exists():
        return base
    finals = [
        p
        for p in base.glob("checkpoint-final-*")
        if (p / "config.json").exists() and p.name.rsplit("-", 1)[-1].isdigit()
    ]
    if finals:
        return max(finals, key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    # Fallback: latest numbered checkpoint-* if training saved intermediate checkpoints
    ckpts = [
        p
        for p in base.glob("checkpoint-*")
        if (p / "config.json").exists() and p.name.rsplit("-", 1)[-1].isdigit()
    ]
    return max(ckpts, key=lambda p: int(p.name.rsplit("-", 1)[-1])) if ckpts else None


def get_available_models(
    step2_ckpt: str | Path | None = None,
    step1_ckpt: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return available checkpoints in canonical order (baseline, step1, and step2 if present)."""
    out: dict[str, dict[str, Any]] = {}
    if (BASELINE_CKPT / "config.json").exists():
        out["baseline"] = {**MODEL_META["baseline"], "ckpt": BASELINE_CKPT}
    s1 = Path(step1_ckpt) if step1_ckpt is not None else STEP1_CKPT
    if (s1 / "config.json").exists():
        out["step1"] = {**MODEL_META["step1"], "ckpt": s1}
    s2 = detect_step2_ckpt(step2_ckpt)
    if s2 is not None and (s2 / "config.json").exists():
        out["step2"] = {**MODEL_META["step2"], "ckpt": s2}
    return out


# -----------------------------------------------------------------------------
# Publication Matplotlib & Video Helpers
# -----------------------------------------------------------------------------
def setup_pub_style() -> None:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "grid.color": "#cbd5e1",
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
        }
    )


def save_figure(fig, path: str | Path, dpi: int = 300) -> Path:
    import matplotlib.pyplot as plt

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def fig_to_rgb_array(fig) -> np.ndarray:
    """Render a matplotlib Figure to an even-dimension (H, W, 3) uint8 RGB array."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    h, w = buf.shape[:2]
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    return buf[:h_even, :w_even, :]


class VideoWriter:
    """PowerPoint / Google Slides compatible MP4 writer (H.264 + yuv420p)."""

    def __init__(self, path: str | Path, fps: int = 10):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._writer = None
        self._mode = None

    def append_data(self, frame_rgb: np.ndarray) -> None:
        frame = np.asarray(frame_rgb, dtype=np.uint8)
        h, w = frame.shape[:2]
        frame = frame[: h - (h % 2), : w - (w % 2), :3]
        if self._writer is None:
            try:
                import imageio

                self._writer = imageio.get_writer(
                    str(self.path),
                    fps=self.fps,
                    codec="libx264",
                    quality=8,
                    pixelformat="yuv420p",
                    macro_block_size=1,
                    ffmpeg_log_level="error",
                )
                self._mode = "imageio"
            except Exception:
                import cv2

                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(
                    str(self.path), fourcc, float(self.fps), (frame.shape[1], frame.shape[0])
                )
                self._mode = "cv2"

        if self._mode == "imageio":
            self._writer.append_data(frame)
        else:
            self._writer.write(frame[:, :, ::-1])

    def close(self) -> None:
        if self._writer is not None:
            if self._mode == "imageio":
                self._writer.close()
            else:
                self._writer.release()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


# -----------------------------------------------------------------------------
# Geometry, Camera Projection, Action Chunks & Trace I/O
# -----------------------------------------------------------------------------
def project_points_to_rgb(
    xyz_world: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic_c2w: np.ndarray,
    img_h: int = 256,
    img_w: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact inverse of `pointact.utils.depth.depth_to_point_cloud`.

    Returns (u, v, z_cam, valid_mask) in pixel coordinates matching `front_image`.
    """
    pts = np.asarray(xyz_world, dtype=np.float64).reshape(-1, 3)
    w2c = np.linalg.inv(np.asarray(extrinsic_c2w, dtype=np.float64))
    p_cam = (w2c[:3, :3] @ pts.T).T + w2c[:3, 3]
    z = p_cam[:, 2]
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    safe_z = np.where(z > 1e-4, z, 1.0)
    u = fx * (p_cam[:, 0] / safe_z) + cx
    v = fy * (p_cam[:, 1] / safe_z) + cy
    valid = (z > 1e-4) & (u >= 0) & (u <= img_w - 1) & (v >= 0) & (v <= img_h - 1)
    return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32), valid


def depth_to_world_grid(
    depth_hw: np.ndarray, intrinsic: np.ndarray, extrinsic_c2w: np.ndarray
) -> np.ndarray:
    """Reconstruct (H, W, 3) world-frame point map from saved depth + camera matrices."""
    h, w = depth_hw.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    z = depth_hw.astype(np.float32)
    x_cam = (u - cx) * z / fx
    y_cam = (v - cy) * z / fy
    cam_pts = np.stack([x_cam, y_cam, z], axis=-1).reshape(-1, 3)
    homo = np.concatenate([cam_pts, np.ones((len(cam_pts), 1), dtype=np.float32)], axis=1)
    world = (np.asarray(extrinsic_c2w, dtype=np.float32) @ homo.T).T[:, :3]
    return world.reshape(h, w, 3).astype(np.float32)


def chunk_to_3d_trajectory(
    ee_pos: np.ndarray,
    action_chunk: np.ndarray,
    step_scale: float = 0.05,
) -> np.ndarray:
    """Integrate a 16-step delta-xyz action chunk starting from `ee_pos` -> (H+1, 3)."""
    ee = np.asarray(ee_pos, dtype=np.float32).reshape(3)
    deltas = np.asarray(action_chunk[:, :3], dtype=np.float32) * float(step_scale)
    traj = np.vstack([ee[None, :], ee[None, :] + np.cumsum(deltas, axis=0)])
    return traj


def compute_selectivity_metrics(alpha: np.ndarray) -> dict[str, float]:
    """Compute window-pooling selectivity metrics from a probability vector alpha (length K)."""
    a = np.asarray(alpha, dtype=np.float64).reshape(-1)
    k = len(a)
    if k == 0:
        return {"K": 0, "max_alpha": np.nan, "uniform": np.nan, "ratio": np.nan, "entropy": np.nan, "norm_entropy": np.nan}
    s = a.sum()
    if s > 0:
        a = a / s
    max_a = float(a.max())
    uniform = 1.0 / k
    ratio = max_a / uniform
    eps = 1e-12
    ent = float(-(a * np.log(np.clip(a, eps, 1.0))).sum())
    norm_ent = float(ent / math.log(k)) if k > 1 else float("nan")
    return {
        "K": int(k),
        "max_alpha": max_a,
        "uniform": uniform,
        "ratio": ratio,
        "entropy": ent,
        "norm_entropy": norm_ent,
    }


def load_trace_npz(path: str | Path) -> dict[str, Any]:
    """Load a trace .npz saved by `collect_rollout_traces.py`."""
    data = np.load(path, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    if "meta_json" in out:
        raw = out["meta_json"]
        out["meta"] = json.loads(str(raw.item() if hasattr(raw, "item") else raw))
    if "occlusion_events_json" in out:
        raw = out["occlusion_events_json"]
        out["occlusion_events"] = json.loads(str(raw.item() if hasattr(raw, "item") else raw))
    return out


def find_cached_traces(
    model: str | None = None,
    regime: str | None = None,
    task_id: int | None = None,
    cache_dir: Path = CACHE_DIR,
) -> list[Path]:
    """Return sorted trace .npz files matching optional filters."""
    if not cache_dir.exists():
        return []
    matches = []
    for p in sorted(cache_dir.glob("*.npz")):
        name = p.stem
        # Naming: <model>__<regime>__task<tid>__ep<eidx>
        parts = name.split("__")
        if len(parts) < 4:
            continue
        m_name, r_name, t_part = parts[0], parts[1], parts[2]
        if model is not None and m_name != model:
            continue
        if regime is not None and r_name != regime:
            continue
        if task_id is not None and t_part != f"task{task_id}":
            continue
        matches.append(p)
    return matches


def select_keyframe_indices(num_steps: int, n_keys: int = 4) -> list[int]:
    """Select representative phase indices: Approach -> Pre-grasp -> Grasp/Lift -> Place."""
    if num_steps <= n_keys:
        return list(range(num_steps))
    fracs = np.linspace(0.08, 0.90, n_keys)
    idxs = [int(round(f * (num_steps - 1))) for f in fracs]
    return sorted(set(idxs))


# -----------------------------------------------------------------------------
# Non-Intrusive PyTorch Instrumentation Hooks (GPU / Eval Inference Only)
# -----------------------------------------------------------------------------
_ENC_ATTN_RE = re.compile(r"enc\.enc(\d+)\.block(\d+)\.attn$")
_ENC_CA_RE = re.compile(r"enc\.enc(\d+)\.ca_block(\d+)$")


class PointActVizHooks:
    """Attach pure PyTorch hooks to `VLAEncDec3DWithActionRegressionModel` to capture:
      - Per-stage / per-block 3D coordinates, window assignments W_k, and LangWindowPool weights alpha_k
      - Exact BWSA action-to-point attention matrices (a_{t+0} .. a_{t+15} -> 3D points)
      - Gated Point Cross-Attention gate values tanh(g)
      - Point cloud centering vector `point_center` (via processor hook if provided)
    """

    def __init__(
        self,
        model,
        processor=None,
        capture_bwsa: bool = False,
        bwsa_stages: tuple[int, ...] = (0, 2, 3, 4),
    ):
        self.model = model
        self.processor = processor
        self.capture_bwsa = capture_bwsa
        self.bwsa_stages = set(bwsa_stages)
        self.handles: list[Any] = []
        self.records: dict[str, Any] = {}
        self._pre_cache: dict[tuple[int, int], dict[str, Any]] = {}
        self.reset()

    def reset(self) -> None:
        self.records = {
            "attn": {},         # (stage, block) -> dict
            "stages": {},       # stage -> summary dict (first block coord/offset/channels)
            "bwsa": {},         # (stage, block) -> np.ndarray (num_tokens, N_stage)
            "gates": {},        # (stage, ca_block) -> {"raw": float, "tanh": float}
            "point_center": None,
        }
        self._pre_cache.clear()

    def attach(self) -> "PointActVizHooks":
        import torch

        ptv3 = self.model.ptv3_model.ptv3_model

        for name, mod in ptv3.named_modules():
            m_attn = _ENC_ATTN_RE.search(name)
            if m_attn:
                stage, blk = int(m_attn.group(1)), int(m_attn.group(2))
                self.handles.append(
                    mod.register_forward_pre_hook(self._make_attn_pre_hook(stage, blk))
                )
                self.handles.append(
                    mod.register_forward_hook(self._make_attn_post_hook(stage, blk))
                )
                continue

            m_ca = _ENC_CA_RE.search(name)
            if m_ca:
                stage, blk = int(m_ca.group(1)), int(m_ca.group(2))
                if getattr(mod, "point_ca_gate", None) is not None:
                    g_val = float(mod.point_ca_gate.detach().float().item())
                    self.records["gates"][(stage, blk)] = {
                        "raw": g_val,
                        "tanh": math.tanh(g_val),
                    }

        return self

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "PointActVizHooks":
        return self.attach()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.detach()

    def _make_attn_pre_hook(self, stage: int, blk: int):
        import torch

        def pre_hook(mod, args):
            point = args[0]
            with torch.no_grad():
                pad, unpad, cu_seqlens = mod.get_padding_and_inverse(point)
                order = point.serialized_order[mod.order_index][pad]
                inv = point.serialized_inverse[mod.order_index]
                n_pts = int(point.coord.shape[0])
                patch_sizes = torch.diff(cu_seqlens).cpu().tolist()
                n_win = len(patch_sizes)

                # Primary window id for each original point p in [0, n_pts-1]
                win_ids = torch.div(inv, max(1, mod.patch_size), rounding_mode="trunc")
                win_ids = win_ids.clamp(0, max(0, n_win - 1))

                cache = {
                    "order": order.detach().cpu().numpy(),
                    "cu_seqlens": cu_seqlens.detach().cpu().numpy(),
                    "window_ids": win_ids.detach().cpu().numpy().astype(np.int32),
                    "num_windows": n_win,
                    "n_pts": n_pts,
                    "order_index": int(mod.order_index),
                    "patch_size": int(mod.patch_size),
                }

                # Optional exact BWSA action->point attention computation (no flash_attn mutation!)
                if self.capture_bwsa and stage in self.bwsa_stages:
                    H = mod.num_heads
                    C = mod.channels
                    head_dim = C // H
                    num_act = int(point.action_feat.shape[1])

                    qkv_pts = mod.qkv(point.feat)[order]  # (len(pad), 3*C)
                    qkv_act = mod.qkv(point.action_feat)  # (B, num_act, 3*C) -> B=1 here
                    act_0 = qkv_act[0].reshape(num_act, 3, H, head_dim)
                    q_act = act_0[:, 0].permute(1, 0, 2).float()  # (H, num_act, head_dim)
                    k_act = act_0[:, 1].permute(1, 0, 2).float()  # (H, num_act, head_dim)

                    per_win_attn = []
                    for w_idx in range(n_win):
                        s0, s1 = int(cu_seqlens[w_idx].item()), int(cu_seqlens[w_idx + 1].item())
                        L = s1 - s0
                        pts_w = qkv_pts[s0:s1].reshape(L, 3, H, head_dim)
                        k_pts = pts_w[:, 1].permute(1, 0, 2).float()  # (H, L, head_dim)
                        k_all = torch.cat([k_act, k_pts], dim=1)       # (H, num_act + L, head_dim)
                        logits = (q_act * mod.scale) @ k_all.transpose(-2, -1)  # (H, num_act, num_act+L)
                        probs = torch.softmax(logits, dim=-1)
                        # Action-to-point slice averaged over heads: (num_act, L)
                        a2p = probs[:, :, num_act:].mean(dim=0).cpu().numpy().astype(np.float32)
                        per_win_attn.append((order[s0:s1].detach().cpu().numpy(), a2p))
                    cache["bwsa_per_win"] = per_win_attn
                    cache["num_actions"] = num_act

                self._pre_cache[(stage, blk)] = cache

        return pre_hook

    def _make_attn_post_hook(self, stage: int, blk: int):
        def post_hook(mod, args, output):
            point = output
            cache = self._pre_cache.get((stage, blk), {})
            n_win = cache.get("num_windows", 1)
            n_pts = int(point.coord.shape[0])

            if getattr(mod, "lang_pool", None) is not None and mod.lang_pool.last_window_weights is not None:
                alpha = mod.lang_pool.last_window_weights.detach().float().cpu().numpy().reshape(-1)
            else:
                alpha = np.full(max(1, n_win), 1.0 / max(1, n_win), dtype=np.float32)

            # Map window weights alpha_k to every original point p in [0, n_pts-1]
            # Average across all windows containing point p (handles padding cleanly)
            order = cache.get("order")
            cu = cache.get("cu_seqlens")
            pt_w = np.zeros(n_pts, dtype=np.float32)
            pt_cnt = np.zeros(n_pts, dtype=np.float32)
            if order is not None and cu is not None:
                for w_idx in range(min(n_win, len(alpha))):
                    idx = order[cu[w_idx] : cu[w_idx + 1]]
                    np.add.at(pt_w, idx, float(alpha[w_idx]))
                    np.add.at(pt_cnt, idx, 1.0)
                pt_w = np.where(pt_cnt > 0, pt_w / np.maximum(pt_cnt, 1.0), 1.0 / max(1, n_win))
            else:
                pt_w[:] = 1.0 / max(1, n_win)

            coord_np = point.coord.detach().float().cpu().numpy()
            grid_np = point.grid_coord.detach().cpu().numpy() if hasattr(point, "grid_coord") else None

            rec = {
                "stage": stage,
                "block": blk,
                "channels": int(mod.channels),
                "n_pts": n_pts,
                "num_windows": int(len(alpha)),
                "order_index": cache.get("order_index", 0),
                "patch_size": cache.get("patch_size", int(mod.patch_size)),
                "alpha": alpha.astype(np.float32),
                "window_ids": cache.get("window_ids"),
                "point_weights": pt_w.astype(np.float32),
                "coord": coord_np,
                "grid_coord": grid_np,
                "metrics": compute_selectivity_metrics(alpha),
            }
            self.records["attn"][(stage, blk)] = rec
            if stage not in self.records["stages"]:
                self.records["stages"][stage] = {
                    "n_pts": n_pts,
                    "channels": int(mod.channels),
                    "num_windows": int(len(alpha)),
                    "coord": coord_np,
                    "window_ids": cache.get("window_ids"),
                }

            # Combine per-window BWSA attention weighted by alpha_k onto original points
            if "bwsa_per_win" in cache:
                num_act = cache["num_actions"]
                a2p_global = np.zeros((num_act, n_pts), dtype=np.float32)
                for w_idx, (idx_w, a2p_w) in enumerate(cache["bwsa_per_win"]):
                    w_scale = float(alpha[w_idx]) if w_idx < len(alpha) else (1.0 / max(1, n_win))
                    for a_i in range(num_act):
                        np.add.at(a2p_global[a_i], idx_w, w_scale * a2p_w[a_i])
                self.records["bwsa"][(stage, blk)] = a2p_global

        return post_hook


_PTV3_ORDER_TOKENS = {"z", "z-trans", "hilbert", "hilbert-trans"}


def patch_ptv3_hilbert_only(model) -> int:
    """Patch PTv3 serialization `order` to Hilbert-only while preserving exact length for `order_index`."""
    patched = 0
    for name, mod in model.named_modules():
        order = getattr(mod, "order", None)
        if not isinstance(order, (tuple, list)) or len(order) == 0:
            continue
        if not all(isinstance(o, str) and o in _PTV3_ORDER_TOKENS for o in order):
            continue
        old_order = tuple(order)
        new_order = tuple(("hilbert", "hilbert-trans")[i % 2] for i in range(len(old_order)))
        mod.order = new_order
        patched += 1
        print(f"[HILBERT-ONLY] Patched {name or mod.__class__.__name__}: {old_order} -> {new_order}", flush=True)
    if patched == 0:
        raise RuntimeError("No PTv3 module with a valid `order` attribute found to patch for Hilbert-only mode.")
    return patched


def load_pointact_model(ckpt_path: str | Path, device: str = "cuda", hilbert_only: bool = False):
    """Load VLAEncDec3DWithActionRegressionModel + VLAEncDec3DProcessor for eval visualization."""
    import torch
    from pointact.model.vla_pointact.modeling_vla_pointact import (
        VLAEncDec3DWithActionRegressionModel,
    )
    from pointact.model.vla_pointact.processing_vla_pointact import VLAEncDec3DProcessor

    ckpt_str = str(ckpt_path)
    model = VLAEncDec3DWithActionRegressionModel.from_pretrained(
        ckpt_str,
        device_map={"": device},
    ).eval()
    if hilbert_only:
        patch_ptv3_hilbert_only(model)
    processor = VLAEncDec3DProcessor.from_pretrained(ckpt_str)
    return model, processor


def build_state_rot6d(state_raw: np.ndarray) -> np.ndarray:
    """Convert raw LIBERO state (pos3, quat4_xyzw, gripper2) -> rot6d state (11,)."""
    from pointact.utils.rotation import convert_rotation

    s = np.asarray(state_raw, dtype=np.float32)
    if s.shape[-1] == 11:
        return s
    rot = convert_rotation(s[3:7], "quat", "rot6d", quat_order_src="xyzw")
    return np.concatenate([s[:3], rot, s[7:]]).astype(np.float32)


def run_instrumented_forward(
    model,
    processor,
    rgb_front: np.ndarray,
    state_raw: np.ndarray,
    task_text: str,
    *,
    points_front_hw3: np.ndarray | None = None,
    points_n6: np.ndarray | None = None,
    points_workspace: dict | None = None,
    seed: int = 0,
    capture_bwsa: bool = False,
    bwsa_stages: tuple[int, ...] = (0, 2, 3, 4),
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Run one deterministic instrumented eval forward pass through `processor.select_action`.

    Accepts either:
      - `points_front_hw3`: (256, 256, 3) world-frame point map (as from LIBERO simulator), OR
      - `points_n6`: (N, 6) world-frame xyz + rgb in [0, 1] (as from LMDB dataset).

    Returns:
      - pred_action_chunk: (16, 8) predicted actions (delta xyz, quat xyzw, gripper)
      - records: dict from `PointActVizHooks`
      - point_center: (3,) float32 world-frame centering offset (coord_world = coord + point_center)
    """
    import torch
    from PIL import Image

    ws = points_workspace or DEFAULT_WORKSPACE
    state = build_state_rot6d(state_raw)
    img_pil = Image.fromarray(np.asarray(rgb_front, dtype=np.uint8))

    batch: dict[str, Any] = {
        "observation.images.front_image": [img_pil],
        "observation.state": [state],
        "task": [task_text],
        "repo_id": [None],
    }
    if points_n6 is not None:
        batch["observation.points"] = [np.asarray(points_n6, dtype=np.float32)]
    elif points_front_hw3 is not None:
        batch["observation.points.front"] = [np.asarray(points_front_hw3, dtype=np.float32)]
    else:
        raise ValueError("Provide either `points_front_hw3` or `points_n6`.")

    # Deterministic voxel subsampling & PTv3 order shuffling (essential for counterfactuals!)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Intercept exact point_center from processor._prepare_robot_inputs
    captured_center: list[np.ndarray] = []
    orig_prep = processor._prepare_robot_inputs

    def wrapped_prep(*a, **kw):
        res = orig_prep(*a, **kw)
        captured_center.append(np.asarray(res[3][0], dtype=np.float32))
        return res

    processor._prepare_robot_inputs = wrapped_prep
    try:
        with PointActVizHooks(
            model, processor=processor, capture_bwsa=capture_bwsa, bwsa_stages=bwsa_stages
        ) as hooks:
            with torch.no_grad():
                ov_out = processor.select_action(
                    model,
                    batch,
                    pred_rot_type="rot6d",
                    points_workspace=ws,
                    remove_arm=False,
                )
            records = hooks.records
    finally:
        processor._prepare_robot_inputs = orig_prep

    point_center = captured_center[0] if captured_center else np.zeros(3, dtype=np.float32)
    records["point_center"] = point_center
    pred_chunk = np.asarray(ov_out.action[0], dtype=np.float32)
    return pred_chunk, records, point_center


def aggregate_stage_point_weights(
    records: dict[str, Any],
    stage: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], dict[str, float]]:
    """Aggregate LangWindowPool per-point weights across all blocks of `stage` (default stage 0).

    Stage 0 blocks use distinct space-filling curves (z, z-trans, hilbert), so averaging
    alpha_{window(p)} across blocks yields a sharper 3D spatial importance map.
    Returns (xyz_world, weights_per_point, alphas_list, summary_metrics).
    """
    center = np.asarray(records.get("point_center", np.zeros(3)), dtype=np.float32)
    blks = sorted(b for (s, b) in records["attn"].keys() if s == stage)
    if not blks:
        raise KeyError(f"Stage {stage} not found in hook records.")

    ref = records["attn"][(stage, blks[0])]
    xyz_world = ref["coord"] + center[None, :]
    w_stack = []
    alphas = []
    ent_list, max_list, ratio_list = [], [], []
    for b in blks:
        rec = records["attn"][(stage, b)]
        w_stack.append(rec["point_weights"])
        alphas.append(rec["alpha"])
        m = rec["metrics"]
        if not np.isnan(m["norm_entropy"]):
            ent_list.append(m["norm_entropy"])
        max_list.append(m["max_alpha"])
        ratio_list.append(m["ratio"])

    w_mean = np.mean(np.stack(w_stack, axis=0), axis=0).astype(np.float32)
    summary = {
        "K": int(ref["num_windows"]),
        "uniform": 1.0 / max(1, int(ref["num_windows"])),
        "max_alpha": float(np.mean(max_list)),
        "ratio": float(np.mean(ratio_list)),
        "norm_entropy": float(np.mean(ent_list)) if ent_list else float("nan"),
    }
    return xyz_world, w_mean, alphas, summary


def extract_bwsa_action_maps(
    records: dict[str, Any],
    stage: int = 0,
    use_robot_state: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (xyz_world, attn_a0, attn_a15) averaged across blocks of `stage`."""
    center = np.asarray(records.get("point_center", np.zeros(3)), dtype=np.float32)
    blks = sorted(b for (s, b) in records["bwsa"].keys() if s == stage)
    if not blks:
        raise KeyError(f"BWSA attention for stage {stage} not captured.")
    xyz_world = records["attn"][(stage, blks[0])]["coord"] + center[None, :]
    idx_first = 1 if use_robot_state else 0
    idx_last = idx_first + 15
    a0_list, a15_list = [], []
    for b in blks:
        mat = records["bwsa"][(stage, b)]
        a0_list.append(mat[min(idx_first, mat.shape[0] - 1)])
        a15_list.append(mat[min(idx_last, mat.shape[0] - 1)])
    return xyz_world, np.mean(a0_list, axis=0), np.mean(a15_list, axis=0)
