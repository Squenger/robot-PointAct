import numpy as np
import torch
from scipy.spatial.transform import Rotation


def augment_point_cloud_color(
    c,
    brightness=0.2,
    contrast=0.2,
    saturation=0.2,
    jitter_std=0.02,
    gamma=0.0,
    auto_contrast=False,
):
    """Apply simple color agumentation to point cloud RGB values.
    Args:
        c: np.ndarray (N, 3) RGB in [0, 1] or [0, 255]
    Returns:
        augmented color (same shape)
    """

    # normalize if color is 0-255
    if c.max() > 1.0:
        c = c / 255.0

    if brightness > 0:
        scale = 1 + (np.random.rand() * 2 - 1) * brightness
        c *= scale

    if contrast > 0:
        mean = c.mean(axis=0, keepdims=True)
        scale = 1 + (np.random.rand() * 2 - 1) * contrast
        c = (c - mean) * scale + mean

    if saturation > 0:
        gray = np.dot(c, np.array([0.299, 0.587, 0.114]))
        gray = gray[:, None]
        scale = 1 + (np.random.rand() * 2 - 1) * saturation
        c = (c - gray) * scale + gray

    if jitter_std > 0:
        c += np.random.normal(0, jitter_std, size=c.shape)

    if gamma > 0:
        g = 1 + (np.random.rand() * 2 - 1) * gamma
        c = np.power(np.clip(c, 0, 1), g)

    if auto_contrast:
        lo = c.min(axis=0, keepdims=True)
        hi = c.max(axis=0, keepdims=True)
        c = (c - lo) / (hi - lo + 1e-6)

    return np.clip(c, 0, 1)


def random_rotate_point_around_z(pc, angle=None):
    """
    Args:
        pc: np.array or torch.Tensor with shape (..., 3)
        angle: float in radians
    """
    if angle is None:
        angle = np.random.uniform() * 2 * np.pi
    cosval, sinval = np.cos(angle), np.sin(angle)
    rot = np.array([[cosval, -sinval, 0], [sinval, cosval, 0], [0, 0, 1]]).astype(np.float32)

    if isinstance(pc, torch.Tensor):
        rotated = np.dot(pc.numpy(), np.transpose(rot))
        return torch.from_numpy(rotated)
    return np.dot(pc, np.transpose(rot))


def random_rotate_quat_around_z(quat, angle):
    is_tensor = isinstance(quat, torch.Tensor)
    if is_tensor:
        quat = quat.numpy()
    quat = Rotation.from_quat(quat, scalar_first=False) # xyzw
    aug = Rotation.from_euler("z", angle, degrees=False)
    new_quat = (aug * quat).as_quat(scalar_first=False)
    if is_tensor:
        return torch.from_numpy(new_quat).float()
    return new_quat

def random_rotate_delta_quat_around_z(delta_quat, angle):
    is_tensor = isinstance(delta_quat, torch.Tensor)
    if is_tensor:
        delta_quat = delta_quat.numpy()
    delta_quat = Rotation.from_quat(delta_quat, scalar_first=False) # xyzw
    aug = Rotation.from_euler("z", angle, degrees=False)
    new_quat = (aug * delta_quat * aug.inv()).as_quat(scalar_first=False)
    if is_tensor:
        return torch.from_numpy(new_quat).float()
    return new_quat


# ---------------------------------------------------------------------------
# Step 2: Semantic Point-Dropout (train-time 3D-only augmentation)
# ---------------------------------------------------------------------------
from dataclasses import dataclass, asdict  # noqa: E402


@dataclass
class SemanticPointDropoutConfig:
    prob: float = 0.40                 # probability that the augmentation triggers on a sample
    radius_min: float = 0.04           # sphere radius range (meters)
    radius_max: float = 0.10
    num_spheres: int = 2               # mode A: 1..num_spheres spheres
    jitter_std: float = 0.006          # mode B: xyz noise std drawn in [jitter_std_min, jitter_std]
    jitter_std_min: float = 0.002
    mode_a_prob: float = 0.70          # P(mode A | triggered); mode B otherwise
    table_quantile: float = 0.15       # low quantile of z used as table-plane height
    table_margin: float = 0.015        # "above table" means z > z_table + margin
    object_bias: float = 0.80          # P(sphere center sampled among above-table points)
    ee_active_radius: float = 0.15     # "active zone" around the end effector (meters)
    ee_bias: float = 0.50              # P(restrict centers to the EE active zone, if non-empty)
    local_drop_min: float = 0.25       # mode B: fraction of zone points removed in [min, max]
    local_drop_max: float = 0.45
    min_keep_abs: int = 512            # never keep fewer than max(min_keep_abs, min_keep_frac * N_init) points
    min_keep_frac: float = 0.40

    @classmethod
    def from_dict(cls, d: dict | None) -> "SemanticPointDropoutConfig":
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_table_height(z: np.ndarray, quantile: float = 0.15) -> float:
    return float(np.quantile(z, quantile))


def _pick_center(xyz, above, ee_pos, cfg: SemanticPointDropoutConfig, rng) -> np.ndarray:
    """Pick a sphere center among the points, biased toward manipulated objects / the gripper zone."""
    n = len(xyz)
    pool = np.arange(n)
    if above.any() and rng.rand() < cfg.object_bias:
        pool = np.flatnonzero(above)
        if ee_pos is not None and rng.rand() < cfg.ee_bias:
            near = np.linalg.norm(xyz[pool] - ee_pos[None, :], axis=1) < cfg.ee_active_radius
            if near.any():
                pool = pool[near]
    return xyz[pool[rng.randint(len(pool))]]


def semantic_point_dropout(
    point_cloud: np.ndarray,
    cfg: SemanticPointDropoutConfig,
    ee_pos: np.ndarray | None = None,
    rng=np.random,
):
    """Object-biased 3D dropout / sensor-noise augmentation on an (N, 6) [xyz, rgb] cloud.

    Must be called while xyz is still in the same frame as `ee_pos` (before centering).
    RGB channels and 2D images are never touched. Returns (point_cloud, info).
    Guarantees: output has >= min_keep points, is finite, keeps dtype/column layout.
    """
    n_init = len(point_cloud)
    min_keep = min(n_init, max(cfg.min_keep_abs, int(cfg.min_keep_frac * n_init)))
    info = {"applied": False, "mode": None, "n_init": n_init, "n_final": n_init, "n_spheres": 0}

    if n_init <= min_keep or rng.rand() >= cfg.prob:
        return point_cloud, info

    xyz = point_cloud[:, :3]
    z_table = estimate_table_height(xyz[:, 2], cfg.table_quantile)
    above = xyz[:, 2] > z_table + cfg.table_margin
    ee = None if ee_pos is None else np.asarray(ee_pos, dtype=np.float32)[:3]
    keep = np.ones(n_init, dtype=bool)

    if rng.rand() < cfg.mode_a_prob:
        # ---- Mode A: spatial object-biased patch dropout --------------------------------------
        info["mode"] = "A"
        for _ in range(rng.randint(1, cfg.num_spheres + 1)):
            radius = rng.uniform(cfg.radius_min, cfg.radius_max)
            center = _pick_center(xyz, above, ee, cfg, rng)
            new_keep = keep & (np.linalg.norm(xyz - center[None, :], axis=1) >= radius)
            if new_keep.sum() < min_keep:      # guard: cancel this sphere
                continue
            keep = new_keep
            info["n_spheres"] += 1
        out = point_cloud[keep] if info["n_spheres"] > 0 else point_cloud
    else:
        # ---- Mode B: sensor jitter + local dropout above the table ----------------------------
        info["mode"] = "B"
        std = rng.uniform(min(cfg.jitter_std_min, cfg.jitter_std), cfg.jitter_std)
        out = point_cloud.copy()
        out[:, :3] += rng.normal(0.0, std, size=(n_init, 3)).astype(point_cloud.dtype)

        zone_center = _pick_center(xyz, above, ee, cfg, rng)
        zone_radius = rng.uniform(cfg.radius_max, 2.0 * cfg.radius_max)
        in_zone = above & (np.linalg.norm(xyz - zone_center[None, :], axis=1) < zone_radius)
        drop = in_zone & (rng.rand(n_init) < rng.uniform(cfg.local_drop_min, cfg.local_drop_max))
        if (~drop).sum() >= min_keep:           # guard: otherwise keep jitter only
            out = out[~drop]

    if not np.isfinite(out).all() or len(out) < min_keep:   # last-resort restore
        return point_cloud, {**info, "mode": None}
    info.update(applied=True, n_final=len(out))
    return out, info
