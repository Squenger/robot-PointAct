import numpy as np


class LiberoPerturber:
    """Injects reproducible physical perturbations into a LIBERO/MuJoCo episode."""

    def __init__(
        self,
        perturb_type: str = "none",
        shift_mag: float = 0.05,
        trigger_dist: float = 0.18,
        min_step: int = 20,
        fallback_step_range: tuple[int, int] = (35, 65),
        action_noise_std: float = 0.30,
        action_noise_duration: int = 6,
        point_occlusion_radius: float = 0.07,
        point_occlusion_spheres: int = 2,
    ):
        assert perturb_type in ["none", "object_shift", "action_noise", "combined", "point_occlusion"]
        self.perturb_type = perturb_type
        # 3D point-cloud occlusion (only used when perturb_type == "point_occlusion"; never touches the RGB image)
        self.point_occlusion_radius = point_occlusion_radius
        self.point_occlusion_spheres = point_occlusion_spheres
        self.episode_seed = 0
        self.occlusion_calls = 0
        self.shift_mag = shift_mag
        self.trigger_dist = trigger_dist
        self.min_step = min_step
        self.fallback_step_range = fallback_step_range
        self.action_noise_std = action_noise_std
        self.action_noise_duration = action_noise_duration

        self.rng = None
        self.shift_done = False
        self.fallback_shift_step = None
        self.noise_start_step = None
        self.noise_bias = None

    def reset(self, episode_seed: int):
        self.episode_seed = int(episode_seed)
        self.occlusion_calls = 0  # NB: does not consume self.rng -> other regimes are unchanged
        self.rng = np.random.default_rng(episode_seed)
        self.shift_done = False
        self.fallback_shift_step = int(
            self.rng.integers(self.fallback_step_range[0], self.fallback_step_range[1])
        )
        self.noise_start_step = int(self.rng.integers(25, 70))
        # Persistent directional drift on XYZ during the noise window
        direction = self.rng.normal(size=3)
        direction /= np.linalg.norm(direction) + 1e-8
        self.noise_bias = (direction * self.action_noise_std).astype(np.float32)

    def _find_target_free_joint(self, libero_env, eef_pos: np.ndarray):
        """Finds the movable object (free joint) closest to the robot end-effector."""
        model = libero_env.env.sim.model
        data = libero_env.env.sim.data

        best_joint = None
        best_dist = float("inf")
        for j_name in model.joint_names:
            j_id = model.joint_name2id(j_name)
            # MuJoCo mjJNT_FREE == 0 (movable 6-DoF objects on the table)
            if int(model.jnt_type[j_id]) != 0:
                continue
            qpos_adr = int(model.jnt_qposadr[j_id])
            obj_pos = data.qpos[qpos_adr : qpos_adr + 3]
            dist = float(np.linalg.norm(obj_pos - eef_pos))
            # Ignore objects already grasped inside the gripper (< 4.5 cm)
            if 0.045 < dist < best_dist:
                best_dist = dist
                best_joint = (j_name, j_id, qpos_adr, int(model.jnt_dofadr[j_id]))

        return best_joint, best_dist

    def _apply_object_shift(self, libero_env, eef_pos: np.ndarray):
        target, dist = self._find_target_free_joint(libero_env, eef_pos)
        if target is None:
            return None

        j_name, _, qpos_adr, qvel_adr = target
        sim = libero_env.env.sim

        # Random horizontal shift (XY plane) of exact magnitude shift_mag
        angle = float(self.rng.uniform(0, 2 * np.pi))
        dx = self.shift_mag * np.cos(angle)
        dy = self.shift_mag * np.sin(angle)

        new_x = np.clip(sim.data.qpos[qpos_adr] + dx, -0.35, 0.35)
        new_y = np.clip(sim.data.qpos[qpos_adr + 1] + dy, -0.35, 0.35)

        sim.data.qpos[qpos_adr] = new_x
        sim.data.qpos[qpos_adr + 1] = new_y
        # Zero linear & angular velocities so the object settles cleanly
        sim.data.qvel[qvel_adr : qvel_adr + 6] = 0.0
        sim.forward()

        self.shift_done = True
        return {"event": "object_shift", "joint": j_name, "dx": float(dx), "dy": float(dy), "dist": dist}

    def maybe_perturb(self, libero_env, t: int, obs: dict, action: np.ndarray):
        """
        Called right before libero_env.step(action).
        Returns (possibly_modified_action, event_dict_or_None).
        """
        if self.perturb_type in ("none", "point_occlusion"):  # point_occlusion acts on the point cloud only
            return action, None

        event = None
        eef_pos = obs["observation.state"][:3]

        # 1. Physical object shift in MuJoCo
        if self.perturb_type in ("object_shift", "combined") and not self.shift_done:
            if t >= self.min_step:
                _, dist = self._find_target_free_joint(libero_env, eef_pos)
                if dist <= self.trigger_dist or t >= self.fallback_shift_step:
                    event = self._apply_object_shift(libero_env, eef_pos)

        # 2. Action drift / slip perturbation
        mod_action = action.copy()
        if self.perturb_type in ("action_noise", "combined"):
            if self.noise_start_step <= t < self.noise_start_step + self.action_noise_duration:
                mod_action[:3] = np.clip(mod_action[:3] + self.noise_bias, -1.0, 1.0)
                if event is None:
                    event = {"event": "action_noise", "step": t}

        return mod_action, event

    # ------------------------------------------------------------------ 3D point-cloud occlusion
    @staticmethod
    def _voxel_keys(xyz: np.ndarray, voxel_size: float = 0.01) -> np.ndarray:
        """One int64 key per point = id of its voxel (cheap alternative to np.unique(axis=0))."""
        ijk = np.floor(np.nan_to_num(xyz, nan=0.0, posinf=0.0, neginf=0.0) / voxel_size).astype(np.int64) + 1024
        return (ijk[:, 0] * 4096 + ijk[:, 1]) * 4096 + ijk[:, 2]

    @staticmethod
    def _n_voxels(keys: np.ndarray) -> int:
        return int(len(np.unique(keys))) if len(keys) else 0

    @property
    def occludes_points(self) -> bool:
        return self.perturb_type == "point_occlusion"

    def occlude_points(
        self,
        points: dict,
        workspace: dict,
        table_height: float,
        ref_cam: str = "front",
        table_margin: float = 0.015,
        min_keep_abs: int = 512,
        min_keep_frac: float = 0.40,
    ):
        """Deterministically hide 1..`point_occlusion_spheres` 3D spheres in the per-camera xyz maps sent to the server.

        points: {cam: float array (..., 3)} world-frame xyz (never mutated; copies are returned). The RGB images are not
        involved at all. Occluded points are moved below the workspace floor, so the server's workspace filter drops them
        (same effect as a depth dropout) while shapes stay valid.
        - Sphere centers: points of `ref_cam` above the table (z > table_height + margin); radius = point_occlusion_radius.
        - Seeded by (episode_seed, call index): every model sees the same random draws for the same episode / replan call.
        - Guard: at least max(512, 0.4 * N_valid) in-workspace points of `ref_cam` always remain (a sphere that would
          violate it is cancelled).
        Returns (points_out, event_dict).
        """
        rng = np.random.default_rng([self.episode_seed, self.occlusion_calls])
        self.occlusion_calls += 1
        n_target = int(rng.integers(1, self.point_occlusion_spheres + 1))
        u_center = rng.random(max(1, self.point_occlusion_spheres))  # drawn up-front: stream independent of cloud content

        xyz = np.asarray(points[ref_cam], dtype=np.float32).reshape(-1, 3)
        with np.errstate(invalid="ignore"):
            valid = (
                np.isfinite(xyz).all(1)
                & (xyz[:, 0] > workspace["X_BBOX"][0]) & (xyz[:, 0] < workspace["X_BBOX"][1])
                & (xyz[:, 1] > workspace["Y_BBOX"][0]) & (xyz[:, 1] < workspace["Y_BBOX"][1])
                & (xyz[:, 2] > workspace["Z_BBOX"][0]) & (xyz[:, 2] < workspace["Z_BBOX"][1])
            )
            # Guard counted in 1 cm voxels (the server voxel-downsamples at 0.01 before the model): remaining point
            # count after the server's preprocessing is therefore >= max(512, 40%) of the initial one (front cam).
            vkeys = self._voxel_keys(xyz)
            n_valid = self._n_voxels(vkeys[valid])
            min_keep = min(n_valid, max(min_keep_abs, int(min_keep_frac * n_valid)))
            cand = np.flatnonzero(valid & (xyz[:, 2] > table_height + table_margin))
            alive, centers = valid.copy(), []
            if len(cand) > 0 and n_valid > min_keep:
                for k in range(n_target):
                    c = xyz[cand[min(int(u_center[k] * len(cand)), len(cand) - 1)]]
                    new_alive = alive & ~(np.linalg.norm(xyz - c[None, :], axis=1) < self.point_occlusion_radius)
                    if self._n_voxels(vkeys[new_alive]) < min_keep:  # guard: cancel this sphere
                        continue
                    alive = new_alive
                    centers.append(c)

        event = {"event": "point_occlusion", "spheres": len(centers), "n_valid": n_valid,
                 "removed": n_valid - self._n_voxels(vkeys[alive]) if centers else 0}
        if not centers:
            return dict(points), event

        z_out = float(workspace["Z_BBOX"][0]) - 1.0
        out = {}
        for cam, arr in points.items():
            a = np.array(arr, dtype=np.float32, copy=True)
            flat = a.reshape(-1, 3)
            with np.errstate(invalid="ignore"):
                hit = np.zeros(len(flat), dtype=bool)
                for c in centers:
                    hit |= np.linalg.norm(flat - c[None, :], axis=1) < self.point_occlusion_radius
            flat[hit, 2] = z_out
            out[cam] = a
        return out, event


PerturbationManager = LiberoPerturber
