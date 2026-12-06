# PointACT: Reproduction & Extensions on LIBERO-Spatial

<p align="center">
  <a href="https://squenger.github.io/posters/pointact/index.html">
    <img src="https://img.shields.io/badge/Interactive_Poster-HTML-0E5A6A?style=for-the-badge" alt="Interactive HTML Poster">
  </a>
</p>

Code for my Master MVA Robotics project at ENS Paris-Saclay, reproducing and extending **PointACT** (*Chen et al., RSS 2026*) on LIBERO-Spatial.

---

## How PointACT works

2D VLAs struggle with depth and viewpoint changes, while feeding 3D point clouds straight into a pretrained VLM breaks its 2D representations (`EO1` drops from 73.2% to 18.6% on RLBench). PointACT keeps a frozen `Qwen2.5-VL-3B` for RGB and language, and offloads 3D geometry to a separate ~300M-parameter Action Expert built on PTv3 (pretrained with Concerto).

The Action Expert downsamples a 4096-point cloud across 5 spatial scales (1 cm voxels down to ~16 super-points) and outputs 16-step action chunks, executed 8 steps at a time open-loop on LIBERO. Inside each block, Bottleneck Window Self-Attention (BWSA) copies the action tokens into `K` disjoint 3D windows in `O(N)` time and averages the outputs uniformly (`1/K`).

<p align="center">
  <img src="assets/readme/fig6_ptv3_window_pyramid.png" alt="PTv3 5-stage multi-scale 3D window pyramid" width="88%">
</p>

After reproducing the baseline on a single L4 GPU and running it under MuJoCo perturbations, three issues stood out. Open-loop `k=8` execution cannot recover when an object shifts mid-approach or a grasp misses. Uniform `1/K` window averaging gives background clutter the same weight as the target object. Finally, the 3D point stream never sees VLM features directly and is sensitive to partial-view 3D occlusions.

---

## Extensions

The diagram below puts original PointACT (`1–5`) alongside my three modifications (`★M1`, `★M2`, `★M3`). Full equations and layer dimensions are on the [poster](https://squenger.github.io/posters/pointact/index.html).

<p align="center">
  <img src="assets/readme/arch_blueprint.svg" alt="PointACT architecture with extensions M1, M2, and M3" width="520">
</p>

### Phase 1: Test-time recovery

Before changing the model, I built a custom MuJoCo perturbation suite on LIBERO-Spatial (10 tasks, seed 7, `H=16` / `k=8`): a 3.5 cm mid-approach object shift, Gaussian action noise (`σ = 0.85` over 6 consecutive steps), and a combined regime (3.5 cm shift + `σ = 0.60` noise).

I first tried a test-time fix: an adaptive horizon monitor that drops `k=8` down to 3 or 1 on 3D depth spikes, arm stalls, or gripper switches, paired with an empty-grasp backtrack routine (reopen, retract to a pre-grasp pose, re-query). It helped on Object Shift (**70.0%** vs. 67.4% baseline, with ~6× fewer policy calls than `k=1`), but noisy triggers caused false-positive backtracks under Action Noise (80.0%) and Combined (54.0%), pulling the mean down to **73.5%**. That pushed me toward learned 3D–language grounding instead.

### Architectural changes (`★M1` to `★M3`)

- **★M1 (Window Language Pooling).** Replaces the uniform `(1/K) Σ X̂_{k,a}` mean across 3D windows with language-conditioned softmax weights `α_k` computed from pooled VLM features (stages S0–S3; S4 has `K=1`). Attention locks onto the target object instead of background clutter and adapts across instructions and episode phases.
- **★M2 (Gated 3D Grounding).** Adds zero-initialized gated cross-attention `Z_p + tanh(g) · CrossAttn(Q=Z_p, K,V=Z_vlm)` (`g = 0` at init) on the 14 deep object-level blocks (12 in S3, 2 in S4), skipping fine 1–4 cm geometry in S0–S2.
- **★M3 (Semantic Point-Dropout).** Train-only 3D occlusion (`p = 0.40`, 2D RGB intact, 0 ms at test time) mixing object-centric spherical dropouts (`r ∈ [4, 10] cm`), xyz jitter (`σ ∈ [2, 6] mm`), and local point drops so the policy leans on the VLM when 3D points are missing.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/readme/fig2_uniform_vs_langpool.png" alt="Uniform vs language-guided window weighting">
      <br>
      <sub><b>Window weighting (Stage 0):</b> learned <code>α_k</code> vs. uniform <code>1/K</code> baseline.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/readme/fig3_spatial_focus_t0_vs_t4.png" alt="Spatial attention across tasks T0 vs T4">
      <br>
      <sub><b>Cross-task shift:</b> 3D weights move from the table bowl (T0) to the drawer bowl (T4).</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/readme/fig4_temporal_evolution_t0.png" alt="Temporal attention evolution on Task 0" width="85%">
  <br>
  <sub><b>Temporal evolution (Task 0):</b> 3D attention tracks Approach → Pre-Grasp → Grasp &amp; Lift → Place.</sub>
</p>

---

## Results on LIBERO-Spatial

| Model / Strategy (LIBERO-Spatial) | Nominal | Obj. Shift | Act. Noise | Combined | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline PointACT (reprod., 1× L4) | 93.6 | 67.4 | 81.6 | 65.8 | 77.1 |
| Phase 1: Adaptive + Backtrack* (test-time) | 90.0 | 70.0 | 80.0 | 54.0 | 73.5 |
| `★M1+M2` (Active Gates, 1-ep. warm-up + diff. LR) | 96.8 | 74.0 | 86.3 | 66.3 | 80.9 |
| **★ Final Model (`★M1+M2`, LangPool-dominant, uniform LR)** | **98.4** | **76.0** | **87.8** | **72.2** | **83.6** |

<sub>Seed 7, <code>k=8</code> open-loop (<code>H=16</code>); 500 ep./regime for Baseline &amp; Final Model, 300–500 for Active Gates, *100 ep./regime for Phase 1. Inference stays around ~6.7 Hz.</sub>

<p align="center">
  <img src="assets/readme/fig1_libero_robustness.svg" alt="LIBERO-Spatial robustness benchmark" width="82%">
</p>

The final model gains **+6.5 pts** on average over the reproduced baseline (`77.1% → 83.6%`), beats the paper's 97.4% nominal score (`98.4%`), and improves every perturbation regime (`+8.6` Object Shift, `+6.2` Action Noise, `+6.4` Combined).

One training detail worth noting on `★M2`: with a uniform learning rate, the gates stay almost closed (`|tanh(g)| ≈ 9.4×10⁻⁵`) and `★M1` does almost all the work. Running a 1-epoch frozen-backbone warm-up with a differential learning rate opens all 14 gates by ~100× (mean `8.3×10⁻³`, max `2.4×10⁻²`), reaching `80.9%` mean. The full training protocol and `★M3` ablation are on the [poster](https://squenger.github.io/posters/pointact/index.html).

---

## Repository layout

- [INSTALLATION.md](INSTALLATION.md): environment setup (`pointact` policy env + simulator env, server-client evaluation).
- [experiments/2_libero](experiments/2_libero/README.md) and [experiments/10_rlbench](experiments/10_rlbench/README.md): training and eval scripts, including the LIBERO perturbation suite and `★M1`/`★M2`/`★M3` runs.
- [pointact/model/vla_pointact](pointact/model/vla_pointact): `LangWindowPool` and `Gated PointCA`; [pointact/data/transforms/pointcloud.py](pointact/data/transforms/pointcloud.py) implements `Point-Dropout`, and [pointact/robot_envs/libero_utils/perturbations.py](pointact/robot_envs/libero_utils/perturbations.py) defines the MuJoCo perturbations.
- [visualisation/README.md](visualisation/README.md): PyTorch hook scripts used for the attention heatmaps, gate plots, and rollout videos.

---

## Original Paper & Credits

This repository is based on the official implementation of **PointACT** by **Shizhe Chen, Paul Pacaud, and Cordelia Schmid** (Inria, ENS, CNRS, PSL):

- **Paper:** [PointACT: Vision-Language-Action Models with Multi-Scale Point-Action Interaction (arXiv:2605.21414)](https://arxiv.org/abs/2605.21414)
- **Project Page:** [cshizhe.github.io/projects/pointact.html](https://cshizhe.github.io/projects/pointact.html)
- **Original Repository:** [github.com/cshizhe/robot-PointAct](https://github.com/cshizhe/robot-PointAct)
- **Models & Datasets:** [huggingface.co/cshizhe](https://huggingface.co/cshizhe)

```bibtex
@InProceedings{Chen_2026_PointACT,
    author    = {Chen, Shizhe and Pacaud, Paul and Schmid, Cordelia},
    title     = {PointACT: Vision-Language-Action Models with Multi-Scale Point-Action Interaction},
    booktitle = {Robotics: Science and Systems (RSS)},
    year      = {2026}
}
```
