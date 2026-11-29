# Copyright 2025 EO-Robotics Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import re

import torch
import torch.nn as nn
from transformers import Trainer
from transformers.trainer import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    is_sagemaker_mp_enabled,
    logger,
)
from transformers.trainer_pt_utils import nested_gather

from pointact.model.vla_pointact.modeling_vla_pointact import is_new_module_param

_ENC_STAGE_RE = re.compile(r"enc\.enc(\d+)\.")


class MetaLossesTrainerState(TrainerCallback):
    def __init__(self, meta_losses: list[str]):
        self.meta_losses = meta_losses

    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        control.meta_losses = {k: torch.tensor(0.0, device=args.device) for k in self.meta_losses}
        control.meta_losses_last_logged_step = state.global_step
        return control


class PointActInternalsCallback(TrainerCallback):
    """Collects live Step 1 / Step 1 v2 internals (gates tanh(g), per-stage LangWindowPool
    normalized entropy & peak concentration ratio, and logit_scale) for TensorBoard logging."""

    @staticmethod
    @torch.no_grad()
    def collect_metrics(model: nn.Module) -> dict[str, float]:
        unwrapped = getattr(model, "module", model)
        metrics: dict[str, float] = {}

        gate_abs_vals: list[float] = []
        stage_ent: dict[int, list[float]] = {s: [] for s in range(5)}
        stage_ratio: dict[int, list[float]] = {s: [] for s in range(5)}
        logit_scales: list[float] = []

        for name, mod in unwrapped.named_modules():
            gate = getattr(mod, "point_ca_gate", None)
            if gate is not None:
                gate_abs_vals.append(float(torch.tanh(gate.detach().float()).abs().mean().item()))

            lp = getattr(mod, "lang_pool", None)
            if lp is not None:
                if getattr(lp, "logit_scale", None) is not None:
                    sc = float(lp.logit_scale.detach().float().clamp(math.log(1.0), math.log(4.0)).exp().item())
                    logit_scales.append(sc)
                alpha = getattr(lp, "last_window_weights", None)
                cnt = getattr(lp, "last_window_counts", None)
                m_st = _ENC_STAGE_RE.search(name)
                if alpha is not None and m_st is not None:
                    s = int(m_st.group(1))
                    a_cpu = alpha.detach().float().cpu()
                    counts = cnt.detach().long().cpu().tolist() if cnt is not None else [a_cpu.numel()]
                    pos = 0
                    for k in counts:
                        if k > 1 and pos + k <= a_cpu.numel():
                            seg = a_cpu[pos : pos + k]
                            ent = float(-(seg * seg.clamp_min(1e-12).log()).sum().item())
                            stage_ent[s].append(ent / math.log(k))
                            stage_ratio[s].append(float(seg.max().item()) * k)
                        pos += k

        if gate_abs_vals:
            metrics["internals/gate_mean_abs_tanh"] = float(sum(gate_abs_vals) / len(gate_abs_vals))
            metrics["internals/gate_max_abs_tanh"] = float(max(gate_abs_vals))

        for s in (0, 1, 2, 3):
            if stage_ent[s]:
                metrics[f"internals/langpool_s{s}_norm_entropy"] = float(sum(stage_ent[s]) / len(stage_ent[s]))
        for s in (0, 3):
            if stage_ratio[s]:
                metrics[f"internals/langpool_s{s}_max_alpha_ratio"] = float(sum(stage_ratio[s]) / len(stage_ratio[s]))

        if logit_scales:
            metrics["internals/langpool_mean_logit_scale"] = float(sum(logit_scales) / len(logit_scales))

        return metrics


class VLATrainer(Trainer):
    """Trainer with meta-loss logging, live PointACT internals logging, and module-specific LRs/WD."""

    meta_losses: tuple[str, ...] = ("text_loss", "action_loss")
    special_lr_parameter_patterns = (
        ("vision_lr", "visual", lambda name: "visual" in name and "merger" not in name),
        ("merger_lr", "merger", lambda name: "visual" in name and "merger" in name),
        ("llm_lr", "language_model", lambda name: "language_model" in name),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback(MetaLossesTrainerState(list(self.meta_losses)))
        self._internals_cb = PointActInternalsCallback()
        self.add_callback(self._internals_cb)

    def _has_special_lrs(self):
        return (
            any(getattr(self.args, arg_name, None) is not None for arg_name, _, _ in self.special_lr_parameter_patterns)
            or getattr(self.args, "new_modules_lr", None) is not None
        )

    def _special_lr_parameter_names(self, opt_model):
        parameter_names = [name for name, _ in opt_model.named_parameters()]
        special_lr_parameter_names = {}

        for arg_name, label, matcher in self.special_lr_parameter_patterns:
            lr = getattr(self.args, arg_name, None)
            if lr is None:
                continue

            matched_names = [name for name in parameter_names if matcher(name)]
            special_lr_parameter_names[arg_name] = matched_names
            log_fn = logger.info if matched_names else logger.warning
            log_fn(f"{arg_name}={lr} matched {len(matched_names)} {label} parameters")

        return special_lr_parameter_names

    def create_optimizer(self):
        if is_sagemaker_mp_enabled() or not self._has_special_lrs():
            return super().create_optimizer()

        opt_model = self.model
        if self.optimizer is None:
            decay_parameters = set(self.get_decay_parameter_names(opt_model))
            special_lr_parameter_names = self._special_lr_parameter_names(opt_model)
            special_lr_parameters = {
                name for names in special_lr_parameter_names.values() for name in names
            }

            new_mod_lr = getattr(self.args, "new_modules_lr", None)
            new_mod_wd = float(getattr(self.args, "new_modules_weight_decay", 0.0))
            new_mod_names = (
                {n for n, p in opt_model.named_parameters() if is_new_module_param(n) and p.requires_grad}
                if new_mod_lr is not None
                else set()
            )
            excluded = special_lr_parameters | new_mod_names

            labeled_groups: list[tuple[str, dict]] = [
                (
                    "backbone_decay",
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if n in decay_parameters and n not in excluded and p.requires_grad
                        ],
                        "weight_decay": self.args.weight_decay,
                    },
                ),
                (
                    "backbone_no_decay",
                    {
                        "params": [
                            p
                            for n, p in opt_model.named_parameters()
                            if n not in decay_parameters and n not in excluded and p.requires_grad
                        ],
                        "weight_decay": 0.0,
                    },
                ),
            ]

            for arg_name, label, _ in self.special_lr_parameter_patterns:
                lr = getattr(self.args, arg_name, None)
                parameter_names = set(special_lr_parameter_names.get(arg_name, [])) - new_mod_names
                if lr is None or not parameter_names:
                    continue

                labeled_groups.extend(
                    [
                        (
                            f"{label}_decay",
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if n in decay_parameters and n in parameter_names and p.requires_grad
                                ],
                                "weight_decay": self.args.weight_decay,
                                "lr": lr,
                            },
                        ),
                        (
                            f"{label}_no_decay",
                            {
                                "params": [
                                    p
                                    for n, p in opt_model.named_parameters()
                                    if n not in decay_parameters and n in parameter_names and p.requires_grad
                                ],
                                "weight_decay": 0.0,
                                "lr": lr,
                            },
                        ),
                    ]
                )

            if new_mod_names:
                labeled_groups.append(
                    (
                        "new_modules",
                        {
                            "params": [
                                p
                                for n, p in opt_model.named_parameters()
                                if n in new_mod_names and p.requires_grad
                            ],
                            "weight_decay": new_mod_wd,
                            "lr": float(new_mod_lr),
                        },
                    )
                )

            # Drop empty groups (important in Phase 1 where backbone is frozen)
            non_empty = [(lbl, g) for lbl, g in labeled_groups if len(g["params"]) > 0]
            optimizer_grouped_parameters = [g for _, g in non_empty]

            if self.optimizer_cls_and_kwargs is not None:
                optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
            else:
                optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

            for (lbl, _), pg in zip(non_empty, self.optimizer.param_groups):
                n_el = sum(p.numel() for p in pg["params"])
                logger.info(
                    f"[optimizer] group={lbl:<18s} | tensors={len(pg['params']):>4d} | "
                    f"params={n_el:>10,d} | lr={pg['lr']:.2e} | wd={pg['weight_decay']}"
                )

            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped / 2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped / 2**20}M params")

        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if hasattr(self.control, "meta_losses") and model.training:
            loss, outputs = super().compute_loss(
                model,
                inputs,
                return_outputs=True,
                num_items_in_batch=num_items_in_batch,
            )

            if not isinstance(outputs, dict):
                raise ValueError(
                    "The model output should be a dictionary or ModelOutput and not a tuple or list."
                )

            for k, v in outputs.items():
                if k in self.control.meta_losses and v is not None:
                    self.control.meta_losses[k] += v.detach().mean() / self.args.gradient_accumulation_steps

            return (loss, outputs) if return_outputs else loss

        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )

    def log(self, logs: dict[str, float], *args, **kwargs):
        if hasattr(self.control, "meta_losses") and "loss" in logs:
            step_delta = self.state.global_step - self.control.meta_losses_last_logged_step
            if step_delta > 0:
                for k, v in self.control.meta_losses.items():
                    gathered_loss = nested_gather(v, self.args.parallel_mode).mean().item()
                    logs[k] = round(gathered_loss / step_delta, 4)
                    v.zero_()
                self.control.meta_losses_last_logged_step = self.state.global_step

        if hasattr(self, "_internals_cb") and "loss" in logs:
            logs.update(self._internals_cb.collect_metrics(self.model))

        return super().log(logs, *args, **kwargs)
