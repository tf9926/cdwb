"""Drop-in HuggingFace `Trainer` and TRL `SFTTrainer` integration for CDWB.

Supports two zero-boilerplate integration styles:

1. **Wrapper function** (existing `Trainer` / `SFTTrainer` instance)::

    from cdwb import CDWBConfig
    from cdwb.integrations.hf_trainer import wrap_hf_trainer

    trainer = SFTTrainer(model=model, args=args, train_dataset=dataset)
    wrap_hf_trainer(trainer, CDWBConfig(budget_ratio=0.15))
    trainer.train()

2. **Mixin class** (subclassing `Trainer` or `SFTTrainer`)::

    from cdwb import CDWBConfig
    from cdwb.integrations.hf_trainer import CDWBTrainerMixin

    class CDWBSFTTrainer(CDWBTrainerMixin, SFTTrainer):
        pass

    trainer = CDWBSFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        cdwb_config=CDWBConfig(budget_ratio=0.15),
    )

Both paths automatically extract supervised tokens from `labels != -100` (with exact HuggingFace
causal shift alignment), gracefully fall back to dense on short or high-supervision batches,
log active-token ratio `rho` and peak VRAM, and preserve the wrapped model's checkpoint format on `save_model`.
"""

from __future__ import annotations

import copy
import weakref
from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from cdwb.api import (
    CDWBConfig,
    CDWBRuntimeStats,
    disable_cdwb,
    enable_cdwb,
    get_cdwb_stats,
    is_cdwb_enabled,
)

__all__ = [
    "CDWBTrainerMixin",
    "get_trainer_cdwb_metrics",
    "unwrap_hf_trainer",
    "wrap_hf_trainer",
]


def _build_log_payload(stats: CDWBRuntimeStats) -> dict[str, float]:
    last = stats.last_step
    if last is None:
        return {}
    return {
        "cdwb/active_ratio": float(last.active_ratio),
        "cdwb/supervision_ratio": float(last.supervision_ratio),
        "cdwb/used_cdwb": 1.0 if last.used_cdwb else 0.0,
        "cdwb/fallback_rate": float(stats.fallback_rate),
        "cdwb/peak_vram_gb": float(last.peak_vram_gb) if last.peak_vram_gb is not None else 0.0,
    }


def _extract_loss_from_outputs(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "loss" not in outputs or outputs["loss"] is None:
            raise ValueError(
                "Model outputs dict does not contain a 'loss' entry; ensure `labels` are in `inputs`."
            )
        return outputs["loss"]
    if hasattr(outputs, "loss") and outputs.loss is not None:
        return outputs.loss
    if isinstance(outputs, tuple) and len(outputs) > 0 and isinstance(outputs[0], torch.Tensor):
        return outputs[0]
    raise ValueError(f"Could not extract scalar loss from model outputs of type {type(outputs).__name__}.")


def _safe_trainer_log(trainer: Any, payload: dict[str, float]) -> None:
    log_fn = getattr(trainer, "log", None)
    if not callable(log_fn) or not payload:
        return
    try:
        log_fn(payload)
    except Exception:
        # Some minimal Trainer subclasses only initialize logging callbacks inside `.train()`.
        pass


def _run_cdwb_compute_loss(
    trainer: Any,
    model: nn.Module,
    inputs: dict[str, Any],
    *,
    config: CDWBConfig,
    return_outputs: bool = False,
    num_items_in_batch: Optional[Any] = None,
    log_every: int = 1,
    step_box: list[int],
    metrics_history: list[dict[str, float]],
) -> Any:
    if not is_cdwb_enabled(model):
        enable_cdwb(model, config)

    fwd_inputs = dict(inputs)
    if num_items_in_batch is not None and "num_items_in_batch" not in fwd_inputs:
        fwd_inputs["num_items_in_batch"] = num_items_in_batch
    if return_outputs and torch.is_grad_enabled():
        fwd_inputs.setdefault("return_full_logits", True)

    outputs = model(**fwd_inputs)
    loss = _extract_loss_from_outputs(outputs)

    stats = get_cdwb_stats(model)
    if stats is not None and stats.last_step is not None:
        step_box[0] += 1
        payload = _build_log_payload(stats)
        if payload:
            metrics_history.append(payload)
            if step_box[0] % max(1, int(log_every)) == 0:
                _safe_trainer_log(trainer, payload)

    return (loss, outputs) if return_outputs else loss


class CDWBTrainerMixin:
    """Mixin for HuggingFace `Trainer` and TRL `SFTTrainer`.

    Place `CDWBTrainerMixin` BEFORE `Trainer` / `SFTTrainer` in the MRO::

        class CDWBSFTTrainer(CDWBTrainerMixin, SFTTrainer):
            pass
    """

    cdwb_config: CDWBConfig
    cdwb_log_every: int
    cdwb_metrics_history: list[dict[str, float]]
    _cdwb_step_box: list[int]

    def __init__(
        self,
        *args: Any,
        cdwb_config: Optional[CDWBConfig] = None,
        cdwb_log_every: int = 1,
        **kwargs: Any,
    ) -> None:
        self.cdwb_config = copy.copy(cdwb_config) if cdwb_config is not None else CDWBConfig()
        self.cdwb_log_every = max(1, int(cdwb_log_every))
        self.cdwb_metrics_history = []
        self._cdwb_step_box = [0]
        super().__init__(*args, **kwargs)  # type: ignore[call-arg]
        model = getattr(self, "model", None)
        if isinstance(model, nn.Module) and not is_cdwb_enabled(model):
            enable_cdwb(model, self.cdwb_config)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[Any] = None,
    ) -> Any:
        return _run_cdwb_compute_loss(
            self,
            model,
            inputs,
            config=self.cdwb_config,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
            log_every=self.cdwb_log_every,
            step_box=self._cdwb_step_box,
            metrics_history=self.cdwb_metrics_history,
        )

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False) -> Any:
        model = getattr(self, "model", None)
        was_enabled = isinstance(model, nn.Module) and is_cdwb_enabled(model)
        if was_enabled and model is not None:
            disable_cdwb(model)
        try:
            return super().save_model(output_dir=output_dir, _internal_call=_internal_call)  # type: ignore[misc]
        finally:
            if was_enabled and model is not None:
                enable_cdwb(model, self.cdwb_config)

    def disable_cdwb(self) -> None:
        """Disable CDWB on `self.model` (e.g. after training finishes)."""
        model = getattr(self, "model", None)
        if isinstance(model, nn.Module):
            disable_cdwb(model)


class _WrappedTrainerHandle:
    def __init__(
        self,
        trainer: Any,
        config: CDWBConfig,
        log_every: int,
        had_instance_compute_loss: bool,
        orig_compute_loss_attr: Any,
        had_instance_save_model: bool,
        orig_save_model_attr: Any,
        orig_save_model_bound: Optional[Callable[..., Any]],
        enabled_model_by_wrapper: bool,
    ) -> None:
        self.trainer_ref = weakref.ref(trainer)
        self.config = config
        self.log_every = log_every
        self.had_instance_compute_loss = had_instance_compute_loss
        self.orig_compute_loss_attr = orig_compute_loss_attr
        self.had_instance_save_model = had_instance_save_model
        self.orig_save_model_attr = orig_save_model_attr
        self.orig_save_model_bound = orig_save_model_bound
        self.enabled_model_by_wrapper = enabled_model_by_wrapper
        self.step_box = [0]
        self.metrics_history: list[dict[str, float]] = []


_TRAINER_HANDLES: weakref.WeakKeyDictionary[Any, _WrappedTrainerHandle] = weakref.WeakKeyDictionary()


def wrap_hf_trainer(
    trainer: Any,
    config: Optional[CDWBConfig] = None,
    *,
    log_every: int = 1,
) -> Any:
    """Wrap an existing HuggingFace `Trainer` or TRL `SFTTrainer` instance in place with CDWB.

    - Enables CDWB on `trainer.model` (if not already enabled).
    - Patches `trainer.compute_loss` to use CDWB supervision extraction, graceful dense fallback,
      and `trainer.log(...)` reporting of `cdwb/active_ratio` (`rho`) and `cdwb/peak_vram_gb`.
    - Patches `trainer.save_model` (if present) to save using the original forward and checkpoint format.
    - Reversible via `unwrap_hf_trainer(trainer)`.
    """
    if trainer in _TRAINER_HANDLES:
        raise RuntimeError(
            "This trainer is already wrapped with CDWB. Call `unwrap_hf_trainer(trainer)` first."
        )

    cfg = copy.copy(config) if config is not None else CDWBConfig()
    model = getattr(trainer, "model", None)
    if not isinstance(model, nn.Module):
        raise ValueError(
            f"wrap_hf_trainer expects `trainer.model` to be a torch.nn.Module, got {type(model).__name__}."
        )

    enabled_here = False
    if not is_cdwb_enabled(model):
        enable_cdwb(model, cfg)
        enabled_here = True

    had_cl = "compute_loss" in trainer.__dict__
    orig_cl_attr = trainer.__dict__.get("compute_loss", None)

    has_sm = callable(getattr(trainer, "save_model", None))
    had_sm = "save_model" in trainer.__dict__
    orig_sm_attr = trainer.__dict__.get("save_model", None)
    orig_sm_bound = getattr(trainer, "save_model", None) if has_sm else None

    handle = _WrappedTrainerHandle(
        trainer=trainer,
        config=cfg,
        log_every=max(1, int(log_every)),
        had_instance_compute_loss=had_cl,
        orig_compute_loss_attr=orig_cl_attr,
        had_instance_save_model=had_sm,
        orig_save_model_attr=orig_sm_attr,
        orig_save_model_bound=orig_sm_bound,
        enabled_model_by_wrapper=enabled_here,
    )

    def _wrapped_compute_loss(
        mod: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Optional[Any] = None,
    ) -> Any:
        return _run_cdwb_compute_loss(
            trainer,
            mod,
            inputs,
            config=handle.config,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
            log_every=handle.log_every,
            step_box=handle.step_box,
            metrics_history=handle.metrics_history,
        )

    trainer.compute_loss = _wrapped_compute_loss

    if orig_sm_bound is not None:

        def _wrapped_save_model(output_dir: Optional[str] = None, _internal_call: bool = False) -> Any:
            cur_model = getattr(trainer, "model", None)
            was_en = isinstance(cur_model, nn.Module) and is_cdwb_enabled(cur_model)
            if was_en and cur_model is not None:
                disable_cdwb(cur_model)
            try:
                return orig_sm_bound(output_dir=output_dir, _internal_call=_internal_call)
            finally:
                if was_en and cur_model is not None:
                    enable_cdwb(cur_model, handle.config)

        trainer.save_model = _wrapped_save_model

    _TRAINER_HANDLES[trainer] = handle
    return trainer


def unwrap_hf_trainer(trainer: Any) -> Any:
    """Undo `wrap_hf_trainer(trainer)`, restoring original methods and disabling CDWB on `model`."""
    handle = _TRAINER_HANDLES.pop(trainer, None)
    if handle is None:
        return trainer

    if handle.had_instance_compute_loss:
        trainer.__dict__["compute_loss"] = handle.orig_compute_loss_attr
    else:
        trainer.__dict__.pop("compute_loss", None)

    if handle.orig_save_model_bound is not None:
        if handle.had_instance_save_model:
            trainer.__dict__["save_model"] = handle.orig_save_model_attr
        else:
            trainer.__dict__.pop("save_model", None)

    model = getattr(trainer, "model", None)
    if isinstance(model, nn.Module) and handle.enabled_model_by_wrapper:
        disable_cdwb(model)
    return trainer


def get_trainer_cdwb_metrics(trainer: Any) -> list[dict[str, float]]:
    """Return the recorded list of CDWB step metric dicts for a mixin or wrapped trainer."""
    if hasattr(trainer, "cdwb_metrics_history"):
        return list(trainer.cdwb_metrics_history)
    handle = _TRAINER_HANDLES.get(trainer)
    if handle is not None:
        return list(handle.metrics_history)
    return []
