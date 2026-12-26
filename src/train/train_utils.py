import os
from pathlib import Path

import transformers
import torch
import logging
import inspect


_ZERO3_MODULE_LOCAL_ATTRIBUTES = frozenset({
    "pre_bwd_fn",
    "post_bwd_fn",
    "applied_pre_backward_ref_cnt",
})


def _patch_peft_auxiliary_wrapper_for_zero3(wrapper_cls):
    """Prevent PEFT wrappers from delegating DeepSpeed's module-local hook state."""
    original_getattr = wrapper_cls.__getattr__
    if getattr(original_getattr, "_qwen_zero3_safe", False):
        return False

    def zero3_safe_getattr(self, name):
        if name in _ZERO3_MODULE_LOCAL_ATTRIBUTES:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )
        return original_getattr(self, name)

    zero3_safe_getattr._qwen_zero3_safe = True
    wrapper_cls.__getattr__ = zero3_safe_getattr
    return True


def patch_deepspeed_zero3_peft_hooks():
    """Backport the ZeRO-3 fix for PEFT's attribute-delegating wrappers.

    Released DeepSpeed versions through 0.19.2 use ``hasattr`` when creating
    module-local backward-hook state. PEFT's ``ModulesToSaveWrapper`` delegates
    missing attributes to its child, which can make the parent reuse the child's
    hook closures and fail with a missing ``ds_grads_remaining`` attribute.

    DeepSpeed fixed this upstream by consulting ``module.__dict__``. Until that
    fix is in a release, stop PEFT from delegating only those private hook-state
    attributes. The workaround becomes a no-op once the upstream implementation
    is detected.
    """
    try:
        from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
        from peft.utils.other import AuxiliaryTrainingWrapper
    except (ImportError, AttributeError):
        return False

    try:
        register_source = inspect.getsource(
            DeepSpeedZeRoOffload._register_deepspeed_module
        )
    except (OSError, TypeError):
        return False

    if '"pre_bwd_fn" not in module.__dict__' in register_source:
        return False
    if 'hasattr(module, "pre_bwd_fn")' not in register_source:
        return False

    return _patch_peft_auxiliary_wrapper_for_zero3(AuxiliaryTrainingWrapper)


def maybe_zero_3(param, ignore_status=False, name=None, device=torch.device('cpu'), *, save=True):
    if type(device) is str:
        device = torch.device(device)
    if hasattr(param, "ds_id"):
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            if not ignore_status:
                logging.warning(f"{name}: param.ds_status != ZeroParamStatus.NOT_AVAILABLE: {param.ds_status}")
        with zero.GatheredParameters([param]):
            return param.detach().to(device, copy=True) if save else None
    return param.detach().to(device, copy=True) if save else None


def _gather_parameters(params, save):
    result = {}
    for name, param in params.items():
        value = maybe_zero_3(param, ignore_status=True, save=save)
        if save:
            result[name] = value
    return result


# Borrowed from peft.utils.get_peft_model_state_dict
def get_peft_state_maybe_zero_3(named_params, bias, *, save=True):
    named_params = list(named_params)
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {k: t for k, t in named_params if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
                lora_bias_names.add(k.split("lora_")[0] + "base_layer.bias")
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for bias_name, tensor in maybe_lora_bias.items():
            if bias_name in lora_bias_names:
                to_return[bias_name] = tensor
    else:
        raise NotImplementedError

    # PEFT stores trainable classification heads (and similar auxiliary
    # modules) under modules_to_save. Keep them in the adapter state alongside
    # LoRA tensors so save_pretrained can normalize their key names.
    to_return.update({
        k: t for k, t in named_params if "modules_to_save" in k
    })
    return _gather_parameters(to_return, save)


def get_peft_state_non_lora_maybe_zero_3(named_params, require_grad_only=True, *, save=True):
    to_return = {
        k: t
        for k, t in named_params
        if "lora_" not in k and "modules_to_save" not in k
    }
    if require_grad_only:
        to_return = {k: t for k, t in to_return.items() if t.requires_grad}
    return _gather_parameters(to_return, save)

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer,
                                   output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {
            key: value.cpu()
            for key, value in state_dict.items()
        }
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa
        trainer.model.config.save_pretrained(output_dir)


class AdapterCheckpointMixin:
    """Keep fully trained modules alongside PEFT weights on save and resume."""

    def _save(self, output_dir=None, state_dict=None):
        super()._save(output_dir, state_dict=state_dict)
        if not self.args.lora_enable or not self.args.should_save:
            return
        destination = Path(output_dir or self.args.output_dir)
        # DeepSpeed has already consolidated the trainable parameters on the
        # writer. Reuse those weights without another all-rank ZeRO gather.
        extras = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad or "lora_" in name or "modules_to_save" in name:
                continue
            if state_dict is None:
                extras[name] = param.detach().cpu()
            elif state_dict:
                extras[name] = state_dict[name]
        self.model.config.save_pretrained(destination)
        torch.save(extras, destination / "non_lora_state_dict.bin")

    def _restore_extra_weights(self, checkpoint):
        # DeepSpeed and FSDP restore their own sharded checkpoints.
        if not self.args.lora_enable or self.is_deepspeed_enabled or self.is_fsdp_enabled:
            return
        path = Path(checkpoint) / "non_lora_state_dict.bin"
        if path.is_file():
            extras = torch.load(path, map_location="cpu", weights_only=True)
            result = self.model.load_state_dict(extras, strict=False)
            if result.unexpected_keys:
                raise ValueError(f"Unexpected non-LoRA checkpoint weights: {result.unexpected_keys[:8]}")

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        self._restore_extra_weights(resume_from_checkpoint)

    def _load_best_model(self):
        super()._load_best_model()
        self._restore_extra_weights(self.state.best_model_checkpoint)


def set_training_cache(model, enabled):
    # On composite configs only setting the outer attribute leaves the text cache active.
    model.config.use_cache = enabled
    model.config.text_config.use_cache = enabled


def train_and_save(trainer):
    """Save adapters from the trainer's actual model, including TRL wrappers."""
    from transformers.trainer_utils import get_last_checkpoint

    args = trainer.args
    output_dir = args.output_dir
    resume = args.resume_from_checkpoint
    if not resume and os.path.isdir(output_dir):
        resume = get_last_checkpoint(output_dir)
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()
    model = trainer.model
    set_training_cache(model, True)

    if not args.lora_enable:
        if args.bits in (4, 8) and getattr(model, "_hf_peft_config_loaded", False):
            model._hf_peft_config_loaded = False
        safe_save_model_for_hf_trainer(trainer, output_dir)
        return

    # ZeRO gathers are collective. Only the saving rank should keep CPU copies.
    state = get_peft_state_maybe_zero_3(model.named_parameters(), args.lora_bias, save=args.should_save)
    extras = get_peft_state_non_lora_maybe_zero_3(model.named_parameters(), save=args.should_save)
    if args.should_save:
        model.config.save_pretrained(output_dir)
        model.save_pretrained(output_dir, state_dict=state)
        trainer.processing_class.save_pretrained(output_dir)
        torch.save(extras, os.path.join(output_dir, "non_lora_state_dict.bin"))
