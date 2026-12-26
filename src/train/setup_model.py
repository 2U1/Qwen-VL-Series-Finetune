"""Model, processor and PEFT setup shared by the four training entry points."""

import ast
import logging
import os

import torch
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, BitsAndBytesConfig
from transformers.integrations import is_deepspeed_zero3_enabled

from model.load_model import (
    load_qwen_processor,
    load_qwen_vl_generation_model,
    load_qwen_vl_sequence_classification_model,
)
from train.train_utils import patch_deepspeed_zero3_peft_hooks, set_training_cache


logger = logging.getLogger(__name__)


def _require_grad(module, inputs, output):
    if torch.is_grad_enabled():
        output.requires_grad_(True)


def configure_checkpointing(model, args):
    if not args.activation_checkpointing:
        return
    options = dict(args.activation_checkpointing_kwargs or {})
    # Checkpoint recomputation with partitioned weights must run complete module
    # forwards. Vision LoRA also needs a grad-bearing input to the frozen blocks.
    options.setdefault("use_reentrant", is_deepspeed_zero3_enabled() or not args.vision_lora)
    args.activation_checkpointing_kwargs = args.gradient_checkpointing_kwargs = options
    if options["use_reentrant"] and (args.vision_lora or args.unfreeze_topk_vision):
        model.model.visual.patch_embed.register_forward_hook(_require_grad)


def _configure_liger(args, model_type, task):
    if not args.use_liger_kernel:
        return
    # Fused GRPO reads lm_head.weight outside its module forward. With
    # ZeRO-3 that weight may be a local partition or an empty placeholder.
    if (task in {"cls", "dpo"} or model_type == "qwen4_moe" or args.bits in (4, 8)
            or (task == "grpo" and is_deepspeed_zero3_enabled())):
        # TRL 0.26's fused DPO path drops the grids and modality IDs.
        logger.warning("Using native loss for %s on %s (bits=%s).", task, model_type, args.bits)
        args.use_liger_kernel = False
        args.liger_kernel_config = None
        return
    # Keep the native cache API and multimodal positions. The Liger 0.8.x
    # generation forward still constructs outputs with past_key_values.
    args.liger_kernel_config = {
        **(args.liger_kernel_config or {}), "fused_linear_cross_entropy": False, "rope": False,
    }


def _configure_backbone(model, args):
    vision = model.model.visual
    text = model.model.language_model
    text.requires_grad_(not args.freeze_llm)
    if hasattr(model, "lm_head"):
        model.lm_head.requires_grad_(not args.freeze_llm)
    vision.requires_grad_(not args.freeze_vision_tower)
    vision.merger.requires_grad_(not args.freeze_merger)
    if hasattr(vision, "deepstack_merger_list"):
        vision.deepstack_merger_list.requires_grad_(not args.freeze_merger)
    for count, layers in ((args.unfreeze_topk_llm, text.layers), (args.unfreeze_topk_vision, vision.blocks)):
        if count > 0:
            for layer in list(layers)[-count:]:
                layer.requires_grad_(True)
    if model.config.model_type == "qwen4_moe":
        # QSA only returns integer top-k indices. Without an auxiliary indexer
        # loss these parameters have no backward path and block DDP reduction.
        for layer in text.layers:
            indexer = getattr(getattr(layer, "self_attn", None), "indexer", None)
            if indexer is not None:
                indexer.requires_grad_(False)


def add_adapters(model, args, *, classification=False):
    excluded = list(ast.literal_eval(args.lora_namespan_exclude or "[]"))
    if not args.vision_lora:
        excluded.append("visual")
    elif not args.freeze_merger:
        # A fully trained merger does not also need an adapter.
        excluded.append("merger")
    # The large PLE table participates in forward, but adapting its vocabulary
    # dimension would add billions of adapter parameters.
    if model.config.model_type == "qwen4_moe":
        excluded.extend(["ngram_embedding", ".indexer."])
    heads = []
    if classification:
        heads = ["score"] + (["bridge"] if model.bridge is not None else [])
        excluded.extend(["classifier", *heads])
        patch_deepspeed_zero3_peft_hooks()
    targets = [
        name for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
        and not any(part in name for part in excluded)
    ]
    if args.num_lora_modules > 0:
        targets = targets[-args.num_lora_modules:]
    if not targets:
        raise ValueError("The LoRA exclusions removed all target modules.")
    if args.vision_lora and not any("visual.blocks." in name for name in targets):
        raise ValueError("No vision blocks selected for LoRA. Check lora_namespan_exclude and num_lora_modules.")
    config = LoraConfig(
        r=args.lora_rank, lora_alpha=args.lora_alpha, target_modules=targets,
        lora_dropout=args.lora_dropout, bias=args.lora_bias, use_dora=args.use_dora,
        modules_to_save=heads or None, task_type=TaskType.SEQ_CLS if classification else None,
    )
    # PEFT freezes the entire base. Restore only the explicit full-weight
    # exceptions (e.g. a trainable merger with a frozen vision tower).
    trainable = [p for p in model.model.parameters() if p.requires_grad]
    wrapped = get_peft_model(model, config)
    for param in trainable:
        param.requires_grad_(True)
    return wrapped


def _register_zero3_external_parameters(model):
    from deepspeed import zero
    from peft.tuners.lora.layer import Embedding

    # These layers read child parameters without calling the child module.
    # ZeRO-3 must gather them for the parent, including during sharded generation.
    for module in model.modules():
        if isinstance(module, Embedding):
            for weights in (module.lora_embedding_A, module.lora_embedding_B):
                for weight in weights.values():
                    zero.register_external_parameter(module, weight)
        # Qwen3.5 and Qwen4 pass conv1d.weight directly to the linear attention kernel.
        conv = getattr(module, "conv1d", None)
        if isinstance(conv, torch.nn.Conv1d):
            for weight in conv.parameters():
                zero.register_external_parameter(module, weight)


def setup_model(model_args, data_args, args, task):
    # Transformers 5.26 otherwise requests extra Hub kernels from every
    # rank, even for local checkpoints and TRL's reference model. Installed
    # FLA and Liger still work. Respect an explicit USE_HUB_KERNELS opt-in.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    if data_args.nframes is not None and data_args.fps is not None:
        raise ValueError("Specify either nframes or fps.")
    if args.lora_enable and not args.freeze_llm:
        raise ValueError("LoRA requires --freeze_llm True.")
    if args.vision_lora and not (args.lora_enable and args.freeze_vision_tower):
        raise ValueError("Vision LoRA requires --lora_enable True --freeze_vision_tower True.")
    if args.bits in (4, 8) and (not args.freeze_vision_tower or args.vision_lora or args.unfreeze_topk_vision):
        raise ValueError("Use --bits 16 to train the vision tower.")
    if args.bits in (4, 8) and not args.lora_enable and task != "cls":
        raise ValueError("4/8-bit generation training requires LoRA.")

    model_id = model_args.model_id
    config = AutoConfig.from_pretrained(model_id)
    _configure_liger(args, config.model_type, task)
    if config.model_type == "qwen4_moe" and not model_args.trust_remote_code:
        raise ValueError("The official Qwen4 processor needs --trust_remote_code True. Review its code first.")
    processor = load_qwen_processor(model_id, trust_remote_code=model_args.trust_remote_code)
    dtype = torch.float16 if args.fp16 else torch.bfloat16 if args.bf16 else torch.float32
    data_args.compute_dtype = dtype
    data_args.max_seq_length = getattr(args, "max_seq_length", None)
    kwargs = dict(dtype=dtype, attn_implementation="sdpa" if args.disable_flash_attn2 else "flash_attention_2")
    if args.bits in (4, 8):
        kwargs.update(
            device_map={"": args.device},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=args.bits == 4, load_in_8bit=args.bits == 8,
                llm_int8_skip_modules=["visual", "lm_head", "score", "bridge"],
                bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=args.double_quant,
                bnb_4bit_quant_type=args.quant_type,
            ),
        )

    if task == "cls":
        config.mlp_head_hidden_dim = args.mlp_head_dim
        config.mlp_head_dropout = args.mlp_head_dropout
        config.num_labels = args.num_labels
        config.pad_token_id = processor.tokenizer.pad_token_id
        model = load_qwen_vl_sequence_classification_model(model_id, config=config, **kwargs)
    else:
        model = load_qwen_vl_generation_model(model_id, config=config, **kwargs)
    if task in ("dpo", "grpo") and not hasattr(model, "warnings_issued"):
        # TRL 0.26 records a token-estimation warning here.
        model.warnings_issued = {}
    set_training_cache(model, False)
    configure_checkpointing(model, args)
    if args.bits in (4, 8):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if not args.lora_enable:
            model._hf_peft_config_loaded = True
        model.model.visual.to(dtype=dtype)
        model.model.visual.merger.requires_grad_(not args.freeze_merger)
        if task == "cls":
            model.score.requires_grad_(True)
            if model.bridge is not None:
                model.bridge.requires_grad_(True)
    else:
        _configure_backbone(model, args)
    if args.lora_enable:
        model = add_adapters(model, args, classification=task == "cls")
    if args.bits in (4, 8) and args.bf16:
        from peft.tuners.lora import LoraLayer

        for name, module in model.named_modules():
            if isinstance(module, LoraLayer) or any(part in name for part in ("score", "lm_head", "embed_tokens")):
                module.to(dtype=dtype)
            if "norm" in name:
                module.to(torch.float32)

    ref_model = None
    if task == "dpo" and not args.lora_enable and not args.precompute_ref_log_probs:
        ref_model = load_qwen_vl_generation_model(model_id, **kwargs).eval()
        set_training_cache(ref_model, False)
    if is_deepspeed_zero3_enabled():
        _register_zero3_external_parameters(model)
        if ref_model is not None:
            _register_zero3_external_parameters(ref_model)
    return model, processor, ref_model
