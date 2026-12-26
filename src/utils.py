from pathlib import Path
from peft import PeftModel
import torch
from transformers import (
    BitsAndBytesConfig, 
    AutoConfig, 
)
from model.load_model import load_qwen_processor, load_qwen_vl_generation_model
import warnings
import os
import importlib
import inspect
from types import ModuleType
from typing import Callable, List

def disable_torch_init():
    """
    Disable the redundant torch default initialization to accelerate model creation.
    """
    setattr(torch.nn.Linear, "reset_parameters", lambda self: None)
    setattr(torch.nn.LayerNorm, "reset_parameters", lambda self: None)

# This code is borrowed from LLaVA
def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, 
                          device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    trust_remote_code = kwargs.pop("trust_remote_code", False)
    kwargs["device_map"] = device_map
    
    if device != "cuda":
        kwargs['device_map'] = {"":device}
    
    if load_8bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_8bit=True)
    elif load_4bit:
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs.setdefault('dtype', 'auto')

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2'

    if is_lora_model(model_path) and model_base is None:
        warnings.warn('There is `lora` in model name but no `model_base` is provided. If you are loading a LoRA model, please provide the `model_base` argument.')
    if is_lora_model(model_path) and model_base is not None:
        lora_cfg_pretrained = AutoConfig.from_pretrained(model_path)
        if hasattr(lora_cfg_pretrained, 'quantization_config'):
            del lora_cfg_pretrained.quantization_config
        processor = load_qwen_processor(model_base, trust_remote_code=trust_remote_code)
        print('Loading base Qwen-VL model...')
        model = load_qwen_vl_generation_model(
            model_base,
            low_cpu_mem_usage=True,
            config=lora_cfg_pretrained,
            **kwargs,
        )
            
        token_num, tokem_dim = model.lm_head.out_features, model.lm_head.in_features
        if model.lm_head.weight.shape[0] != token_num:
            model.lm_head.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))
            model.model.embed_tokens.weight = torch.nn.Parameter(torch.empty(token_num, tokem_dim, device=model.device, dtype=model.dtype))

        print('Loading trained non-LoRA weights...')
        non_lora_trainables = torch.load(os.path.join(model_path, 'non_lora_state_dict.bin'), map_location='cpu', weights_only=True)
        non_lora_trainables = {(k[11:] if k.startswith('base_model.') else k): v for k, v in non_lora_trainables.items()}
        if any(k.startswith('model.model.') for k in non_lora_trainables):
            non_lora_trainables = {(k[6:] if k.startswith('model.') else k): v for k, v in non_lora_trainables.items()}
        # `strict=False` is required here (the LoRA weights are loaded separately), but it
        # also silently swallows every key that does not line up with the model. Those keys
        # are trained weights -- typically the visual merger saved by `--freeze_merger
        # False` -- so dropping them produces a model that quietly runs with the untrained
        # base module and reports no error at all. Fail loudly instead.
        non_lora_trainables = {k.replace(".base_layer.", "."): v for k, v in non_lora_trainables.items()}
        load_result = model.load_state_dict(non_lora_trainables, strict=False)
        if load_result.unexpected_keys:
            preview = ', '.join(sorted(load_result.unexpected_keys)[:8])
            raise RuntimeError(
                f"{len(load_result.unexpected_keys)} of {len(non_lora_trainables)} tensors in "
                f"non_lora_state_dict.bin match no parameter or buffer of the model and would "
                f"have been discarded silently: {preview}. The merged model would keep the "
                f"untrained weights for those modules."
            )

        print('Loading LoRA weights...')
        model = PeftModel.from_pretrained(model, model_path)

        print('Merging LoRA weights...')
        model = model.merge_and_unload()

        print('Model Loaded!!!')

    else:
        print(f"Loading model from {model_path} as a standard model. Adapter files were not found, so it can't be merged")
        processor = load_qwen_processor(model_path, trust_remote_code=trust_remote_code)
        config = AutoConfig.from_pretrained(model_path)

        model = load_qwen_vl_generation_model(
            model_path,
            low_cpu_mem_usage=True,
            config=config,
            **kwargs,
        )

    return processor, model

def is_lora_model(model_path: str | Path) -> bool:
    """
    Check if a model directory contains LoRA adapter files.
    
    Args:
        model_path: Path to the model directory
        
    Returns:
        bool: True if the directory contains LoRA adapter files
    """
    model_dir = Path(model_path)
    return (model_dir / 'adapter_config.json').exists() and (model_dir / 'adapter_model.safetensors').exists()

def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
    
def load_reward_funcs(
    module_path: str = "train.reward_funcs",
    *,
    name_pred = lambda n: n.endswith("_reward"),
    obj_pred  = lambda o: callable(o),
    keep_order: bool = True
) -> List[Callable]:

    mod: ModuleType = importlib.import_module(module_path)
    
    members = inspect.getmembers(mod, predicate=obj_pred)

    reward_funcs = [(n, o) for n, o in members if name_pred(n)]

    if keep_order:
        reward_funcs.sort(key=lambda pair: inspect.getsourcelines(pair[1])[1])

    return [o for _, o in reward_funcs]
