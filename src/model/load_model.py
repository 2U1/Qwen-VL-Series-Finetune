from __future__ import annotations

from transformers import AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor, CONFIG_MAPPING

from model.modeling_cls import (
    Qwen2VLForSequenceClassification,
    Qwen2_5_VLForSequenceClassification,
    Qwen3VLForSequenceClassification,
    Qwen3VLMoeForSequenceClassification,
    Qwen3_5ForSequenceClassification,
    Qwen3_5MoeForSequenceClassification,
    Qwen4MoeForSequenceClassification,
)
from train.monkey_patch_forward import patch_mixed_modality_forward


_SEQUENCE_CLASSIFICATION_MODEL_CLS = {
    "qwen2_vl": Qwen2VLForSequenceClassification,
    "qwen2_5_vl": Qwen2_5_VLForSequenceClassification,
    "qwen3_5": Qwen3_5ForSequenceClassification,
    "qwen3_5_moe": Qwen3_5MoeForSequenceClassification,
    "qwen3_vl": Qwen3VLForSequenceClassification,
    "qwen3_vl_moe": Qwen3VLMoeForSequenceClassification,
    "qwen4_moe": Qwen4MoeForSequenceClassification,
}
_GENERATION_MODEL_TYPES = set(_SEQUENCE_CLASSIFICATION_MODEL_CLS)


def get_qwen_vl_generation_backbone(model):
    if not hasattr(model, "model"):
        raise TypeError(f"Unsupported generation model wrapper: {type(model)!r}")
    return model.model


def apply_qwen_vl_monkey_patches(model_type: str) -> str:
    if model_type not in _GENERATION_MODEL_TYPES:
        supported = ", ".join(sorted(_GENERATION_MODEL_TYPES))
        raise ValueError(f"Unsupported Qwen-VL model_type: {model_type}. Supported: {supported}")
    patch_mixed_modality_forward(AutoModel._model_mapping[CONFIG_MAPPING[model_type]])
    return model_type


def load_qwen_processor(model_id, *, trust_remote_code=False):
    return AutoProcessor.from_pretrained(model_id, trust_remote_code=trust_remote_code)


def _load(model_cls, model_name_or_path, config, kwargs):
    apply_qwen_vl_monkey_patches(config.model_type)
    if config.model_type in {"qwen3_5", "qwen3_5_moe", "qwen4_moe"}:
        # FA2 is unsupported for Qwen4. SDPA controls full attention only.
        if kwargs.get("attn_implementation") in (None, "flash_attention_2"):
            kwargs["attn_implementation"] = "sdpa"
    return model_cls.from_pretrained(model_name_or_path, config=config, **kwargs)


def load_qwen_vl_generation_model(model_name_or_path, *, config=None, **kwargs):
    config = config or AutoConfig.from_pretrained(model_name_or_path)
    return _load(AutoModelForImageTextToText, model_name_or_path, config, kwargs)


def get_qwen_vl_sequence_classification_model_cls(model_type: str):
    try:
        return _SEQUENCE_CLASSIFICATION_MODEL_CLS[model_type]
    except KeyError as exc:
        supported = ", ".join(sorted(_SEQUENCE_CLASSIFICATION_MODEL_CLS))
        raise ValueError(
            f"Unsupported Qwen-VL sequence classification model_type: {model_type}. Supported: {supported}"
        ) from exc


def load_qwen_vl_sequence_classification_model(model_name_or_path, *, config=None, **kwargs):
    config = config or AutoConfig.from_pretrained(model_name_or_path)
    model_cls = get_qwen_vl_sequence_classification_model_cls(config.model_type)
    return _load(model_cls, model_name_or_path, config, kwargs)
