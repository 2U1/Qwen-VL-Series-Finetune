"""Sequence classification on top of the native multimodal backbones."""

import torch
from torch import nn
from transformers import AutoModel, initialization as init
from transformers.modeling_outputs import SequenceClassifierOutputWithPast
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLPreTrainedModel
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLPreTrainedModel
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLPreTrainedModel
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoePreTrainedModel
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoePreTrainedModel
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoePreTrainedModel


class _SequenceClassification:
    accepts_loss_kwargs = False

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = AutoModel.from_config(config)
        width = config.text_config.hidden_size
        bridge_width = getattr(config, "mlp_head_hidden_dim", 0)
        self.bridge = None
        if bridge_width:
            self.bridge = nn.Sequential(
                nn.Linear(width, bridge_width), nn.GELU(), nn.Dropout(getattr(config, "mlp_head_dropout", 0.0))
            )
            width = bridge_width
        self.score = nn.Linear(width, self.num_labels, bias=False)
        self.loss_fn = None
        self.post_init()

    def _init_weights(self, module):
        if module is self.score:
            init.normal_(module.weight, std=1e-3)
        elif self.bridge is not None and module is self.bridge[0]:
            init.xavier_uniform_(module.weight)
            init.zeros_(module.bias)
        else:
            super()._init_weights(module)

    @property
    def visual(self):
        return self.model.visual

    @property
    def language_model(self):
        return self.model.language_model

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_decoder(self):
        return self.model.get_decoder()

    def set_decoder(self, decoder):
        self.model.set_decoder(decoder)

    def get_image_features(self, *args, **kwargs):
        return self.model.get_image_features(*args, **kwargs)

    def get_video_features(self, *args, **kwargs):
        return self.model.get_video_features(*args, **kwargs)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
        labels=None, pixel_values=None, pixel_values_videos=None, image_grid_thw=None,
        video_grid_thw=None, mm_token_type_ids=None, second_per_grid_ts=None,
        use_cache=False, return_dict=None, **kwargs,
    ):
        if second_per_grid_ts is not None:
            kwargs["second_per_grid_ts"] = second_per_grid_ts
        outputs = self.model(
            input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
            position_ids=position_ids, pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, mm_token_type_ids=mm_token_type_ids,
            use_cache=use_cache, return_dict=True, **kwargs,
        )
        hidden = outputs.last_hidden_state
        mask = attention_mask
        pad_id = getattr(self.config, "pad_token_id", None)
        if mask is None and input_ids is not None and pad_id is not None:
            mask = input_ids.ne(pad_id)
        if mask is None:
            if hidden.size(0) > 1 and pad_id is None:
                raise ValueError("Batched classification requires an attention_mask or pad_token_id.")
            pooled = hidden[:, -1]
        else:
            positions = torch.arange(hidden.size(1), device=hidden.device)
            last = (positions * mask.to(device=hidden.device, dtype=torch.long)).argmax(-1)
            pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last]
        # The bridge is token-local. Projecting only the pooled token saves activations.
        logits = self.score(self.bridge(pooled) if self.bridge is not None else pooled)
        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            problem = getattr(self.config, "problem_type", None)
            if problem is None:
                if self.num_labels == 1:
                    problem = "regression"
                elif labels.dtype in (torch.long, torch.int):
                    problem = "single_label_classification"
                else:
                    problem = "multi_label_classification"
                self.config.problem_type = problem
            if problem == "regression":
                loss = nn.functional.mse_loss(logits.squeeze(-1), labels.reshape_as(logits).squeeze(-1))
            elif problem == "single_label_classification":
                loss_fn = self.loss_fn if self.loss_fn is not None else nn.CrossEntropyLoss()
                loss = loss_fn(logits, labels.view(-1))
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        result = SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, cache=outputs.cache, hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
        return result.to_tuple() if return_dict is False else result


class Qwen2VLForSequenceClassification(_SequenceClassification, Qwen2VLPreTrainedModel):
    pass


class Qwen2_5_VLForSequenceClassification(_SequenceClassification, Qwen2_5_VLPreTrainedModel):
    pass


class Qwen3VLForSequenceClassification(_SequenceClassification, Qwen3VLPreTrainedModel):
    pass


class Qwen3VLMoeForSequenceClassification(_SequenceClassification, Qwen3VLMoePreTrainedModel):
    pass


class Qwen3_5ForSequenceClassification(_SequenceClassification, Qwen3_5PreTrainedModel):
    pass


class Qwen3_5MoeForSequenceClassification(_SequenceClassification, Qwen3_5MoePreTrainedModel):
    pass


class Qwen4MoeForSequenceClassification(_SequenceClassification, Qwen4MoePreTrainedModel):
    pass
