import torch
from typing import Any

import torch.nn as nn

import trl.import_utils as trl_import_utils
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    logger,
    Trainer,
)
from transformers.pytorch_utils import (
    ALL_LAYERNORM_LAYERS
)


def _normalize_trl_optional_flags():
    for name in dir(trl_import_utils):
        if not (name.startswith("_") and name.endswith("_available")):
            continue
        value = getattr(trl_import_utils, name)
        if isinstance(value, tuple):
            setattr(trl_import_utils, name, value[0])


_normalize_trl_optional_flags()

from trl import GRPOTrainer
from trl.trainer.utils import (
    pad,
    nanmax,
    nanmin,
    nanstd,
    selective_log_softmax,
    entropy_from_logits,
)
from trl.extras.profiling import profiling_decorator
from accelerate.utils import gather_object, is_peft_model
from train.train_utils import AdapterCheckpointMixin
from .grpo_media import media_lists, media_slices, merge_videos, prepare_prompts, split_videos


def _identity_collator(features):
    """Identity collator that passes data through unchanged."""
    return features


class QwenGRPOTrainer(AdapterCheckpointMixin, GRPOTrainer):
    def __init__(self, *args, **kwargs):
        super(QwenGRPOTrainer, self).__init__(*args, **kwargs)
        # Override data_collator to prevent any data processing
        self.data_collator = _identity_collator
        self._apply_liger_grpo_loss_type_override()

    def _apply_liger_grpo_loss_type_override(self) -> None:
        """If the user passed --liger_grpo_loss_type, swap the loss variant on
        the LigerFusedLinearGRPOLoss instance that TRL's GRPOTrainer set up.
        Available types depend on liger-kernel >= 0.8.0:
        'grpo', 'bnpo', 'dr_grpo', 'dapo', 'cispo', 'sapo', 'luspo'."""
        desired = getattr(self.args, "liger_grpo_loss_type", None)
        if not desired:
            return
        liger_grpo_loss = getattr(self, "liger_grpo_loss", None)
        if liger_grpo_loss is None or not hasattr(liger_grpo_loss, "loss_type"):
            return
        previous = liger_grpo_loss.loss_type
        liger_grpo_loss.loss_type = desired
        if getattr(self, "accelerator", None) is None or self.accelerator.is_main_process:
            print(f"[QwenGRPOTrainer] liger_grpo_loss.loss_type: {previous!r} -> {desired!r}")

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt", "prompt_token_ids", "assistant", "image", "images", "video", "videos"]

    def _prepare_inputs(self, generation_batch):
        return merge_videos(super()._prepare_inputs(generation_batch))

    def _generate_single_turn(self, prompts: list):
        """Override to include images/videos in generation for multimodal models."""
        from contextlib import nullcontext
        from trl.models.utils import unwrap_model_for_generation
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        device = self.accelerator.device

        generate_inputs = self._generation_inputs
        # TRL 0.26 restores checkpointing with default kwargs, losing ZeRO-3's
        # reentrant setting after the first rollout. Own the disable/restore pair.
        model = self.accelerator.unwrap_model(self.model_wrapped)
        checkpointing = model.is_activation_checkpointing
        if checkpointing:
            model.activation_checkpointing_disable()
        try:
            with (
                unwrap_model_for_generation(
                    self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
                ) as unwrapped_model,
                torch.no_grad(),
                FSDP.summon_full_params(self.model_wrapped, recurse=False) if self.is_fsdp_enabled else nullcontext(),
            ):
                prompt_completion_ids = unwrapped_model.generate(
                    **generate_inputs, generation_config=self.generation_config, disable_compile=True, use_cache=True
                )
        finally:
            if checkpointing:
                options = dict(self.args.activation_checkpointing_kwargs or {})
                every_n_layers = options.pop("every_n_layers", 1)
                offload = options.pop("offload", False)
                model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs=options, every_n_layers=every_n_layers, offload=offload,
                )

        # Extract prompt and completion ids
        prompt_ids, prompt_mask = generate_inputs["input_ids"], generate_inputs["attention_mask"]
        prompt_length = prompt_ids.size(1)
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        prompt_ids = [p[m].tolist() for p, m in zip(prompt_ids, prompt_mask.bool(), strict=True)]
        completion_ids = [c[m].tolist() for c, m in zip(completion_ids, completion_mask.bool(), strict=True)]

        extra_fields = {}
        if "mm_token_type_ids" in generate_inputs:
            prompt_mm_token_type_ids = generate_inputs["mm_token_type_ids"]
            prompt_mm_token_type_ids = [
                mm[m].tolist() for mm, m in zip(prompt_mm_token_type_ids, prompt_mask.bool(), strict=True)
            ]
            extra_fields["prompt_mm_token_type_ids"] = prompt_mm_token_type_ids

        return prompt_ids, completion_ids, None, extra_fields

    def _generate_and_score_completions(
        self, inputs: list[dict[str, torch.Tensor | Any]]
    ) -> dict[str, torch.Tensor | Any]:
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # Handle different input formats:
        # 1. List of dicts: [{"prompt": ..., "images": ...}, ...]
        # 2. Batched dict with "prompt" key: {"prompt": [...], "images": [...]}
        # 3. Already processed BatchFeature (no "prompt" key): error case
        if isinstance(inputs, dict):
            if "prompt" in inputs:
                # Batched dict format - convert to list of dicts
                bsz = len(inputs["prompt"])
                inputs = [
                    {k: (v[i] if v is not None else None) for k, v in inputs.items()}
                    for i in range(bsz)
                ]
            else:
                # Already processed BatchFeature - this shouldn't happen in normal flow
                raise ValueError(
                    f"Received pre-processed inputs with keys {list(inputs.keys())}. "
                    "Expected raw inputs with 'prompt' key. This may indicate the data "
                    "is being processed by the AutoProcessor before reaching the trainer. "
                    "Ensure you're passing data_collator=identity_collator to the trainer."
                )
        elif not isinstance(inputs, list):
            # Unexpected input type
            raise TypeError(
                f"Expected inputs to be list[dict] or dict, got {type(inputs).__name__}. "
                f"Sample: {str(inputs)[:200]}"
            )

        prompts = [x["prompt"] for x in inputs]

        prepared, num_images, num_videos = prepare_prompts(
            self.processing_class, inputs, self.model.config.model_type, self.args.max_prompt_length,
        )
        prepared = Trainer._prepare_inputs(self, prepared)
        self._generation_inputs = prepared
        try:
            (
                prompt_ids_list, completion_ids_list, _, completions,
                num_items_in_batch, sampling_per_token_logps_list, extra_fields,
            ) = self._generate(prompts)
        finally:
            del self._generation_inputs

        # Convert lists of token IDs to padded tensors
        prompt_ids = [torch.tensor(ids, device=device) for ids in prompt_ids_list]
        prompt_mask = [torch.ones_like(ids, dtype=torch.long) for ids in prompt_ids]
        prompt_ids = pad(prompt_ids, padding_value=self.pad_token_id, padding_side="left")
        prompt_mask = pad(prompt_mask, padding_value=0, padding_side="left")
        if "prompt_mm_token_type_ids" in extra_fields:
            prompt_mm_token_type_ids = [
                torch.tensor(ids, device=device, dtype=torch.long)
                for ids in extra_fields["prompt_mm_token_type_ids"]
            ]
            prompt_mm_token_type_ids = pad(prompt_mm_token_type_ids, padding_value=0, padding_side="left")
        else:
            prompt_mm_token_type_ids = None
        completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids_list]
        completion_mask = [torch.ones_like(ids, dtype=torch.long) for ids in completion_ids]
        completion_ids = pad(completion_ids, padding_value=self.pad_token_id, padding_side="right")
        completion_mask = pad(completion_mask, padding_value=0, padding_side="right")
        if sampling_per_token_logps_list is not None:
            sampling_per_token_logps = [torch.tensor(logps, device=device) for logps in sampling_per_token_logps_list]
            sampling_per_token_logps = pad(sampling_per_token_logps, padding_value=0.0, padding_side="right")
        else:
            sampling_per_token_logps = None

        # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
        if self.mask_truncated_completions:
            eos_and_pad = [self.eos_token_id, self.pad_token_id]
            is_truncated = torch.tensor([ids[-1] not in eos_and_pad for ids in completion_ids_list], device=device)
            completion_mask = completion_mask * (~is_truncated).unsqueeze(1).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)  # (B, P+C)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
        batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size

        forward_kwargs = {key: value for key, value in prepared.items()
                          if key not in ("input_ids", "attention_mask", "mm_token_type_ids")}

        # If token_type_ids are used, extend them with zeros for the completion part
        if "token_type_ids" in forward_kwargs:
            token_type_ids = forward_kwargs["token_type_ids"]
            forward_kwargs["token_type_ids"] = torch.cat(
                [token_type_ids, token_type_ids.new_zeros(completion_ids.shape)], dim=1
            )
        if prompt_mm_token_type_ids is not None:
            forward_kwargs["mm_token_type_ids"] = torch.cat(
                [prompt_mm_token_type_ids, prompt_mm_token_type_ids.new_zeros(completion_ids.shape)], dim=1
            )

        with torch.no_grad():
            # If the generation and optimization steps are misaligned—i.e., if generation does not occur at the end of
            # a full optimizer step (when gradient_accumulation_steps is not a multiple of generate_every)—then the
            # samples may come from an earlier version of the model. In that case, we need to track old_per_token_logps
            # for importance sampling. If the steps are aligned, importance sampling isn't necessary and we set
            # old_per_token_logps to None.
            # When using vLLM, we always compute old_per_token_logps for importance sampling, it was shown that the
            # distribution mismatch between vLLM and the training model can be large and harm the training.
            generate_every = self.args.steps_per_generation * self.num_iterations  # generation frequency
            if self.args.gradient_accumulation_steps % generate_every != 0 or (
                self.use_vllm and self.vllm_importance_sampling_correction
            ):
                old_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                    self.model,
                    prompt_completion_ids,
                    attention_mask,
                    logits_to_keep,
                    batch_size,
                    num_images=num_images, num_videos=num_videos,
                    **forward_kwargs,  # may contain pixel_values, image_grid_thw, pixel_attention_mask and image_sizes
                )
            else:
                old_per_token_logps = None

            # Compute the importance sampling ratio when using vLLM, to correct for potential distribution mismatch
            if self.use_vllm and self.vllm_importance_sampling_correction:
                importance_sampling_ratio = torch.exp(old_per_token_logps - sampling_per_token_logps)
                importance_sampling_ratio = torch.clamp(
                    importance_sampling_ratio, max=self.vllm_importance_sampling_cap
                )

            # Compute the per-token log probabilities for the reference model
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model,
                        prompt_completion_ids,
                        attention_mask,
                        logits_to_keep,
                        batch_size=batch_size,
                        num_images=num_images, num_videos=num_videos,
                        **forward_kwargs,  # may contain pixel_values, image_grid_thw, pixel_attention_mask and image_sizes
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps, _ = self._get_per_token_logps_and_entropies(
                            self.model,
                            prompt_completion_ids,
                            attention_mask,
                            logits_to_keep,
                            batch_size=batch_size,
                            num_images=num_images, num_videos=num_videos,
                            **forward_kwargs,  # may contain pixel_values, image_grid_thw, pixel_attention_mask and image_sizes
                        )
            else:
                ref_per_token_logps = None

        # Decode
        prompts_text = self.processing_class.batch_decode(prompt_ids, skip_special_tokens=True)
        # TRL has already decoded the generated IDs for the reward functions.
        completions_text = [
            item if isinstance(item, str) else item[-1]["content"] for item in completions
        ]

        # Merge extra_fields from rollout_func into inputs for reward functions
        if extra_fields:
            for i, inp in enumerate(inputs):
                for key, values in extra_fields.items():
                    if isinstance(values, list) and i < len(values):
                        inp[key] = values[i]
                    elif not isinstance(values, list):
                        inp[key] = values

        # Calculate rewards for each reward function. rewards_per_func aggregates rewards across all processes. This is
        # important because rewards will be normalized per group, and completions are distributed. We will later slice
        # rewards_per_func to extract each process's subset.
        # TRL uses row zero to decide which reward kwargs to gather.
        keys = set().union(*(row.keys() for row in inputs))
        reward_rows = [{key: row.get(key) for key in keys} for row in inputs]
        rewards_per_func = self._calculate_rewards(reward_rows, prompts, completions, completion_ids_list)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        num_generations = self.num_generations if mode == "train" else self.num_generations_eval
        grouped = rewards.view(-1, num_generations)
        mean_grouped_rewards = grouped.mean(dim=1).repeat_interleave(num_generations)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards in ["group", "none"]:
            std_rewards = grouped.std(dim=1, correction=int(num_generations > 1)).repeat_interleave(num_generations)
        elif self.scale_rewards == "batch":
            std_rewards = rewards.std(correction=int(rewards.numel() > 1)).expand_as(rewards)
        else:
            raise ValueError(f"Invalid scale_rewards: {self.scale_rewards}")

        is_std_zero = torch.isclose(std_rewards, torch.zeros_like(std_rewards))
        if self.scale_rewards != "none":
            advantages = advantages / (std_rewards + 1e-4)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        advantages = advantages[process_slice]

        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_func_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_func_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        # Log prompt and completion texts
        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        if self.log_completions:
            # Every rank must enter the collective, including text-only ranks.
            images = gather_object(media_lists(inputs, "image"))
            if any(images):
                self._logs["images"].extend(images)

        if self.use_vllm and self.vllm_importance_sampling_correction:
            delta = torch.abs(old_per_token_logps - sampling_per_token_logps)
            delta = delta[completion_mask.bool()]
            mean_delta = torch.mean(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
            max_delta = torch.max(delta) if delta.numel() > 0 else torch.tensor(0.0, device=device)
            self._metrics[mode]["sampling/sampling_logp_difference/mean"].append(
                self.accelerator.gather(mean_delta).mean().item()
            )
            self._metrics[mode]["sampling/sampling_logp_difference/max"].append(
                self.accelerator.gather(max_delta).max().item()
            )

            flat_is_ratio = importance_sampling_ratio[completion_mask.bool()]
            min_importance_sampling_ratio = (
                torch.min(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            mean_importance_sampling_ratio = (
                torch.mean(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            max_importance_sampling_ratio = (
                torch.max(flat_is_ratio) if flat_is_ratio.numel() > 0 else torch.tensor(0.0, device=device)
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/min"].append(
                nanmin(self.accelerator.gather(min_importance_sampling_ratio)).item()
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/mean"].append(
                self.accelerator.gather(mean_importance_sampling_ratio).nanmean().item()
            )
            self._metrics[mode]["sampling/importance_sampling_ratio/max"].append(
                nanmax(self.accelerator.gather(max_importance_sampling_ratio)).item()
            )

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "num_items_in_batch": num_items_in_batch,
        }
        if old_per_token_logps is not None:
            output["old_per_token_logps"] = old_per_token_logps
        if self.use_vllm and self.vllm_importance_sampling_correction:
            output["importance_sampling_ratio"] = importance_sampling_ratio
        if ref_per_token_logps is not None:
            output["ref_per_token_logps"] = ref_per_token_logps
        if "pixel_values" in forward_kwargs:
            output["pixel_values"] = forward_kwargs["pixel_values"]
        if "image_grid_thw" in forward_kwargs:
            output["image_grid_thw"] = forward_kwargs["image_grid_thw"]
        if "pixel_attention_mask" in forward_kwargs:
            output["pixel_attention_mask"] = forward_kwargs["pixel_attention_mask"]
        if "image_sizes" in forward_kwargs:
            output["image_sizes"] = forward_kwargs["image_sizes"]

        if "pixel_values_videos" in forward_kwargs:
            output["pixel_values_videos"] = forward_kwargs["pixel_values_videos"]
        if "video_grid_thw" in forward_kwargs:
            output["video_grid_thw"] = forward_kwargs["video_grid_thw"]
        if "second_per_grid_ts" in forward_kwargs:
            output["second_per_grid_ts"] = forward_kwargs["second_per_grid_ts"]
        if "mm_token_type_ids" in forward_kwargs:
            output["mm_token_type_ids"] = forward_kwargs["mm_token_type_ids"]

        if "token_type_ids" in forward_kwargs:
            output["token_type_ids"] = forward_kwargs["token_type_ids"]
        if any(num_images):
            output["num_images"] = num_images
        if any(num_videos):
            output["num_videos"] = num_videos
        return split_videos(output) if self.model.training else output
    
    @profiling_decorator
    def _get_per_token_logps_and_entropies(
        self,
        model,
        input_ids,
        attention_mask,
        logits_to_keep,
        batch_size=None,
        compute_entropy=False,
        pixel_values=None,
        image_grid_thw=None,
        num_images=None,
        num_videos=None,
        pixel_attention_mask=None,
        image_sizes=None,
        token_type_ids=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        mm_token_type_ids=None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute log-probs and (optionally) entropies for each token."""
        media = getattr(self, "_scoring_media", {})
        num_videos = media.get("num_videos", num_videos)
        pixel_values_videos = media.get("pixel_values_videos", pixel_values_videos)
        video_grid_thw = media.get("video_grid_thw", video_grid_thw)
        second_per_grid_ts = media.get("second_per_grid_ts", second_per_grid_ts)
        mm_token_type_ids = media.get("mm_token_type_ids", mm_token_type_ids)
        batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
        all_logps = []
        all_entropies = []
        image_range = media_slices(pixel_values, image_grid_thw, num_images, "pixel_values", "image_grid_thw")
        video_range = media_slices(
            pixel_values_videos, video_grid_thw, num_videos, "pixel_values_videos", "video_grid_thw",
            second_per_grid_ts,
        )
        for start in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[start : start + batch_size]
            attention_mask_batch = attention_mask[start : start + batch_size]

            # Build model inputs - check if the model supports logits_to_keep (some models and VLMs don't)
            model_inputs = {"input_ids": input_ids_batch, "attention_mask": attention_mask_batch}
            end = min(start + batch_size, len(input_ids))
            if image_range is not None:
                model_inputs.update(image_range(start, end))
            if video_range is not None:
                model_inputs.update(video_range(start, end))
            if mm_token_type_ids is not None:
                model_inputs["mm_token_type_ids"] = mm_token_type_ids[start : start + batch_size]

            if pixel_attention_mask is not None:
                model_inputs["pixel_attention_mask"] = pixel_attention_mask[start : start + batch_size]
            if image_sizes is not None:
                model_inputs["image_sizes"] = image_sizes[start : start + batch_size]
            if token_type_ids is not None:
                model_inputs["token_type_ids"] = token_type_ids[start : start + batch_size]

            # Only add logits_to_keep if the model supports it
            if "logits_to_keep" in self.model_kwarg_keys:
                # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
                model_inputs["logits_to_keep"] = logits_to_keep + 1

            model_inputs["use_cache"] = False  # only used in generation; set False to suppress warnings

            logits = model(**model_inputs).logits
            # Exclude the last value: it corresponds to the next token pred
            logits = logits[:, :-1, :]  # (B, L-1, H)
            # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
            logits = logits[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
            # Divide logits by sampling temperature.
            # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
            logits = logits / self.temperature
            completion_ids = input_ids_batch[:, -logits_to_keep:]
            logps = selective_log_softmax(logits, completion_ids)  # compute logprobs
            all_logps.append(logps)

            if compute_entropy:
                with torch.no_grad():
                    entropies = entropy_from_logits(logits)
                all_entropies.append(entropies)

        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies
    
    @profiling_decorator
    def _get_last_hidden_state(
        self,
        unwrapped_model,
        input_ids,
        attention_mask,
        logits_to_keep,
        pixel_values=None,
        image_grid_thw=None,
        pixel_attention_mask=None,
        image_sizes=None,
    ):
        if is_peft_model(unwrapped_model):
            unwrapped_model = unwrapped_model.base_model.model
        model_inputs = {
            "input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False,
            **{key: value for key, value in self._scoring_media.items() if key != "num_videos"},
        }
        if pixel_values is not None:
            model_inputs.update(pixel_values=pixel_values, image_grid_thw=image_grid_thw)
        last_hidden_state = unwrapped_model.model(**model_inputs).last_hidden_state
        # Exclude the last value: it corresponds to the next token pred
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        # Only keep the last logits_to_keep. For model that support logits_to_keep, this is a no-op.
        last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]  # (B, logits_to_keep, H)
        return last_hidden_state
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # TRL forwards image fields only. Pass the remaining Qwen inputs to
        # both scoring paths while keeping TRL's loss and normalization.
        self._scoring_media = {
            key: inputs[key]
            for key in ("num_videos", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts", "mm_token_type_ids")
            if key in inputs
        }
        try:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        finally:
            del self._scoring_media

    def create_optimizer(self):
        """
        Setup the optimizer.
        We provide a reasonable default that works well. If you want to use something else, you can pass a tuple in the
        Trainer's init through `optimizers`, or subclass and override this method in a subclass.
        """
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        
        opt_model = self.model

        if self.optimizer is None:
            decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
            decay_parameters = [name for name in decay_parameters if "bias" not in name]
            lr_mapper = {}
            visual_parameters = []
            merger_parameters = []

            if self.args.vision_lr is not None:
                lr_mapper["visual"] = self.args.vision_lr
                visual_parameters = [name for name, _ in opt_model.named_parameters() if "visual" in name and "merger" not in name]
            if self.args.merger_lr is not None:
                lr_mapper["merger"] = self.args.merger_lr
                merger_parameters = [name for name, _ in opt_model.named_parameters() if "merger" in name]

            if len(lr_mapper) > 0:
                special_lr_parameters = merger_parameters + visual_parameters
                
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n not in special_lr_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]
                
                if visual_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.vision_lr,
                                "param_group_name": "visaul_decay"
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in visual_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.vision_lr,
                                "param_group_name": "visaul_non_decay"
                            },
                        ]
                    )
                
                if merger_parameters: 
                    optimizer_grouped_parameters.extend(
                        [
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": self.args.weight_decay,
                                "lr": self.args.merger_lr,
                                "param_group_name": "merger_decay",
                            },
                            {
                                "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and n in merger_parameters and p.requires_grad)],
                                "weight_decay": 0.0,
                                "lr": self.args.merger_lr,
                                "param_group_name": "merger_non_decay",
                            },
                        ]
                    )
            else:
                optimizer_grouped_parameters = [
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n in decay_parameters and p.requires_grad)],
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": [p for n, p in opt_model.named_parameters() if (n not in decay_parameters and p.requires_grad)],
                        "weight_decay": 0.0,
                    },
                ]
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args)

            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
            if optimizer_cls.__name__ == "Adam8bit":
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()

                skipped = 0
                for module in opt_model.modules():
                    if isinstance(module, nn.Embedding):
                        skipped += sum({p.data_ptr(): p.numel() for p in module.parameters()}.values())
                        logger.info(f"skipped {module}: {skipped/2**20}M params")
                        manager.register_module_override(module, "weight", {"optim_bits": 32})
                        logger.debug(f"bitsandbytes: will optimize {module} in fp32")
                logger.info(f"skipped: {skipped/2**20}M params")

        return self.optimizer
