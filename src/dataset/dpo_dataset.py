import copy
from typing import Dict
import torch
import transformers
import ujson as json
from torch.utils.data import Dataset

from params import DataArguments

from .chat import chat_pairs, validate_reasoning
from .qwen4 import dpo_sample
from .data_utils import (
    load_media,
    validate_media,
    get_mm_token_type_ids,
    get_qwen_multimodal_settings,
    video_processor_inputs,
    pad_sequence,
    padding_mask,
)


class DPODataset(Dataset):
    """Dataset for DPO training"""

    def __init__(
        self,
        data_path: str | list,
        processor: transformers.ProcessorMixin,
        data_args: DataArguments,
        model_id,
        padding=True,
    ):
        super(DPODataset, self).__init__()
        if isinstance(data_path, str):
            list_data_dict = json.load(open(data_path, "r"))
        else:
            list_data_dict = data_path

        self.model_id = model_id
        self.processor = processor
        self.list_data_dict = list_data_dict
        self.ref_logps = {}
        self.data_args = data_args
        self.padding = padding
        self.model_type, self.image_patch_size = get_qwen_multimodal_settings(
            self.model_id
        )
        validate_reasoning(self.processor, self.model_type, self.data_args)

    def __len__(self):
        return len(self.list_data_dict)

    def add_column(self, name, column):
        """TRL caches one reference log probability per row before shuffling."""
        if name not in ("ref_chosen_logps", "ref_rejected_logps") or len(column) != len(self):
            raise ValueError(f"Invalid DPO reference column {name!r} of length {len(column)}.")
        result = copy.copy(self)
        result.ref_logps = {**self.ref_logps, name: torch.as_tensor(column)}
        return result
    
    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]

        validate_media(sources, i, [sources["prompt"]])
        processor = self.processor
        images, videos = load_media(sources, self.data_args, self.image_patch_size)
        is_video = videos is not None

        if self.model_type == "qwen4_moe":
            return self._limit(dpo_sample(processor, sources, self.data_args, images, videos), i)

        def render(choice):
            turns = [
                {"from": "human", "value": sources["prompt"]},
                {"from": "gpt", "value": sources[choice], "reasoning": sources.get(choice + "_reasoning")},
            ]
            return chat_pairs(processor, self.model_type, self.data_args, turns, is_video)[0]

        user_input, chosen_response = render("chosen")
        other_prompt, rejected_response = render("rejected")
        if user_input != other_prompt:
            raise ValueError("DPO chosen and rejected responses must use the same reasoning mode.")

        if images or videos:
            inputs = processor(
                text=[user_input], images=images, padding=False, do_resize=False, return_tensors="pt",
                **(video_processor_inputs(videos) if videos else {}),
            )
        else:
            inputs = processor.tokenizer(user_input, add_special_tokens=False, return_tensors="pt")
        data_dict = {
            "prompt_input_ids": inputs["input_ids"].squeeze(0),
            "prompt_mm_token_type_ids": get_mm_token_type_ids(inputs, inputs["input_ids"]).squeeze(0),
        }
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "second_per_grid_ts"):
            if key in inputs:
                data_dict[key] = inputs[key]
        for key, response in (("chosen", chosen_response), ("rejected", rejected_response)):
            data_dict[key + "_input_ids"] = processor.tokenizer(
                response, add_special_tokens=False, return_tensors="pt",
            )["input_ids"].squeeze(0)
        return self._limit(data_dict, i)

    def _limit(self, sample, row):
        limit = getattr(self.data_args, "max_seq_length", None)
        if limit is not None:
            remaining = limit - len(sample["prompt_input_ids"])
            if remaining < 1:
                raise ValueError(f"Sample {row}: no response fits after the prompt at max_seq_length={limit}.")
            for key in ("chosen_input_ids", "rejected_input_ids"):
                sample[key] = sample[key][:remaining]
        for key, values in self.ref_logps.items():
            sample[key] = values[row]
        return sample
    
class DataCollatorForDPODataset(object):
    """Collate examples for DPO fine-tuning."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        batch_input_ids = []
        batch_chosen_ids = []
        batch_rejected_ids = []
        batch_pixel_values = []
        batch_pixel_video_values = []
        batch_video_thw = []
        batch_image_thw = []
        batch_second_per_grid_ts = []
        batch_prompt_mm_token_type_ids = []

        for example in examples:
            keys = example.keys()
            if "pixel_values_videos" in keys:
                batch_pixel_video_values.append(example["pixel_values_videos"])
                batch_video_thw.append(example["video_grid_thw"])
            elif "pixel_values" in keys:
                batch_pixel_values.append(example["pixel_values"])
                batch_image_thw.append(example["image_grid_thw"])
            
            batch_input_ids.append(example["prompt_input_ids"])
            batch_prompt_mm_token_type_ids.append(example["prompt_mm_token_type_ids"])
            batch_chosen_ids.append(example["chosen_input_ids"])
            batch_rejected_ids.append(example["rejected_input_ids"])

            if "second_per_grid_ts" in keys:
                batch_second_per_grid_ts.extend(example["second_per_grid_ts"])

        prompt_input_ids = pad_sequence(
            batch_input_ids, padding_side='left', padding_value=self.pad_token_id
        )
        prompt_mm_token_type_ids = pad_sequence(
            batch_prompt_mm_token_type_ids, padding_side='left', padding_value=0
        )

        chosen = pad_sequence(batch_chosen_ids, padding_side='right', padding_value=self.pad_token_id)
        rejected = pad_sequence(batch_rejected_ids, padding_side='right', padding_value=self.pad_token_id)

        # torch.argmax used in `trl.trainer.utils.flush_left` does not accept bool tensors on some torch versions
        # (e.g., torch==2.1); keep masks int to stay compatible.
        prompt_attention_mask = padding_mask(batch_input_ids, "left").long()
        chosen_attention_mask = padding_mask(batch_chosen_ids).long()
        rejected_attention_mask = padding_mask(batch_rejected_ids).long()


        data_dict = {
            'prompt_input_ids': prompt_input_ids,
            'prompt_attention_mask': prompt_attention_mask,
            'prompt_mm_token_type_ids': prompt_mm_token_type_ids,
            'chosen_input_ids': chosen,
            'chosen_attention_mask': chosen_attention_mask,
            'rejected_input_ids': rejected,
            'rejected_attention_mask': rejected_attention_mask,
        }

        if len(batch_pixel_values) > 0:
            pixel_values = torch.cat(batch_pixel_values, dim=0)
            image_thw = torch.cat(batch_image_thw, dim=0)
            data_dict["pixel_values"] = pixel_values
            data_dict["image_grid_thw"] = image_thw

        if len(batch_pixel_video_values) > 0:
            pixel_video_values = torch.cat(batch_pixel_video_values, dim=0)
            video_thw = torch.cat(batch_video_thw, dim=0)
            data_dict["pixel_values_videos"] = pixel_video_values
            data_dict["video_grid_thw"] = video_thw

        if len(batch_second_per_grid_ts) > 0:
            data_dict["second_per_grid_ts"] = batch_second_per_grid_ts

        for key in ("ref_chosen_logps", "ref_rejected_logps"):
            if key in examples[0]:
                data_dict[key] = torch.stack([example[key] for example in examples])
        return data_dict
    
def make_dpo_data_module(model_id, processor, data_args):
    """Make dataset and collator for DPO fine-tuning."""
    dpo_dataset = DPODataset(
        data_path=data_args.data_path, processor=processor, data_args=data_args, model_id=model_id
    )
    data_collator = DataCollatorForDPODataset(pad_token_id=processor.tokenizer.pad_token_id)

    eval_dataset = None
    if data_args.eval_path:
        eval_args = copy.copy(data_args)
        eval_args.image_folder = data_args.eval_image_folder or data_args.image_folder
        eval_dataset = DPODataset(
            data_path=data_args.eval_path, processor=processor, data_args=eval_args, model_id=model_id
        )
    return dict(train_dataset=dpo_dataset,
                eval_dataset=eval_dataset,
                data_collator=data_collator)
