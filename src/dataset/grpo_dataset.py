import copy
from typing import Dict
import torch
import transformers
import ujson as json
from torch.utils.data import Dataset

from params import DataArguments

from .chat import END, chat_pairs, validate_reasoning
from .qwen4 import grpo_sample
from .data_utils import (
    load_media,
    get_qwen_multimodal_settings,
    validate_conversations,
)

class GRPODataset(Dataset):
    """Dataset for GRPO training"""

    def __init__(
        self,
        data_path: str | list,
        processor: transformers.ProcessorMixin,
        data_args: DataArguments,
        model_id,
        padding=True,
    ):
        super(GRPODataset, self).__init__()
        if isinstance(data_path, str):
            list_data_dict = json.load(open(data_path, "r"))
        else:
            list_data_dict = data_path

        self.model_id = model_id
        self.processor = processor
        self.list_data_dict = list_data_dict
        self.data_args = data_args
        self.padding = padding
        self.model_type, self.image_patch_size = get_qwen_multimodal_settings(
            self.model_id
        )
        validate_reasoning(self.processor, self.model_type, self.data_args)

    def __len__(self):
        return len(self.list_data_dict)
    
    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        validate_conversations(sources, i)

        processor = self.processor
        images, videos = load_media(sources, self.data_args, self.image_patch_size)
        is_video = videos is not None

        if self.model_type == "qwen4_moe":
            data_dict = grpo_sample(processor, sources, self.data_args)
        else:
            pairs = chat_pairs(processor, self.model_type, self.data_args, sources["conversations"], is_video)
            history = "".join(prompt + response for prompt, response in pairs[:-1])
            prompt, response = pairs[-1]
            data_dict = dict(prompt=history + prompt, assistant=response.removesuffix(END))

        # Only include images/videos keys when they have actual data
        if images is not None:
            data_dict["images"] = images
        if videos is not None:
            data_dict["videos"] = videos

        return data_dict
    
def make_grpo_data_module(model_id, processor, data_args):
    """Make dataset and collator for supervised fine-tuning."""
    grpo_dataset = GRPODataset(
        data_path=data_args.data_path, processor=processor, data_args=data_args, model_id=model_id
    )

    eval_dataset = None
    if data_args.eval_path:
        eval_args = copy.copy(data_args)
        eval_args.image_folder = data_args.eval_image_folder or data_args.image_folder
        eval_dataset = GRPODataset(
            data_path=data_args.eval_path, processor=processor, data_args=eval_args, model_id=model_id
        )
    return dict(train_dataset=grpo_dataset,
                eval_dataset=eval_dataset)
