# Fine-tuning Qwen-VL Series

Fine-tune Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen3.6, Qwen3.8 and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B) with Hugging Face Transformers. The repository supports supervised fine-tuning (SFT), classification, direct preference optimization (DPO) and group relative policy optimization (GRPO).

## Other projects

**[[Phi3-Vision Finetuning]](https://github.com/2U1/Phi3-Vision-Finetune)**<br>
**[[Llama3.2-Vision Finetuning]](https://github.com/2U1/Llama3.2-Vision-Ft)**<br>
**[[Molmo Finetune]](https://github.com/2U1/Molmo-Finetune)**<br>
**[[Pixtral Finetune]](https://github.com/2U1/Pixtral-Finetune)**<br>
**[[SmolVLM Finetune]](https://github.com/2U1/SmolVLM-Finetune)**<br>
**[[Gemma3 Finetune]](https://github.com/2U1/Gemma3-Finetune)**

## Update

- [2026/12/26] 🔥**Support Qwen4, template-aware reasoning history, and distributed vision LoRA checks on the shared Transformers 5.26 stack.**
- [2026/05/18] Upgrade to `liger_kernel==0.8.0`.
- [2026/03/07] 🔥**Supports reasoning mode training for Qwen3-VL and Qwen3.5**
- [2026/03/07] 🔥**Supports Qwen3.5 Series.**
- [2026/03/07] Supports Qwen3-VL classification
- [2026/03/07] Update codebase to `transformers==5.3.0`
- [2025/11/28] 🔥**Supports video training with DPO and GRPO.**
- [2025/11/27] 🔥**Supports Qwen3-VL-MoE**
- [2025/11/26] Update support for liger-kernel in Qwen3-VL.
- [2025/10/16] 🔥**Supports Qwen3-VL(non-moe)**
- [2025/08/21] Add option for using 2-layer mlp for classification.
- [2025/08/21] Add option for unfreeze only few layers for llm and vision tower.
- [2025/08/08] 🔥Monkey patch Qwen2.5-VL's window attention and forward for using less memory and speedups.
- [2025/07/25] Updated Classification training script.
- [2025/05/29] 🔥Supports GRPO training.
- [2025/04/16] 🔥Supports DPO training.
- [2025/03/04] Add Option for using liger kernel.
- [2025/02/18] 🔥Supports mixed-modality dataset with zero3.
- [2025/02/05] Fixed code for properly use image.
- [2025/02/03] Support Liger-kernel for Qwen2.5-VL.
- [2025/02/03] 🔥Supports Qwen2.5-VL.
- [2025/01/24] Add option for using DoRA.
- [2025/01/24] Fix error in LoRA training.
- [2025/01/18] 🔥Supports mixed-modality data.
- [2024/09/12] 🔥Now the model is trained using [Liger-Kernel](https://github.com/linkedin/Liger-Kernel).
- [2024/09/11] Supports setting different learning rates to projector and vision model.
- [2024/09/11] 🔥Supports multi-image and video training.

## Table of Contents

- [Installation](#installation)
- [Training scripts](#training-scripts)
- [Dataset preparation](#dataset-preparation)
- [Reasoning format](#reasoning-format)
- [Training notes](#training-notes)
- [Evaluation and checkpoints](#evaluation-and-checkpoints)
- [Merge LoRA weights](#merge-lora-weights)
- [Inference](#inference)
- [Validation](#validation)
- [Troubleshooting](#troubleshooting)

## Installation

Use a fresh **Python 3.11** environment on Linux x86-64 with an NVIDIA driver compatible with CUDA 12.8. Run commands from the repository root. All model families use the same [requirements](requirements.txt). An older [Docker image](https://hub.docker.com/repository/docker/john119/vlm/general) may need its packages updated.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

Alternatively, `conda env create -f environment.yaml` installs the same requirements. Activate it with `conda activate train`.

| Component                                                                        | Version                  | Purpose                                                      |
| -------------------------------------------------------------------------------- | ------------------------ | ------------------------------------------------------------ |
| PyTorch / Triton                                                                 | 2.8.0 / 3.4.0            | CUDA training                                                |
| Transformers                                                                     | 5.26.0                   | Native multimodal models, including `qwen4_moe`              |
| PEFT / Accelerate / DeepSpeed                                                    | 0.22.0 / 1.16.0 / 0.20.4 | Adapters and distributed training                            |
| [TRL](https://pypi.org/project/trl/0.26.2/)                                      | 0.26.2                   | Pinned for multimodal DPO, GRPO and the Liger loss interface |
| [Liger Kernel](https://pypi.org/project/liger-kernel/0.8.7/)                     | 0.8.7                    | Optional optimized operations on supported architectures     |
| [Flash Linear Attention](https://pypi.org/project/flash-linear-attention/0.5.2/) | 0.5.2                    | Gated DeltaNet on compatible GPUs                            |

Flash Attention 2 is optional. For Qwen2-VL, Qwen2.5-VL and Qwen3-VL, install it after PyTorch with `python -m pip install flash-attn --no-build-isolation` or set `--disable_flash_attn2 True` to use SDPA. The Qwen3.5 family and Qwen4 select SDPA automatically for full attention. Linear attention uses a separate kernel. Transformers can fall back to PyTorch on unsupported devices. A `causal_conv1d` fallback warning concerns a separate optional convolution kernel.

## Training scripts

Set your model, paths, GPU count, batch size and output directory in the example you use. The effective batch size for SFT is `per_device_train_batch_size × number of GPUs × gradient_accumulation_steps`. Use one output directory per experiment. Existing `checkpoint-*` directories trigger automatic resume.

| Goal                     | Command                                | What trains in the example                            |
| ------------------------ | -------------------------------------- | ----------------------------------------------------- |
| Full SFT                 | `bash scripts/finetune.sh`             | Language, vision and merger                           |
| Language LoRA            | `bash scripts/finetune_lora.sh`        | Language adapters plus full vision and merger weights |
| Language and vision LoRA | `bash scripts/finetune_lora_vision.sh` | Adapters on both towers and the merger                |
| Video SFT                | `bash scripts/finetune_video.sh`       | Full model, sampled video frames                      |
| DPO                      | `bash scripts/finetune_dpo.sh`         | Preference pairs                                      |
| GRPO                     | `bash scripts/finetune_grpo.sh`        | Vision and merger, with a frozen language model       |
| Classification           | `bash scripts/finetune_cls.sh`         | Vision, merger and classification head                |

### Qwen4

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses the native [Transformers backbone](https://huggingface.co/docs/transformers/model_doc/qwen4_moe) and a custom [tokenizer and processor](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md). Review the checkpoint's Python files before opting in. The Qwen4 example passes `--trust_remote_code True`. Other scripts leave it off. For reproducible runs use a reviewed local snapshot as `--model_id`.

```bash
bash scripts/finetune_qwen4.sh train.json /datasets/media \
    --eval_path eval.json --eval_strategy steps --eval_steps 100 \
    --enable_reasoning True --preserve_thinking True
```

The example uses BF16 LoRA, ZeRO-3 CPU offload, a microbatch of one and a 4,096-token cap. Budget for the full resident or sharded weights, including the large PLE n-gram embeddings, even though only a fraction of MoE parameters activate per token. There is no single-GPU fit guarantee. The n-gram table is excluded from LoRA. The QSA indexer produces discrete top-k indices and has no gradient from the training objectives here, so it stays frozen. FP8 training has not been validated.

Qwen4 expects token IDs from the official encoder. SFT uses its assistant label mask, DPO shares one tokenized prompt across candidates, and GRPO preserves the token IDs through generation. Decoding and re-tokenizing the prompt can reinterpret user text as control tokens.

## Dataset preparation

Use a JSON array. Relative media paths resolve against `--image_folder`. Use one `<image>` or `<video>` marker per file in user turns, in file order. A batch can mix text, image and video rows. Keep images and videos in separate rows. Omit media fields for text-only rows. Use `--preserve_media_token_whitespace True` to keep newlines around media markers.

### SFT and GRPO

```json
[
  {
    "image": ["left.png", "right.png"],
    "conversations": [
      {
        "from": "human",
        "value": "Left <image>\nRight <image>\nWhich one is brighter?"
      },
      { "from": "gpt", "value": "The left image." },
      { "from": "human", "value": "What color is the sky there?" },
      { "from": "gpt", "value": "Blue." }
    ]
  },
  {
    "video": "clip.mp4",
    "conversations": [
      { "from": "human", "value": "<video>\nWhat happens at the end?" },
      { "from": "gpt", "value": "The train stops." }
    ]
  },
  {
    "conversations": [
      { "from": "human", "value": "What is 2 + 3?" },
      { "from": "gpt", "value": "5" }
    ]
  }
]
```

SFT supervises the assistant portions of the rendered conversation. GRPO uses the last assistant turn as the reference and includes earlier turns in the prompt. Edit [reward functions](src/train/reward_funcs.py) to suit your output format. The trainer discovers functions ending in `_reward`. Check that rewards vary within each group. Choose `--num_generations` so it divides the generation batch size. Use the Transformers generation backend for multimodal GRPO.

The example accumulates two microbatches so a single GPU can generate a pair. The default generation batch size is `per_device_train_batch_size × GPU count × gradient_accumulation_steps`. For evaluation, `per_device_eval_batch_size × GPU count` must be divisible by `--num_generations_eval`, which defaults to `--num_generations`. Setting `--beta 0` skips the reference pass and removes the KL penalty. With full weights this also avoids loading a second model.

### DPO

```json
[
  {
    "image": "station.jpg",
    "prompt": "<image>\nWhich vehicle is visible?",
    "chosen": "A train.",
    "rejected": "A bicycle."
  }
]
```

Set `--dpo_loss sigmoid` and tune `--beta`. With ZeRO-2 or a single device, `--precompute_ref_log_probs True` caches one pair of reference scores per row. Use `False` with ZeRO-3. Full DPO otherwise loads a second model. PEFT normally evaluates the reference with adapters disabled. If you also train full modules, those weights are shared with that reference.

### Classification

```json
[
  { "image": "station.jpg", "prompt": "Is a vehicle visible?", "label": "A" },
  { "video": "park.mp4", "prompt": "Is a vehicle visible?", "label": "B" }
]
```

Use `--label_map_path /path/to/label_map.json` for a JSON mapping from class names to zero-based IDs. Alternatively, edit `CLASS_2_ID` and the fallback `USER_MESSAGE` in [cls_dataset.py](src/dataset/cls_dataset.py). Set `--num_labels` to match the mapping. The head pools the last valid token. Use `--mlp_head_dim` and `--mlp_head_dropout` to add a hidden layer. Choose `cross_entropy`, `focal_loss`, `class_balanced_cross_entropy` or `class_balanced_focal_loss` with `--loss_type`. Focal loss accepts `--focal_alpha` and `--focal_gamma`. Class balancing accepts `--class_balanced_beta`. The example monitors `eval_f1`. Set `--early_stopping_patience` and `--early_stopping_threshold` to enable early stopping.

## Reasoning format

Use `--enable_reasoning True` to read an assistant's `reasoning` or `reasoning_content` field. Keep the answer in `value`. The processor adds the thinking delimiters. DPO takes `chosen_reasoning` and `rejected_reasoning` together or neither. Both candidates must have identical prompts.

```json
[
  {
    "conversations": [
      { "from": "human", "value": "What is 3 times 4?" },
      {
        "from": "gpt",
        "reasoning": "Three groups of four make twelve.",
        "value": "12"
      },
      { "from": "human", "value": "Add 1." },
      { "from": "gpt", "reasoning": "12 + 1 = 13.", "value": "13" }
    ]
  }
]
```

`--preserve_thinking` controls **earlier** assistant traces. Omit it to follow the checkpoint. In the example, the first answer stays in the context whichever policy is used. Its reasoning only appears in the input and SFT labels if the template keeps it. The last trace is never included in the GRPO prompt. The inference template should use the same settings.

| Checkpoint                                                                           | Structured reasoning                     | Earlier traces by default | Overrides                                                          |
| ------------------------------------------------------------------------------------ | ---------------------------------------- | ------------------------- | ------------------------------------------------------------------ |
| Qwen2-VL, Qwen2.5-VL, Qwen3-VL Instruct                                              | Disabled                                 | —                         | Leave `--enable_reasoning False`                                   |
| [Qwen3-VL Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking)                | Required per assistant turn when enabled | Removed                   | No preservation switch                                             |
| [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/chat_template.jinja)    | Optional                                 | Removed                   | No preservation switch in the original template                    |
| [Qwen3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) | Optional                                 | Removed                   | `--preserve_thinking True`                                         |
| [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B)                                   | Optional                                 | Kept                      | `--preserve_thinking False`, `--reasoning_effort low/medium/xhigh` |
| [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B)                                   | Optional                                 | Kept                      | `--preserve_thinking False`, `--reasoning_effort low/high/xhigh`   |

Qwen3.6 and Qwen3.8 use Qwen3.5 model types. Their templates determine the history policy and effort instructions. Choose one effort value. An absent trace on the final assistant turn selects the non-thinking prompt for optional-reasoning checkpoints. Keep `--enable_reasoning False` for datasets without structured traces. Unsupported preservation and effort requests raise an error.

## Training notes

### LoRA, checkpointing and distributed training

- Use `--lora_enable True --freeze_llm True` for language adapters. For a fully frozen vision branch, also set `--freeze_vision_tower True --freeze_merger True --vision_lora False`.
- Vision adapters require `--vision_lora True --freeze_vision_tower True`. With `--freeze_merger True` the merger base stays frozen and can take adapters. Exclude `merger` in `--lora_namespan_exclude` to freeze it completely. With `--freeze_merger False` the merger trains in full and skips LoRA. The same rule applies to DeepStack mergers.
- The examples exclude `lm_head` and `embed_tokens`. Set `--lora_rank`, `--lora_alpha`, `--lora_dropout` and optionally `--use_dora True`. `--num_lora_modules` limits targets from the end of the module list. Excluding all vision blocks while requesting vision LoRA is an error.
- Use `--unfreeze_topk_llm` or `--unfreeze_topk_vision` with the corresponding tower frozen to train selected upper layers. Separate rates are available through `--vision_lr`, `--merger_lr` and `--head_lr` for the classification head.
- For 4/8-bit training, freeze the vision tower and leave vision LoRA and top-k vision training off. Use 16-bit weights to train vision blocks.
- Use `--activation_checkpointing True`. The default for vision LoRA uses non-reentrant checkpointing outside ZeRO-3. ZeRO-3 defaults to reentrant checkpointing and supplies gradient-bearing patch embeddings to frozen vision blocks. GRPO restores the same settings after generation. Use `--warmup_steps 0.03` for a 3% warmup.
- A distributed batch runs the vision tower once per rank, combining image and video patches. A text-only rank uses one spatial merge group and contributes zero vision gradient locally. Single-device text and cached decode skip that extra forward.

### Memory and kernels

SFT enables `--assistant_only_logits True`. The language head projects only hidden states that predict supervised tokens. This reduces logits memory in proportion to the number of ignored prompt and padding positions. The transformer still processes the full input. Use `--assistant_only_logits False` for an A/B run. Match the model, data order, expanded visual tokens, microbatch, effective batch, precision, attention backend, optimizer, offload, checkpointing and save schedule when comparing with LLaMA-Factory. Compare peak GPU allocation and tokens per second after warmup.

`--use_liger_kernel True` enables compatible operations on Qwen2-VL through Qwen3.5-based architectures. The native generation forward and rotary positions are retained. This avoids replacing the Transformers 5.26 cache API and sparse loss. Qwen4, quantized training, classification and multimodal DPO use the native path. ZeRO-3 GRPO also uses native loss because a fused loss can access a partitioned output weight outside its forward. For supported ZeRO-2 GRPO runs, `--liger_grpo_loss_type` can override the Liger loss.

### Image and video budgets

Use `--image_min_pixels`, `--image_max_pixels`, `--video_min_pixels` and `--video_max_pixels`. Approximate one merged spatial token as `28 × 28` pixels on Qwen2/2.5-VL and `32 × 32` on Qwen3-VL and later. Set both resized dimensions if you need a fixed resolution, e.g. `--image_resized_width 448 --image_resized_height 448`. For videos, choose one of `--fps` or `--nframes`. Each video's sampled timestamps are passed separately.

`--max_seq_length` defaults to 32,768 for SFT, DPO and classification. It applies after visual expansion. SFT and classification can trim trailing text. Truncation that would orphan media or remove all SFT targets fails with the row index. DPO preserves the prompt and caps each completion. GRPO uses `--max_prompt_length` and `--max_completion_length`. Reduce the media budget or raise the prompt limit if the expanded prompt is too long.

## Evaluation and checkpoints

Use `--eval_path eval.json --eval_strategy steps --eval_steps 100`. `--eval_image_folder` defaults to the training media directory. Set `--logging_steps 1 --report_to tensorboard` and run `tensorboard --logdir output` with TensorBoard installed. For SFT loss only, no metrics callback is required.

For SFT generation metrics, pass a callback like this to `QwenSFTTrainer(compute_metrics=compute_metrics, ...)` in [train_sft.py](src/train/train_sft.py) and set `--prediction_loss_only False --generation_max_new_tokens 128`. Evaluation generates the final assistant response in each conversation.

```python
def compute_metrics(pred):
    matches = [a.strip() == b.strip() for a, b in zip(pred.predictions, pred.references, strict=True)]
    return {"exact_match": sum(matches) / len(matches)}
```

Set `--save_strategy steps --save_steps 200 --save_total_limit 3` for resumable checkpoints. Use `--resume_from_checkpoint output/run/checkpoint-200` to choose one explicitly. Keep `non_lora_state_dict.bin` with the adapter. It holds fully trained weights such as the merger. For DeepSpeed resume, also retain the optimizer and rank shards.

## Merge LoRA weights

For generation adapters use [merge_lora.sh](scripts/merge_lora.sh) or run the following from the repository root. Pass `--trust-remote-code` for a reviewed Qwen4 processor. A local base checkpoint allows the merge to retain ignored `mtp.*` weights.

```bash
PYTHONPATH=src python src/merge_lora_weights.py \
    --model-path output/qwen4_lora \
    --model-base /models/Qwen4-35B-A3B \
    --save-model-path output/qwen4_merged \
    --trust-remote-code --safe-serialization
```

## Inference

The optional Gradio demo accepts a full or merged generation checkpoint. Install the tested optional UI with `python -m pip install gradio==6.34.0`. For Qwen4 add `--trust-remote-code` after reviewing the processor code.

```bash
PYTHONPATH=src python -m serve.app --model-path /path/to/merged --disable_flash_attention
```

## Validation

See the [test guide](tests/README.md) for offline checks, sample data preparation, performance comparisons and two-GPU ZeRO-3 validation. The examples in [scripts](scripts) use your own data. All test launchers and dataset generators live in [tests](tests).

## Troubleshooting

| Symptom                                       | What to check                                                                                                                                                                                                                            |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| No vision gradients                           | Test a batch with an image or video. Check `visual.blocks.0.attn.qkv.lora_B` after backward. A newly initialized LoRA A can have a zero gradient on the first step. ZeRO partitions gradients, so use `safe_get_full_grad` collectively. |
| ZeRO-3 recomputation reports a shape of `[0]` | Remove overrides that force non-reentrant checkpointing. Reproduce with the two-rank test above. Try `scripts/zero2.json` if the model fits and isolate Liger with `--use_liger_kernel False`.                                           |
| Visual token count mismatch                   | Match file order and placeholders in user turns, then check the expanded length. Keep the checkpoint's original processor files.                                                                                                         |
| Slow training or OOM                          | Inspect expanded lengths, reduce the microbatch and visual budget, and check kernel warnings. CPU offload trades GPU memory for host memory and transfers.                                                                               |
| cuDNN symbol errors                           | Check whether `LD_LIBRARY_PATH` loads an incompatible system cuDNN ahead of the PyTorch package.                                                                                                                                         |

## License

This project is licensed under the Apache-2.0 License. See the [LICENSE](LICENSE) file for details.

## Citation

If you find this repository useful in your project, please consider giving a :star: and citing:

```bibtex
@misc{Qwen2-VL-Finetuning,
  author = {Yuwon Lee},
  title = {Qwen2-VL-Finetune},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/2U1/Qwen2-VL-Finetune}
}
```

## Acknowledgement

This project is based on

- [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT): An amazing open-source project of LMM.
- [Mipha](https://github.com/zhuyiche/llava-phi): Open-source projcet of SMM with amazing capabilites.
- [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct): Awesome pretrained MLLM based on Qwen2.
- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel): Collection of Tirton kernels designed specifically for LLM training.
- [VLM-R1](https://github.com/om-ai-lab/VLM-R1): Open-source project of Reinforcement Learning with VLMs.
