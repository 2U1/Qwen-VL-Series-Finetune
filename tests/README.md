# Testing Qwen-VL training

Run commands from the repository root after installing [the shared dependencies](../README.md#installation) and `python -m pip install pytest`. Test data stays in `tests/data/` or a temporary directory. Test training jobs write to a fresh `tests/.runs/` subdirectory. Both repository directories are ignored by Git. The public [training examples](../scripts) are independent of these fixtures.

## Offline checks

```bash
bash tests/scripts/run_cpu.sh
bash tests/scripts/run_distributed.sh
python tests/benchmark_sft.py
```

- The CPU suite checks all seven native model types, causal loss and gradient equivalence, LoRA with both forms of checkpointing, cached decoding, mixed media, history policies, and the expanded arguments in the public Bash scripts. The GRPO video test runs TRL's Liger dispatch with a PyTorch stand-in for the fused loss. It verifies gradient flow through the vision tower. The CUDA kernel itself requires a GPU run.
- The distributed check alternates text and image rows across two Gloo processes. Both ranks must see a finite, nonzero gradient for the first visual attention adapter after reduction on both steps.
- The benchmark compares full and supervised-position logits on the same small random Qwen2.5-VL. It uses two 512-token examples, a 32,768-token vocabulary, and 32 supervised positions per example. It alternates execution order, warms up twice, then reports median forward/backward time over eight trials. Logits alone occupy 128 MiB versus 8 MiB in FP32. CUDA runs additionally report peak PyTorch allocation. This benchmark does not measure end-to-end throughput or compare frameworks.

## Official processor checks

Use local directories with the official model configuration, tokenizer and processor files. The test creates a small random model, saves it and invokes the SFT, classification, DPO and GRPO training entry points. It runs evaluation and checkpoint saving and checks that vision LoRA B weights change. A synthetic GRPO reward supplies a nonzero learning signal. The model weights from the source directory are never loaded.

```bash
bash tests/scripts/run_cpu.sh /models/Qwen3.8-27B
bash tests/scripts/run_cpu.sh /models/Qwen4-35B-A3B --trust-remote-code
bash tests/scripts/run_cpu.sh /models/Qwen4-35B-A3B --trust-remote-code --video --lora-only
```

To compare multi-turn SFT and GRPO token IDs against the official generation template, run `python tests/check_reasoning.py /models/Qwen3.8-27B`. Use `--trust-remote-code` with a reviewed Qwen4 snapshot. The check covers the template default and both preservation settings where supported.

Only enable remote code for a reviewed local processor. For repeated runs, `python tests/processor_smoke.py` accepts the same processor path and flags and skips pytest. Video examples require an MP4 decoder.

## Sample training with weights

```bash
bash tests/scripts/train_sample.sh sft /models/small-local-checkpoint
VIDEO=1 bash tests/scripts/train_sample.sh dpo /models/small-local-checkpoint
bash tests/scripts/train_sample.sh cls /models/small-local-checkpoint
bash tests/scripts/train_sample.sh grpo /models/small-local-checkpoint
```

These commands use the supplied model weights. They generate a tiny image or video dataset and run two vision LoRA steps on CPU by default. A Hub model ID may trigger a weight download. Use a small local checkpoint for CPU runs. Any extra CLI arguments are passed through to the trainer. Each run evaluates the same examples to check the training loop. Scores do not measure generalization. With the actual GRPO reward functions, equal rewards can give zero gradients.

## CUDA and DeepSpeed

```bash
bash tests/scripts/run_distributed.sh --zero3
ZERO_STAGE=3 NUM_GPUS=2 bash tests/scripts/train_sample.sh sft /models/Qwen2.5-VL-3B-Instruct
ZERO_STAGE=2 NUM_GPUS=2 bash tests/scripts/train_sample.sh sft /models/Qwen2.5-VL-3B-Instruct --use_liger_kernel True
```

The first command uses random models with two CUDA devices and checks the gathered gradient with `safe_get_full_grad`. The other commands launch DeepSpeed with the supplied weights. Check device capacity and use a compatible BF16 setup. To compare Liger on and off, keep the ZeRO stage and all other parameters identical. For a memory baseline, use the same model, examples, precision, visual token budget, optimizer, attention backend and checkpointing configuration in each framework. Record peak memory and throughput after warmup on every rank.

## Optional dataset downloads

```bash
python tests/prepare_sample_data.py --task sft --num_samples 20
python tests/prepare_sample_data.py --task classification --num_samples 20
```

The helper streams [TextVQA](https://huggingface.co/datasets/facebook/textvqa) or [Beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans). Pick another classification dataset with `--classification_dataset`. The generated class map is passed with `--label_map_path` and the corresponding `--num_labels`. Use the paths printed by the helper as CLI arguments. No source file needs to be edited.
