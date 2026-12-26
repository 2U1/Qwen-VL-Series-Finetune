"""Isolate assistant-only logits on one synthetic Qwen2.5-VL training batch."""

from statistics import median
from time import perf_counter

import torch
from transformers import AutoModelForImageTextToText

from conftest import tiny_config
from trainer.sft_trainer import assistant_logits_inputs


def main():
    torch.manual_seed(10)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageTextToText.from_config(tiny_config("qwen2_5_vl", 32768)).train().to(device)
    ids = torch.randint(5, 100, (2, 512), device=device)
    ids[:, 1] = 122
    ids[:, 2:258] = 120
    ids[:, 258] = 123
    labels = ids.clone()
    labels[:, :480] = -100
    batch = dict(
        input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids), mm_token_type_ids=ids.eq(120).long(),
        pixel_values=torch.randn(2048, 96, device=device), image_grid_thw=torch.tensor([[1, 32, 32]] * 2, device=device),
    )
    times = {False: [], True: []}
    losses, sizes, peaks = {}, {}, {}
    for iteration in range(10):
        for sparse in ([False, True] if iteration % 2 else [True, False]):
            model.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            out = model(**(assistant_logits_inputs(batch) if sparse else batch))
            out.loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peaks[sparse] = torch.cuda.max_memory_allocated() / 2**20
            if iteration >= 2:
                times[sparse].append((perf_counter() - start) * 1000)
            sizes[sparse] = out.logits.numel() * out.logits.element_size() / 2**20
            losses[sparse] = out.loss.detach()
            del out
    torch.testing.assert_close(losses[True], losses[False])
    for mode, values in times.items():
        print(f"{device} assistant_only_logits={mode} loss={losses[mode].item():.6f} "
              f"logits={sizes[mode]:.1f} MiB median={median(values):.2f} ms"
              + (f" peak_allocated={peaks[mode]:.1f} MiB" if mode in peaks else ""))


if __name__ == "__main__":
    main()
