import argparse
import json
from pathlib import Path

from safetensors import safe_open

from utils import get_model_name_from_path, load_pretrained_model


def _base_checkpoint_shards(base_path: Path):
    index_path = base_path / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        return sorted({base_path / name for name in weight_map.values()})
    return sorted(base_path.glob("model*.safetensors"))


def collect_base_only_tensors(model_base, model):
    """Preserve ignored multi-token prediction heads when merging a local base.

    Transformers unpacks experts and PLE shards on save. Comparing on-disk
    keys with model.state_dict() would recopy the original, untrained tensors
    and could put the entire expert bank in host RAM twice.
    """
    if model.config.model_type not in {"qwen3_5", "qwen3_5_moe", "qwen4_moe"}:
        return {}
    base_path = Path(model_base)
    if not base_path.is_dir():
        print(f"Note: '{model_base}' is not a local directory; skipping the base-only weight check.")
        return {}

    extra = {}
    for shard in _base_checkpoint_shards(base_path):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("mtp."):
                    extra[key] = handle.get_tensor(key)
    return extra


def merge_lora(args):
    model_name = get_model_name_from_path(args.model_path)
    processor, model = load_pretrained_model(model_path=args.model_path, model_base=args.model_base,
                                             model_name=model_name, device_map='cpu',
                                             trust_remote_code=args.trust_remote_code)

    state_dict = model.state_dict()
    base_only = collect_base_only_tensors(args.model_base, model)
    if base_only:
        # The model is loaded in a fixed dtype, so the rest of the checkpoint may not be in
        # the base checkpoint's dtype any more. Match it, otherwise the output is a
        # mixed-dtype file that disagrees with its own config.
        target_dtype = next((t.dtype for t in state_dict.values() if t.is_floating_point()), None)
        if target_dtype is not None:
            base_only = {k: (v.to(target_dtype) if v.is_floating_point() else v)
                         for k, v in base_only.items()}
        prefixes = sorted({key.split('.', 1)[0] for key in base_only})
        print(f"Preserving {len(base_only)} tensor(s) that exist only in the base checkpoint "
              f"(top-level prefixes: {prefixes}).")
        state_dict.update(base_only)

    model.save_pretrained(args.save_model_path, state_dict=state_dict,
                          safe_serialization=args.safe_serialization)
    processor.save_pretrained(args.save_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, required=True)
    parser.add_argument("--save-model-path", type=str, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--safe-serialization", action='store_true')

    args = parser.parse_args()

    merge_lora(args)
