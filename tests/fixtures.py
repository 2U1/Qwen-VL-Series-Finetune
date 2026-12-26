"""Create minimal offline image or MP4 inputs for all four trainers."""

import argparse
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image


def prepare_examples(directory, video):
    directory.mkdir(parents=True, exist_ok=True)
    if video:
        media = directory / "test.mp4"
        with av.open(str(media.resolve()), "w") as output:
            stream = output.add_stream("mpeg4", rate=4)
            stream.width = stream.height = 64
            stream.pix_fmt = "yuv420p"
            for i in range(8):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 25, dtype=np.uint8), format="rgb24")
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
    else:
        media = directory / "test.png"
        Image.new("RGB", (64, 64), color="green").save(media)
    kind = "video" if video else "image"
    question = f"<{kind}>\nWhat color?"
    chat = {"conversations": [{"from": "human", "value": question}, {"from": "gpt", "value": "green"}]}
    examples = {
        "sft": chat, "grpo": chat, "cls": {"prompt": "Color?", "label": "A"},
        "dpo": {"prompt": question, "chosen": "green", "rejected": "yellow"},
    }
    for task, example in examples.items():
        (directory / f"{task}.json").write_text(json.dumps([{kind: str(media.resolve()), **example}] * 2))


def prepare_ocr(directory):
    """A fixed 40 x 32 visual grid and 128 supervised tokens for Qwen2.5-VL."""
    from PIL import ImageDraw

    image = Image.new("RGB", (1120, 896), "white")
    draw = ImageDraw.Draw(image)
    line = "red green orange white purple gray brown black blue"
    for row in range(14):
        draw.text((25, 25 + row * 60), line, fill="black", font_size=28)
    path = (directory / "page.png").resolve()
    image.save(path)
    question, answer = "<image>Read text.", " ".join([line] * 14)
    turns = [{"from": "human", "value": question}, {"from": "gpt", "value": answer}]
    example = {"image": str(path), "conversations": turns}
    (directory / "sft.json").write_text(json.dumps([example] * 2))
    external = {"instruction": question, "output": answer, "images": [str(path)]}
    columns = {"prompt": "instruction", "response": "output", "images": "images"}
    (directory / "external.json").write_text(json.dumps([external] * 2))
    info = {"bench": {"file_name": "external.json", "columns": columns}}
    (directory / "dataset_info.json").write_text(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "synthetic")
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--video", action="store_true")
    kind.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    if args.ocr:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        prepare_ocr(args.output_dir)
    else:
        prepare_examples(args.output_dir, args.video)
