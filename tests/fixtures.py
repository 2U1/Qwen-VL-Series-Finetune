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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "synthetic")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    prepare_examples(args.output_dir, args.video)
