import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import gradio as gr
from transformers import TextIteratorStreamer

from utils import get_model_name_from_path, load_pretrained_model


def _file_part(item):
    if isinstance(item, dict):
        item = item.get("file", item)
    path = item["path"] if isinstance(item, dict) else str(item)
    kind = "video" if path.lower().endswith((".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv", ".webm", ".mpeg")) else "image"
    return {"type": kind, kind: path}


def conversation_from_gradio(message, history):
    """Accept both Gradio's normalized history and newly submitted files."""
    conversation = []
    for turn in history:
        content = turn["content"]
        parts = []
        for item in content if isinstance(content, list) else [content]:
            if isinstance(item, str):
                parts.append({"type": "text", "text": item})
            elif item.get("type") == "text":
                parts.append({"type": "text", "text": item["text"]})
            else:
                parts.append(_file_part(item))
        conversation.append({"role": turn["role"], "content": parts})
    current = [_file_part(item) for item in message.get("files", [])]
    if message.get("text"):
        current.append({"type": "text", "text": message["text"]})
    conversation.append({"role": "user", "content": current})
    return conversation


def bot_streaming(message, history, *, processor, model, generation_args):
    inputs = processor.apply_chat_template(
        conversation_from_gradio(message, history), add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    streamer = TextIteratorStreamer(
        processor.tokenizer, skip_special_tokens=True, skip_prompt=True, clean_up_tokenization_spaces=False,
    )

    def generate():
        try:
            model.generate(**inputs, streamer=streamer, **generation_args)
        except Exception:
            # Unblock the consumer if generation failed before streamer.end().
            streamer.end()
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(generate)
        buffer = ""
        for text in streamer:
            buffer += text
            yield buffer
        job.result()


def build_demo(args):
    name = get_model_name_from_path(args.model_path)
    processor, model = load_pretrained_model(
        model_base=args.model_base, model_path=args.model_path, model_name=name,
        device_map=args.device, device=args.device, load_4bit=args.load_4bit, load_8bit=args.load_8bit,
        use_flash_attn=not args.disable_flash_attention, trust_remote_code=args.trust_remote_code,
    )
    generation_args = dict(
        max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0,
        repetition_penalty=args.repetition_penalty,
    )
    if args.temperature > 0:
        generation_args["temperature"] = args.temperature
    return gr.ChatInterface(
        fn=partial(bot_streaming, processor=processor, model=model.eval(), generation_args=generation_args),
        title=name, multimodal=True, api_visibility="private",
        textbox=gr.MultimodalTextbox(file_types=["image", "video"], placeholder="Enter a message or upload a file"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--disable_flash_attention", action="store_true")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    build_demo(args).queue(api_open=False).launch(debug=args.debug, share=False, server_name="0.0.0.0")
