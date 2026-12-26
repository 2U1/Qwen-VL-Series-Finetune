"""Render assistant spans using the checkpoint's actual history policy."""

from constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, SYSTEM_MESSAGE
from .data_utils import chat_template_uses_reasoning_prefill, llava_to_openai, use_default_system_message


ASSISTANT = DEFAULT_IM_START_TOKEN + "assistant\n"
END = DEFAULT_IM_END_TOKEN + "\n"
THINK = "<think>\n"
EMPTY_THINK = THINK + "\n</think>\n\n"


def _template(processor):
    return getattr(processor, "chat_template", None) or getattr(processor.tokenizer, "chat_template", "") or ""


def validate_reasoning(processor, model_type, args):
    if args.enable_reasoning and not chat_template_uses_reasoning_prefill(processor, model_type):
        raise ValueError(f"{model_type} requires a reasoning-capable chat template for --enable_reasoning.")
    if model_type == "qwen4_moe":
        efforts = {"low", "high", "xhigh"}
    else:
        template = _template(processor)
        if args.preserve_thinking and "preserve_thinking" not in template:
            raise ValueError("This checkpoint's template does not support --preserve_thinking True.")
        efforts = {"low", "medium", "xhigh"} if "reasoning_effort" in template else set()
    if args.reasoning_effort is not None and (not args.enable_reasoning or args.reasoning_effort not in efforts):
        raise ValueError(
            f"--reasoning_effort requires --enable_reasoning True and a supported effort. "
            f"Supported by this checkpoint: {sorted(efforts)}"
        )


def thinking_options(args, thinking):
    # Omitting preserve_thinking matters. Qwen3.6 and Qwen3.8 share the same
    # architecture but have opposite defaults in their Jinja templates.
    options = {"enable_thinking": thinking}
    if args.preserve_thinking is not None:
        options["preserve_thinking"] = args.preserve_thinking
    if thinking and args.reasoning_effort is not None:
        options["reasoning_effort"] = args.reasoning_effort
    return options


def chat_pairs(processor, model_type, args, turns, is_video):
    """Yield (masked prompt, supervised response) pairs for one conversation."""
    messages = llava_to_openai(turns, is_video=is_video, preserve_whitespace=args.preserve_media_token_whitespace)
    if model_type not in {"qwen3_5", "qwen3_5_moe"} and not args.enable_reasoning:
        # Legacy instruct datasets may use hand-written assistant formatting.
        system = ""
        if SYSTEM_MESSAGE and use_default_system_message(model_type):
            system = f"{DEFAULT_IM_START_TOKEN}system\n{SYSTEM_MESSAGE}{END}"
        pairs = []
        for user, answer in zip(messages[::2], messages[1::2], strict=True):
            prompt = f"{system}{DEFAULT_IM_START_TOKEN}user\n{user['content']}{END}{ASSISTANT}"
            pairs.append((prompt, answer["content"] + END))
            system = ""
        return pairs

    for msg in messages[1::2]:
        trace = msg.pop("reasoning", None)
        trace = trace.strip() if args.enable_reasoning and isinstance(trace, str) else ""
        if model_type.startswith("qwen3_vl") and not trace:
            raise ValueError("Qwen3-VL Thinking requires a non-empty reasoning field on every assistant turn.")
        msg["reasoning_content"] = trace
    rendered = processor.tokenizer.apply_chat_template(
        messages, chat_template=_template(processor), tokenize=False, add_generation_prompt=False,
        **thinking_options(args, bool(messages[-1]["reasoning_content"])),
    )
    # Restrict splitting to the reserved ChatML role boundaries. In particular,
    # a literal <think> in the user message is never an assistant delimiter.
    if rendered.count(ASSISTANT) != len(messages) // 2:
        raise ValueError("Unexpected ChatML assistant boundaries. Check the template and reserved tokens in the data.")
    pairs = []
    for _ in messages[1::2]:
        prefix, _, remaining = rendered.partition(ASSISTANT)
        body, end, rendered = remaining.partition(END)
        if not end:
            raise ValueError("Missing assistant end token in the rendered chat.")
        prefill = EMPTY_THINK if body.startswith(EMPTY_THINK) else THINK if body.startswith(THINK) else ""
        pairs.append((prefix + ASSISTANT + prefill, body[len(prefill):] + end))
    if rendered:
        raise ValueError("Unexpected content after the final assistant turn.")
    return pairs
