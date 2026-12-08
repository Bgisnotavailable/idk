"""Generate pixel-matrix JavaScript with the base Qwen model and/or a LoRA adapter."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from pixel_lora import MODEL_ID, PROMPT_PREFIX, SYSTEM_PROMPT
from pixel_lora.common import iter_jsonl, json_line, record_caption, resolve_path, stable_hash


def iter_prompts(prompt: str | None, prompts_path: Path | None, limit: int):
    if prompt is not None:
        yield {"id": "prompt-0", "prompt": prompt}
        return
    if prompts_path is None:
        raise ValueError("Supply --prompt or --prompts")
    count = 0
    for record, reference in iter_jsonl([prompts_path]):
        if count >= limit:
            break
        if record is None:
            raise ValueError(f"Invalid prompt record: {reference}")
        caption = record.get("prompt")
        if caption is None and "messages" in record:
            caption = record_caption(record)
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Missing natural-language prompt at {reference}")
        item = {"id": str(record.get("id", record.get("example_id", f"prompt-{count}"))), "prompt": caption}
        for key in ("image", "rgba_sha256", "width", "height", "group_id", "source_dataset"):
            if key in record:
                item[key] = record[key]
        yield item
        count += 1


def generate(arguments) -> None:
    if arguments.max_new_tokens <= 0 or arguments.context_length < 128:
        raise ValueError("Generation token limits must be positive")
    adapter = resolve_path(arguments.adapter) if arguments.adapter else None
    if arguments.mode != "base" and (adapter is None or not (adapter / "adapter_config.json").exists()):
        raise ValueError("Fine-tuned inference requires an exported LoRA adapter directory")
    metadata = {}
    if adapter:
        metadata_path = adapter / "pixel_lora.json"
        if not metadata_path.exists():
            raise ValueError("Adapter is missing pixel_lora.json provenance and chat-template settings")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["configuration"]["model_id"] != MODEL_ID:
            raise ValueError("Adapter was not trained for the configured Qwen model")
    system_prompt = metadata.get("system_prompt", SYSTEM_PROMPT)
    output = resolve_path(arguments.output)
    if output.exists():
        raise ValueError(f"Output already exists; choose a new filename: {output}")
    prompts_path = resolve_path(arguments.prompts) if arguments.prompts else None
    modes = ["base", "finetuned"] if arguments.mode == "both" else [arguments.mode]
    # Validate prompt structure before loading a model; iterate again per mode.
    if not next(iter(iter_prompts(arguments.prompt, prompts_path, arguments.limit)), None):
        raise ValueError("No prompts provided")
    from pixel_lora.tokenization import tokenizer_fingerprint
    for mode in modes:
        tokenizer_fingerprint(adapter if mode == "finetuned" else resolve_path(arguments.tokenizer_dir))
    from pixel_lora.modeling import ensure_matching_vocabulary, load_quantized_model

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for mode in modes:
            model_path = MODEL_ID if mode == "base" else str(adapter)
            model, loaded_tokenizer, FastLanguageModel, torch = load_quantized_model(model_path, arguments.context_length, arguments.seed)
            from pixel_lora.tokenization import load_tokenizer
            tokenizer_folder = adapter if mode == "finetuned" else resolve_path(arguments.tokenizer_dir)
            tokenizer = load_tokenizer(tokenizer_folder)
            ensure_matching_vocabulary(tokenizer, loaded_tokenizer)
            FastLanguageModel.for_inference(model)
            eos_ids = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")})
            try:
                for item in iter_prompts(arguments.prompt, prompts_path, arguments.limit):
                    if any(marker in item["prompt"] for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
                        raise ValueError("Prompt contains reserved chat tokens")
                    messages = [{"role": "system", "content": system_prompt},
                                {"role": "user", "content": PROMPT_PREFIX + item["prompt"]}]
                    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = tokenizer(text, add_special_tokens=False, truncation=False, return_tensors="pt")
                    prompt_length = inputs["input_ids"].shape[-1]
                    if prompt_length + arguments.max_new_tokens > arguments.context_length:
                        raise ValueError(f"Prompt {item['id']} plus generation budget exceeds context; reduce the budget or increase context explicitly")
                    inputs = {name: value.to(model.device) for name, value in inputs.items()}
                    generation_seed = (arguments.seed + int(stable_hash(item["id"])[:8], 16)) % 2**31
                    torch.manual_seed(generation_seed)
                    parameters = {"max_new_tokens": arguments.max_new_tokens, "do_sample": arguments.temperature > 0,
                                  "eos_token_id": eos_ids, "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
                                  "use_cache": True}
                    if arguments.temperature > 0:
                        parameters.update(temperature=arguments.temperature, top_p=arguments.top_p)
                    with torch.inference_mode():
                        result = model.generate(**inputs, **parameters)
                    generated = result[0, prompt_length:].tolist()
                    reason = "eos" if generated and generated[-1] in eos_ids else "length_limit" if len(generated) >= arguments.max_new_tokens else "no_eos"
                    row = {**item, "model": mode, "code": tokenizer.decode(generated, skip_special_tokens=True),
                           "generated_tokens": len(generated), "prompt_tokens": prompt_length, "finish_reason": reason,
                           "seed": generation_seed, "model_id": MODEL_ID, "adapter": str(adapter) if mode == "finetuned" else None}
                    stream.write(json_line(row))
                    stream.flush()
                    print(f"{mode}: {item['id']}, {len(generated)} tokens, {reason}", flush=True)
            finally:
                del model, loaded_tokenizer, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
    print(f"Generated JavaScript (not executed): {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--prompts", help="JSONL prompts or the prepared test split")
    parser.add_argument("--mode", choices=("base", "finetuned", "both"), default="base")
    parser.add_argument("--adapter")
    parser.add_argument("--tokenizer-dir", default=".cache/tokenizers/qwen2.5-coder-7b-instruct")
    parser.add_argument("--output", default="outputs/generations.jsonl")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=3072)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--run", action="store_true", help="Explicitly allow GPU model loading and inference")
    args = parser.parse_args()
    if args.limit <= 0 or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Invalid generation settings")
    if not args.run:
        print(json.dumps({"mode": args.mode, "adapter": args.adapter, "context_length": args.context_length,
                          "max_new_tokens": args.max_new_tokens, "run": False, "weights_downloaded": False}, indent=2))
        print("Dry run only. Add --run later in a CUDA GPU environment.")
        return
    generate(args)


if __name__ == "__main__":
    main()
