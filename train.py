"""Explicit GPU-only Qwen2.5-Coder QLoRA training; default invocation is a dry run."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import signal

from pixel_lora import MODEL_ID
from pixel_lora.common import file_sha256, iter_jsonl, read_config, resolve_path, safe_child, validate_messages, write_json


DEFAULTS = {
    "model_id": MODEL_ID, "dataset_dir": "training_data/pixel_art_qlora",
    "output_dir": "runs/qwen_pixel_art", "max_sequence_length": 4096,
    "seed": 42, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gradient_checkpointing": True, "batch_size": 1, "gradient_accumulation_steps": 16,
    "learning_rate": 0.0002, "epochs": 1.0, "max_steps": 1000,
    "warmup_ratio": .03, "weight_decay": .01, "max_grad_norm": .3,
    "lr_scheduler_type": "cosine", "optim": "adamw_8bit", "logging_steps": 10,
    "save_steps": 100, "eval_steps": 100, "save_total_limit": 3,
    "allow_limited_dataset": False,
}


def preflight(configuration: dict) -> dict:
    errors = []
    if configuration["model_id"] != MODEL_ID:
        errors.append("This configuration targets Qwen/Qwen2.5-Coder-7B-Instruct")
    if configuration["max_sequence_length"] < 128 or configuration["max_sequence_length"] % 8:
        errors.append("max_sequence_length must be a multiple of eight, at least 128")
    for name in ("lora_rank", "lora_alpha", "batch_size", "gradient_accumulation_steps", "save_steps", "eval_steps", "logging_steps", "save_total_limit"):
        if configuration[name] <= 0:
            errors.append(f"{name} must be positive")
    if configuration["learning_rate"] <= 0 or configuration["epochs"] <= 0 or configuration["max_grad_norm"] <= 0:
        errors.append("learning_rate, epochs and max_grad_norm must be positive")
    if not 0 <= configuration["warmup_ratio"] <= 1 or not 0 <= configuration["lora_dropout"] < 1 or configuration["weight_decay"] < 0:
        errors.append("Invalid warmup_ratio, lora_dropout or weight_decay")
    dataset = resolve_path(configuration["dataset_dir"])
    manifest_path = dataset / "manifest.json"
    manifest = None
    if not manifest_path.exists():
        errors.append(f"Dataset not prepared: {manifest_path}")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not manifest.get("complete") or (dataset / ".incomplete").exists():
            errors.append("Dataset preparation is incomplete")
        if not manifest.get("scan_complete") and not configuration["allow_limited_dataset"]:
            errors.append("Dataset was made with a limited input scan; set allow_limited_dataset explicitly for development")
        if manifest.get("group_leakage") is not False:
            errors.append("Dataset must declare a successful group separation check")
        if manifest.get("max_sequence_length", 0) > configuration["max_sequence_length"]:
            errors.append("Training context is smaller than preparation context; prepare a fitting subset, never truncate")
        for split in ("train", "validation", "test"):
            filename = manifest.get("split_files", {}).get(split, "")
            if not filename or not safe_child(dataset, filename).is_file() or not manifest.get("splits", {}).get(split):
                errors.append(f"Missing or empty {split} split")
    dependencies = {}
    for name in ("torch", "unsloth", "datasets", "peft"):
        specification = importlib.util.find_spec(name)
        dependencies[name] = specification is not None and specification.origin is not None
    return {"ready": not errors, "errors": errors, "cuda_probed": False, "weights_downloaded": False,
            "dependencies_installed": dependencies,
            "configuration": configuration, "dataset_manifest": manifest}


def training_signature(configuration: dict, manifest: dict) -> str:
    payload = {"configuration": configuration, "dataset_splits": manifest["split_sha256"],
               "tokenizer": manifest["tokenizer_fingerprint"], "system_prompt": manifest["system_prompt"]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def resolve_checkpoint(output: Path, requested: str) -> Path:
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt", "adapter_config.json", "adapter_model.safetensors")
    if requested == "auto":
        candidates = [item for item in output.glob("checkpoint-*") if item.name.removeprefix("checkpoint-").isdigit()]
        candidates.sort(key=lambda item: int(item.name.split("-")[-1]), reverse=True)
    else:
        candidates = [resolve_path(requested)]
    for checkpoint in candidates:
        if all((checkpoint / filename).is_file() for filename in required):
            return checkpoint
    raise ValueError("No complete FP16 optimizer checkpoint found (adapter, trainer, optimizer, scheduler, RNG and scaler are required); adapter-only export cannot resume training state")


def train(configuration: dict, resume: str | None) -> None:
    report = preflight(configuration)
    if not report["ready"]:
        raise ValueError("\n".join(report["errors"]))
    dataset_folder = resolve_path(configuration["dataset_dir"])
    manifest = report["dataset_manifest"]
    # Integrity of the selected subset is checked before requesting GPU weights.
    for split, filename in manifest["split_files"].items():
        if file_sha256(safe_child(dataset_folder, filename)) != manifest["split_sha256"][split]:
            raise ValueError(f"Prepared {split} split changed; rebuild the subset")
    from pixel_lora.tokenization import tokenizer_fingerprint
    tokenizer_folder = safe_child(dataset_folder, manifest["tokenizer_dir"])
    if tokenizer_fingerprint(tokenizer_folder) != manifest["tokenizer_fingerprint"]:
        raise ValueError("Prepared tokenizer assets changed")
    output = resolve_path(configuration["output_dir"])
    run_path = output / "run.json"
    signature = training_signature(configuration, manifest)
    checkpoint = None
    if resume:
        if not run_path.exists():
            raise ValueError("Resume requires the original run.json and an optimizer checkpoint")
        previous = json.loads(run_path.read_text())
        if previous["signature"] != signature:
            raise ValueError("Configuration, tokenizer, or dataset changed; use a new run directory")
        checkpoint = resolve_checkpoint(output, resume)
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Run directory is not empty. Use --resume auto or a new output_dir")

    from pixel_lora.modeling import ensure_matching_vocabulary, load_quantized_model
    model, model_tokenizer, FastLanguageModel, torch = load_quantized_model(configuration["model_id"], configuration["max_sequence_length"], configuration["seed"])
    from datasets import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from pixel_lora.tokenization import AssistantOnlyCollator, encode_assistant_only, load_tokenizer

    set_seed(configuration["seed"])
    tokenizer = load_tokenizer(tokenizer_folder)
    ensure_matching_vocabulary(tokenizer, model_tokenizer)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = FastLanguageModel.get_peft_model(
        model, r=configuration["lora_rank"], target_modules=configuration["target_modules"],
        lora_alpha=configuration["lora_alpha"], lora_dropout=configuration["lora_dropout"], bias="none",
        use_gradient_checkpointing="unsloth" if configuration["gradient_checkpointing"] else False,
        random_state=configuration["seed"], use_rslora=False, loftq_config=None,
    )
    if any(parameter.requires_grad and "lora_" not in name for name, parameter in model.named_parameters()):
        raise RuntimeError("Unexpected non-LoRA trainable parameter; refusing a full-model update")
    model.config.use_cache = False

    def token_rows(path: str):
        for record, reference in iter_jsonl([Path(path)]):
            if record is None:
                raise ValueError(f"Invalid prepared record: {reference}")
            messages = validate_messages(record)
            encoded = encode_assistant_only(tokenizer, messages, configuration["max_sequence_length"])
            if len(encoded["input_ids"]) != record["token_length"]:
                raise ValueError("Token length changed after preparation")
            yield encoded

    output.mkdir(parents=True, exist_ok=True)
    arrow_cache = output / "tokenized_cache"
    tokenized = {}
    for split in ("train", "validation"):
        tokenized[split] = Dataset.from_generator(
            token_rows, gen_kwargs={"path": str(safe_child(dataset_folder, manifest["split_files"][split]))},
            cache_dir=str(arrow_cache), keep_in_memory=False,
        )
    run = {"signature": signature, "configuration": configuration, "dataset_manifest_sha256": file_sha256(dataset_folder / "manifest.json"),
           "tokenizer_fingerprint": manifest["tokenizer_fingerprint"], "precision": "fp16", "quantization": "nf4_double_quant_4bit",
           "device": torch.cuda.get_device_name(), "assistant_only_loss": True, "packing": False}
    write_json(run_path, run)

    class GracefulInterrupt(TrainerCallback):
        def __init__(self):
            self.requested = False

        def request(self, signum, frame):
            self.requested = True
            print("Interrupt requested: saving a full trainer checkpoint at the next optimizer-step boundary.", flush=True)

        def on_step_end(self, args, state, control, **kwargs):
            if self.requested:
                control.should_save = True
                control.should_training_stop = True
            return control

    interrupt = GracefulInterrupt()
    arguments = TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=configuration["batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=configuration["gradient_accumulation_steps"], learning_rate=configuration["learning_rate"],
        num_train_epochs=configuration["epochs"], max_steps=configuration["max_steps"], warmup_ratio=configuration["warmup_ratio"],
        weight_decay=configuration["weight_decay"], max_grad_norm=configuration["max_grad_norm"],
        lr_scheduler_type=configuration["lr_scheduler_type"], optim=configuration["optim"],
        fp16=True, bf16=False, logging_steps=configuration["logging_steps"],
        prediction_loss_only=True,
        save_strategy="steps", save_steps=configuration["save_steps"], save_total_limit=configuration["save_total_limit"],
        eval_strategy="steps", eval_steps=configuration["eval_steps"], save_safetensors=True,
        seed=configuration["seed"], data_seed=configuration["seed"], report_to="none",
        dataloader_num_workers=0, remove_unused_columns=False, ignore_data_skip=False,
    )
    trainer = Trainer(model=model, args=arguments, train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
                      processing_class=tokenizer, data_collator=AssistantOnlyCollator(tokenizer.pad_token_id), callbacks=[interrupt])
    handlers = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    for number in handlers:
        signal.signal(number, interrupt.request)
    try:
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        trainer.save_state()
        adapter = output / "adapter"
        model.save_pretrained(str(adapter), safe_serialization=True)
        tokenizer.save_pretrained(str(adapter))
        write_json(adapter / "pixel_lora.json", {**run, "system_prompt": manifest["system_prompt"], "max_sequence_length": configuration["max_sequence_length"],
                                                 "interrupted": interrupt.requested, "global_step": trainer.state.global_step})
        print(f"LoRA adapter exported separately: {adapter}")
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_t4.json")
    parser.add_argument("--run", action="store_true", help="Explicitly allow GPU model loading and training")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", nargs="?", const="auto")
    args = parser.parse_args()
    if args.run and args.dry_run:
        parser.error("Choose --run or --dry-run")
    configuration = read_config(args.config, DEFAULTS)
    if not args.run:
        report = preflight(configuration)
        report.pop("dataset_manifest")
        print(json.dumps(report, indent=2))
        print("Dry run only. No CUDA probe, model download, or training was performed.")
        return
    train(configuration, args.resume)


if __name__ == "__main__":
    main()
