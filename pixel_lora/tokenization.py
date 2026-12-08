from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import MODEL_ID, SYSTEM_PROMPT
from .common import file_sha256, validate_messages, write_json

TOKENIZER_FILES = (
    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
)


def download_tokenizer(folder: Path, revision: str = "main") -> None:
    """Use an explicit allowlist. This function cannot request model weight files."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError as error:
        raise RuntimeError("Install requirements-local.txt to download the tokenizer") from error
    folder.mkdir(parents=True, exist_ok=True)
    for filename in TOKENIZER_FILES:
        try:
            hf_hub_download(MODEL_ID, filename=filename, revision=revision, local_dir=str(folder))
        except EntryNotFoundError:
            if filename in ("tokenizer_config.json", "tokenizer.json"):
                raise
    write_json(folder / "download_manifest.json", {
        "repository": MODEL_ID, "requested_revision": revision,
        "files": tokenizer_file_hashes(folder), "weights_downloaded": False,
    })


def tokenizer_file_hashes(folder: Path) -> dict[str, str]:
    return {name: file_sha256(folder / name) for name in TOKENIZER_FILES if (folder / name).is_file()}


def tokenizer_fingerprint(folder: Path) -> str:
    hashes = tokenizer_file_hashes(folder)
    if "tokenizer.json" not in hashes or "tokenizer_config.json" not in hashes:
        raise ValueError(f"Tokenizer files are missing in {folder}")
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def load_tokenizer(folder: Path) -> Any:
    try:
        from transformers import Qwen2TokenizerFast
    except ImportError as error:
        raise RuntimeError("Install requirements-local.txt; analysis needs a tokenizer, not PyTorch") from error
    if not (folder / "tokenizer.json").exists():
        raise ValueError(
            f"Tokenizer missing: {folder}. Run analyze_dataset.py --download-tokenizer --download-only "
            "on a connected machine. Only tokenizer assets are required."
        )
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(folder), local_files_only=True)
    template = tokenizer.chat_template
    if not isinstance(template, str) or "im_start" not in template or "im_end" not in template:
        raise ValueError("Expected the official Qwen ChatML template in tokenizer_config.json")
    for marker in ("<|im_start|>", "<|im_end|>"):
        ids = tokenizer.encode(marker, add_special_tokens=False)
        if len(ids) != 1 or ids[0] == tokenizer.unk_token_id:
            raise ValueError(f"Missing Qwen special token: {marker}")
    # Compile the real chat template now, before a costly corpus scan starts.
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Tokenizer dependency check."}],
            tokenize=True, add_generation_prompt=True, truncation=False,
        )
    except ImportError as error:
        raise RuntimeError(
            "Qwen chat templating needs jinja2>=3.1. Install the local dependencies first: "
            "python -m pip install -r requirements-local.txt"
        ) from error
    return tokenizer


def canonical_messages(record: dict, system_prompt: str = SYSTEM_PROMPT) -> list[dict[str, str]]:
    messages = [dict(message) for message in validate_messages(record)]
    if messages[0]["role"] == "system":
        if messages[0]["content"] != system_prompt:
            raise ValueError("unexpected_system_prompt")
    else:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages


def encode_assistant_only(tokenizer: Any, messages: list[dict[str, str]], max_length: int | None = None) -> dict:
    """Mask by complete Qwen template prefixes, including assistant end-of-turn."""
    token_ids = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, truncation=False))
    if max_length is not None and len(token_ids) > max_length:
        raise ValueError(f"sequence_too_long:{len(token_ids)}>{max_length}; pixel matrices are never truncated")
    labels = [-100] * len(token_ids)
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = list(tokenizer.apply_chat_template(messages[:index], tokenize=True, add_generation_prompt=True, truncation=False))
        if index == len(messages) - 1:
            through = token_ids
        else:
            through = list(tokenizer.apply_chat_template(messages[:index + 1], tokenize=True, add_generation_prompt=False, truncation=False))
        if token_ids[:len(prefix)] != prefix or token_ids[:len(through)] != through:
            raise ValueError("Chat-template token boundaries are inconsistent; refusing an incorrect loss mask")
        if len(through) <= len(prefix):
            raise ValueError("empty_assistant_target")
        labels[len(prefix):len(through)] = token_ids[len(prefix):len(through)]
    if not any(label != -100 for label in labels):
        raise ValueError("no_assistant_tokens")
    return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids), "labels": labels}


def pad_features(features: list[dict], pad_token_id: int, multiple: int = 8) -> dict:
    length = max(len(row["input_ids"]) for row in features)
    length = ((length + multiple - 1) // multiple) * multiple
    output = {"input_ids": [], "attention_mask": [], "labels": []}
    for row in features:
        padding = length - len(row["input_ids"])
        output["input_ids"].append(row["input_ids"] + [pad_token_id] * padding)
        output["attention_mask"].append(row["attention_mask"] + [0] * padding)
        output["labels"].append(row["labels"] + [-100] * padding)
    return output


class AssistantOnlyCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        import torch
        padded = pad_features(features, self.pad_token_id)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in padded.items()}
