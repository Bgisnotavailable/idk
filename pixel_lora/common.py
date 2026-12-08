from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]


def read_config(path: str | Path | None, defaults: dict[str, Any]) -> dict[str, Any]:
    configuration = defaults.copy()
    if path:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        configuration.update(values)
    return configuration


def resolve_path(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def json_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def stable_hash(value: str, seed: int = 42) -> str:
    return hashlib.sha256(f"{seed}\0{value}".encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_shards(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.jsonl"))
    if not files:
        raise ValueError(f"No JSONL shards in {path}")
    return files


def iter_jsonl(paths: list[Path], max_line_bytes: int = 64 * 1024 * 1024) -> Iterator[tuple[dict | None, dict]]:
    """Yield records and byte offsets, reading at most one bounded line at once."""
    for path in paths:
        with path.open("rb") as stream:
            line_number = 0
            while True:
                offset = stream.tell()
                raw = stream.readline(max_line_bytes + 1)
                if not raw:
                    break
                line_number += 1
                reference = {"path": str(path), "line": line_number, "offset": offset, "length": len(raw)}
                if len(raw) > max_line_bytes:
                    while raw and not raw.endswith(b"\n"):
                        raw = stream.readline(max_line_bytes + 1)
                    yield None, {**reference, "error": "line_exceeds_byte_limit"}
                    continue
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                    if not isinstance(record, dict):
                        raise ValueError("record must be an object")
                    yield record, reference
                except (ValueError, UnicodeError, RecursionError) as error:
                    yield None, {**reference, "error": f"invalid_json: {error}"}


def read_reference(reference: dict) -> dict:
    with Path(reference["path"]).open("rb") as stream:
        stream.seek(reference["offset"])
        return json.loads(stream.read(reference["length"]))


def validate_messages(record: dict) -> list[dict[str, str]]:
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing_messages")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("invalid_message")
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty_message")
        if any(marker in content for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
            raise ValueError("reserved_chat_token_in_content")
        if index == 0 and role == "system":
            continue
        if role != expected:
            raise ValueError("messages_must_alternate_user_and_assistant")
        expected = "assistant" if expected == "user" else "user"
    if messages[-1]["role"] != "assistant":
        raise ValueError("missing_assistant_target")
    return messages


def record_caption(record: dict) -> str:
    from . import PROMPT_PREFIX
    user = next(message["content"] for message in validate_messages(record) if message["role"] == "user")
    if user.startswith(PROMPT_PREFIX):
        return user[len(PROMPT_PREFIX):].strip()
    return user.strip()


def safe_child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative}")
    return path
