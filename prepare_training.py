"""Build reproducible, group-separated, complete-matrix training subsets on disk."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import time

from pixel_lora import SYSTEM_PROMPT
from pixel_lora.common import discover_shards, file_sha256, iter_jsonl, json_line, read_config, read_reference, record_caption, resolve_path, stable_hash, validate_messages, write_json
from pixel_lora.grouping import create_metadata_index, family_for_record, group_split
from pixel_lora.matrix import parse_sprite
from pixel_lora.tokenization import TOKENIZER_FILES, canonical_messages, encode_assistant_only, load_tokenizer, tokenizer_fingerprint


DEFAULTS = {
    "input": "prepared_folder/jsonl", "metadata_root": "extracted_folder",
    "output": "training_data/pixel_art_qlora", "tokenizer_dir": ".cache/tokenizers/qwen2.5-coder-7b-instruct",
    "seed": 42, "max_examples": 10000, "fractions": {"train": .9, "validation": .05, "test": .05},
    "include_sources": [], "exclude_sources": [], "per_source_limits": {}, "max_per_group": 100,
    "min_dimension": 8, "max_dimension": 64, "max_pixels": 4096, "max_palette": 256,
    "min_visible_pixels": 8, "max_transparent_fraction": .995, "max_code_bytes": 200000,
    "min_caption_words": 3, "min_caption_chars": 12, "max_caption_chars": 3000,
    "min_unique_word_fraction": .25, "require_original_caption": True,
    "max_sequence_length": 4096, "group_overrides": None, "family_aliases": {},
    "require_metadata": True, "system_prompt": SYSTEM_PROMPT, "max_scan_records": None,
}


def cheap_filter(record: dict, configuration: dict) -> str | None:
    try:
        messages = validate_messages(record)
        width, height = record.get("width"), record.get("height")
        if type(width) is not int or type(height) is not int:
            return "invalid_dimensions"
        if not (configuration["min_dimension"] <= width <= configuration["max_dimension"]
                and configuration["min_dimension"] <= height <= configuration["max_dimension"]
                and width * height <= configuration["max_pixels"]):
            return "unsuitable_dimensions"
        source = record.get("source_dataset")
        if not isinstance(source, str) or not source.strip():
            return "missing_source_identity"
        if configuration["include_sources"] and source not in configuration["include_sources"]:
            return "source_not_included"
        if source in configuration["exclude_sources"]:
            return "source_excluded"
        if configuration["require_original_caption"] and record.get("caption_source") != "original":
            return "non_original_caption"
        caption = record_caption(record)
        words = re.findall(r"[\w'-]+", caption.casefold())
        if len(caption) < configuration["min_caption_chars"] or len(words) < configuration["min_caption_words"]:
            return "caption_too_short"
        if len(caption) > configuration["max_caption_chars"]:
            return "caption_too_long"
        if re.match(r"^(?:unknown|n/?a|none|no (?:caption|description)|pixel art asset named)\b", caption, re.I):
            return "placeholder_caption"
        if len(set(words)) / max(1, len(words)) < configuration["min_unique_word_fraction"]:
            return "repetitive_caption"
        if len(messages[-1]["content"].encode("utf-8")) > configuration["max_code_bytes"]:
            return "code_exceeds_byte_limit"
        if not isinstance(record.get("source_image"), str) or not record["source_image"].strip():
            return "missing_source_identity"
    except (ValueError, StopIteration):
        return "invalid_messages"
    return None


def validate_configuration(configuration: dict) -> None:
    fractions = configuration["fractions"]
    if set(fractions) != {"train", "validation", "test"} or any(not 0 < value < 1 for value in fractions.values()) or not math.isclose(sum(fractions.values()), 1):
        raise ValueError("fractions must contain positive train/validation/test values summing to one")
    if type(configuration["max_examples"]) is not int or configuration["max_examples"] < 3:
        raise ValueError("max_examples must be at least 3")
    if configuration["max_sequence_length"] < 128 or configuration["max_sequence_length"] % 8:
        raise ValueError("max_sequence_length must be a positive multiple of eight (at least 128)")
    for name in ("max_per_group", "max_pixels", "max_palette", "max_code_bytes", "max_caption_chars"):
        if configuration[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if configuration["min_dimension"] < 1 or configuration["max_dimension"] < configuration["min_dimension"]:
        raise ValueError("Invalid dimension range")
    if not 0 <= configuration["max_transparent_fraction"] <= 1 or not 0 <= configuration["min_unique_word_fraction"] <= 1:
        raise ValueError("Transparency and word fractions must be between zero and one")
    if any(type(value) is not int or value < 0 for value in configuration["per_source_limits"].values()):
        raise ValueError("per_source_limits must contain nonnegative integer caps")
    if configuration["max_scan_records"] is not None and (type(configuration["max_scan_records"]) is not int or configuration["max_scan_records"] <= 0):
        raise ValueError("max_scan_records must be positive or null")


def index_signature(configuration: dict, paths: list[Path], metadata_root: Path, fingerprint: str) -> str:
    files = list(paths) + sorted(metadata_root.glob("*/metadata.jsonl"))
    if configuration["group_overrides"]:
        files.append(resolve_path(configuration["group_overrides"]))
    inputs = [{"path": str(path.resolve()), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in files]
    payload = {"configuration": configuration, "input_files": inputs, "tokenizer": fingerprint}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def recover_legacy_index(connection: sqlite3.Connection, output: Path, paths: list[Path], configuration: dict) -> dict:
    """Recover the old, completed scan that failed before selecting its first row.

    The old version did not persist its configuration. --reuse-index explicitly
    asserts the original configuration is unchanged; check the stored seeded
    assignments and ranks as an additional guard and record this limitation.
    """
    indices = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    if not {"candidate_order", "selected_families"}.issubset(indices):
        raise ValueError("The old index scan did not finish; use a new output directory")
    if connection.execute("SELECT 1 FROM candidates WHERE selected=1 LIMIT 1").fetchone():
        raise ValueError("Legacy recovery requires a failure before any examples were selected")
    if any(path.stat().st_size for path in output.glob("*.jsonl")):
        raise ValueError("Legacy recovery requires empty split files")
    files = {str(path): path for path in paths}
    indexed_at = (output / "preparation.sqlite").stat().st_mtime_ns
    if any(path.stat().st_mtime_ns > indexed_at for path in paths):
        raise ValueError("Input shards changed after indexing; use a new output directory")
    for path, end in connection.execute("SELECT path,MAX(offset+length) FROM candidates GROUP BY path"):
        if path not in files or end > files[path].stat().st_size:
            raise ValueError("The old index does not match the current input shards")
    for split in ("train", "validation", "test"):
        rows = connection.execute("SELECT id,source,family,rank,path,offset,length FROM candidates WHERE split=? ORDER BY rank LIMIT 16", (split,))
        for identity, source, family, rank, path, offset, length in rows:
            record = read_reference({"path": path, "offset": offset, "length": length})
            expected_rank = stable_hash(f"sample:{source}:{record['source_image']}:{identity}", configuration["seed"])
            if rank != expected_rank or group_split(family, configuration["seed"], configuration["fractions"]) != split or cheap_filter(record, configuration):
                raise ValueError("Configuration no longer matches the old index; use a new output directory")
    candidates = connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
    return {"counts": {"candidates": candidates}, "rejections": {}, "grouping_kinds": {}, "grouping_metadata": {},
            "legacy_recovery": True,
            "recovery_note": "Legacy scan reused at explicit request with the original configuration. Seeded assignments and sample filters checked; original scan/rejection totals and full configuration provenance were not recorded by the old version."}


def prepare(configuration: dict, tokenizer=None, reuse_index: bool = False) -> dict:
    validate_configuration(configuration)
    tokenizer_folder = resolve_path(configuration["tokenizer_dir"])
    if tokenizer is None:
        tokenizer = load_tokenizer(tokenizer_folder)
    fingerprint = tokenizer_fingerprint(tokenizer_folder)
    paths = discover_shards(resolve_path(configuration["input"]))
    metadata_root = resolve_path(configuration["metadata_root"])
    if configuration["require_metadata"] and not list(metadata_root.glob("*/metadata.jsonl")):
        raise ValueError("Grouping metadata is missing. Supply extracted_folder or explicit grouping metadata; do not randomly split character variants.")
    output = resolve_path(configuration["output"])
    output.mkdir(parents=True, exist_ok=True)
    if reuse_index:
        if not (output / ".incomplete").is_file() or not (output / "preparation.sqlite").is_file():
            raise ValueError("--reuse-index requires an unfinished preparation with an existing SQLite index")
    else:
        if any(output.iterdir()):
            raise ValueError(f"Output must be empty: {output}. Use --reuse-index for an unfinished completed scan.")
        (output / ".incomplete").write_text("Preparation in progress; not a trainable dataset.\n")
    started = last_progress = time.monotonic()
    connection = sqlite3.connect(output / "preparation.sqlite")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA cache_size=-32768")
    counts = Counter()
    reasons = Counter()
    grouping_kinds = Counter()
    try:
        signature = index_signature(configuration, paths, metadata_root, fingerprint)
        state_path = output / "index_state.json"
        if reuse_index:
            if state_path.exists():
                index_state = json.loads(state_path.read_text(encoding="utf-8"))
                if index_state.get("signature") != signature:
                    raise ValueError("Configuration, tokenizer, or input files changed after indexing; use a new output directory")
            else:
                index_state = {**recover_legacy_index(connection, output, paths, configuration), "signature": signature}
                write_json(state_path, index_state)
            counts.update(index_state["counts"])
            reasons.update(index_state["rejections"])
            grouping_kinds.update(index_state["grouping_kinds"])
            metadata_counts = index_state["grouping_metadata"]
            connection.execute("UPDATE candidates SET selected=0 WHERE selected=1")
            connection.commit()
            print("Reusing completed index; rebuilding split selection without scanning the corpus again.", flush=True)
        else:
            overrides = resolve_path(configuration["group_overrides"]) if configuration["group_overrides"] else None
            metadata_counts = create_metadata_index(connection, metadata_root, overrides, configuration["family_aliases"])
            connection.execute("CREATE TABLE candidates(id TEXT PRIMARY KEY, path TEXT, offset INTEGER, length INTEGER, source TEXT, family TEXT, split TEXT, rank TEXT, selected INTEGER DEFAULT 0)")
            for record, reference in iter_jsonl(paths):
                if configuration["max_scan_records"] is not None and counts["scanned"] >= configuration["max_scan_records"]:
                    break
                counts["scanned"] += 1
                reason = reference.get("error") if record is None else cheap_filter(record, configuration)
                if reason:
                    reasons[reason.split(":")[0]] += 1
                    continue
                family, kind = family_for_record(connection, record)
                grouping_kinds[kind] += 1
                split = group_split(family, configuration["seed"], configuration["fractions"])
                identity = record.get("rgba_sha256")
                if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
                    identity = hashlib.sha256(record["messages"][-1]["content"].encode()).hexdigest()
                rank = stable_hash(f"sample:{record['source_dataset']}:{record['source_image']}:{identity}", configuration["seed"])
                inserted = connection.execute("INSERT OR IGNORE INTO candidates(id,path,offset,length,source,family,split,rank) VALUES(?,?,?,?,?,?,?,?)",
                                             (identity, reference["path"], reference["offset"], reference["length"], record["source_dataset"], family, split, rank)).rowcount
                counts["candidates"] += inserted
                counts["duplicate_identity"] += not inserted
                if counts["scanned"] % 5000 == 0:
                    connection.commit()
                if time.monotonic() - last_progress >= 15:
                    print(f"Indexed {counts['scanned']:,} inputs; {counts['candidates']:,} candidates", flush=True)
                    last_progress = time.monotonic()
            connection.commit()
            connection.execute("CREATE INDEX candidate_order ON candidates(split,rank)")
            connection.execute("CREATE INDEX selected_families ON candidates(family,selected)")
            index_state = {"signature": signature, "counts": dict(counts), "rejections": dict(reasons),
                           "grouping_kinds": dict(grouping_kinds), "grouping_metadata": metadata_counts, "legacy_recovery": False}
            write_json(state_path, index_state)
        budgets = {name: int(configuration["max_examples"] * configuration["fractions"][name]) for name in ("validation", "test")}
        budgets["train"] = configuration["max_examples"] - sum(budgets.values())
        if min(budgets.values()) < 1:
            raise ValueError("max_examples is too small for the configured three split fractions")
        accepted = Counter()
        source_counts = Counter()
        group_counts = Counter()
        token_maxima = Counter()
        for split in ("train", "validation", "test"):
            with (output / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                cursor = connection.execute("SELECT id,path,offset,length,source,family FROM candidates WHERE split=? ORDER BY rank,id", (split,))
                for identity, path, offset, length, source, family in cursor:
                    if accepted[split] >= budgets[split]:
                        break
                    if group_counts[family] >= configuration["max_per_group"]:
                        reasons["group_cap"] += 1
                        continue
                    source_cap = configuration["per_source_limits"].get(source)
                    if source_cap is not None and source_counts[source] >= source_cap:
                        reasons["source_cap"] += 1
                        continue
                    record = read_reference({"path": path, "offset": offset, "length": length})
                    try:
                        sprite = parse_sprite(record["messages"][-1]["content"], configuration["max_dimension"], configuration["max_pixels"], configuration["max_palette"], configuration["max_code_bytes"])
                        if (sprite.width, sprite.height) != (record["width"], record["height"]):
                            raise ValueError("matrix_metadata_dimensions_differ")
                        stats = sprite.statistics()
                        if stats["visible_pixels"] < configuration["min_visible_pixels"] or stats["transparent_fraction"] > configuration["max_transparent_fraction"]:
                            raise ValueError("unsuitable_visible_content")
                        if record.get("rgba_sha256") and hashlib.sha256(sprite.rgba_bytes()).hexdigest() != record["rgba_sha256"]:
                            raise ValueError("matrix_checksum_mismatch")
                        messages = canonical_messages(record, configuration["system_prompt"])
                        encoded = encode_assistant_only(tokenizer, messages, configuration["max_sequence_length"])
                    except ValueError as error:
                        reasons[str(error).split(":")[0]] += 1
                        continue
                    row = {**record, "messages": messages, "split": split, "example_id": identity, "group_id": family,
                           "token_length": len(encoded["input_ids"]), "assistant_tokens": sum(label != -100 for label in encoded["labels"])}
                    stream.write(json_line(row))
                    connection.execute("UPDATE candidates SET selected=1 WHERE id=?", (identity,))
                    accepted[split] += 1
                    source_counts[source] += 1
                    group_counts[family] += 1
                    token_maxima[split] = max(token_maxima[split], row["token_length"])
                    if time.monotonic() - last_progress >= 15:
                        print(f"Selected {sum(accepted.values()):,} complete examples", flush=True)
                        last_progress = time.monotonic()
        connection.commit()
        if any(not accepted[split] for split in budgets):
            raise ValueError("At least one split is empty after grouping/filtering. Supply more independent families or grouping overrides; related variants will not be split to fill quotas.")
        leakage = connection.execute("SELECT family FROM candidates WHERE selected=1 GROUP BY family HAVING COUNT(DISTINCT split)>1 LIMIT 1").fetchone()
        if leakage:
            raise RuntimeError("Group leakage detected; output is not finalized")
        tokenizer_output = output / "tokenizer"
        tokenizer_output.mkdir(exist_ok=True)
        for name in TOKENIZER_FILES:
            if (tokenizer_folder / name).exists():
                shutil.copyfile(tokenizer_folder / name, tokenizer_output / name)
        manifest = {
            "format_version": 1, "complete": True, "scan_complete": configuration["max_scan_records"] is None,
            "counts": dict(counts), "splits": dict(accepted), "requested_splits": budgets,
            "shortfalls": {split: budgets[split] - accepted[split] for split in budgets},
            "sources_selected": dict(source_counts), "rejections": dict(reasons),
            "grouping_metadata": metadata_counts, "grouping_kinds": dict(grouping_kinds),
            "selected_groups": len(group_counts), "group_leakage": False,
            "max_token_lengths": dict(token_maxima), "max_sequence_length": configuration["max_sequence_length"],
            "tokenizer_fingerprint": fingerprint, "tokenizer_dir": "tokenizer", "system_prompt": configuration["system_prompt"],
            "split_files": {split: f"{split}.jsonl" for split in budgets},
            "split_sha256": {split: file_sha256(output / f"{split}.jsonl") for split in budgets},
            "configuration": configuration, "elapsed_seconds": round(time.monotonic() - started, 2),
            "reused_index": reuse_index, "legacy_index_recovery": index_state.get("legacy_recovery", False),
            "index_recovery_note": index_state.get("recovery_note"),
            "grouping_note": "Known subjects, upstream collections, and projects stay together. Unidentified sources use a coarse source group. Cross-source identity aliases require explicit overrides; automatic character recognition is not claimed.",
        }
        write_json(output / "manifest.json", manifest)
        (output / ".incomplete").unlink()
        return manifest
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dataset.json")
    parser.add_argument("--output")
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--reuse-index", action="store_true", help="Reuse an unfinished completed scan with unchanged configuration; restarts split selection only")
    args = parser.parse_args()
    configuration = read_config(args.config, DEFAULTS)
    for key in ("output", "max_examples", "seed"):
        if getattr(args, key) is not None:
            configuration[key] = getattr(args, key)
    manifest = prepare(configuration, reuse_index=args.reuse_index)
    print(json.dumps({key: manifest[key] for key in ("splits", "shortfalls", "rejections", "selected_groups")}, indent=2))
    print(f"Prepared training subset: {resolve_path(configuration['output'])}")


if __name__ == "__main__":
    main()
