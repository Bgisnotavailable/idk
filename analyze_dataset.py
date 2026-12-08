"""Stream dataset statistics and measure complete Qwen chat sequences."""
from __future__ import annotations

import argparse
from collections import Counter
import heapq
import json
from pathlib import Path
import time

from pixel_lora.common import discover_shards, iter_jsonl, read_reference, record_caption, resolve_path, stable_hash, validate_messages, write_json
from pixel_lora.tokenization import canonical_messages, download_tokenizer, encode_assistant_only, load_tokenizer, tokenizer_fingerprint


def quantiles(values: Counter) -> dict:
    if not values:
        return {}
    size = sum(values.values())
    ranks = {name: round((size - 1) * fraction) for name, fraction in (("min", 0), ("p50", .5), ("p90", .9), ("p95", .95), ("p99", .99), ("max", 1))}
    result = {}
    cumulative = 0
    for length in sorted(values):
        cumulative += values[length]
        for name, rank in ranks.items():
            if name not in result and cumulative > rank:
                result[name] = length
    return result


def analyze(paths: list[Path], tokenizer=None, token_samples_per_source: int = 32,
            max_records: int | None = None, seed: int = 42) -> dict:
    sources, dimensions, schemas, invalid, caption_sources = Counter(), Counter(), Counter(), Counter(), Counter()
    source_caption_statistics = {}
    samples = {}
    token_stats = {}
    total = 0
    last_progress = time.monotonic()

    def measure(record: dict, source: str) -> None:
        messages = validate_messages(record)
        if messages[0]["role"] != "system":
            messages = canonical_messages(record)
        encoded = encode_assistant_only(tokenizer, messages)
        bucket = token_stats.setdefault(source, {"chat_lengths": Counter(), "assistant_lengths": Counter()})
        bucket["chat_lengths"][len(encoded["input_ids"])] += 1
        bucket["assistant_lengths"][sum(label != -100 for label in encoded["labels"])] += 1

    for record, reference in iter_jsonl(paths):
        if max_records is not None and total >= max_records:
            break
        total += 1
        if record is None:
            invalid[reference["error"].split(":")[0]] += 1
            continue
        source = str(record.get("source_dataset", "unknown"))
        # Avoid unbounded source cardinality in malformed inputs.
        if source not in sources and len(sources) >= 100:
            source = "other_sources"
        sources[source] += 1
        dimensions[f"{record.get('width')}x{record.get('height')}"] += 1
        schemas[",".join(sorted(record))] += 1
        caption_sources[str(record.get("caption_source", "missing"))] += 1
        try:
            validate_messages(record)
            caption = record_caption(record)
            bucket = source_caption_statistics.setdefault(source, Counter())
            bucket["records"] += 1
            bucket["characters"] += len(caption)
            bucket["words"] += len(caption.split())
            bucket["empty"] += not bool(caption)
            if tokenizer is not None and token_samples_per_source == 0:
                measure(record, source)
            elif tokenizer is not None:
                identity = record.get("source_image", record.get("image", f"{Path(reference['path']).name}:{reference['offset']}"))
                rank = int(stable_hash(f"{source}:{identity}:{record.get('rgba_sha256', '')}", seed), 16)
                heap = samples.setdefault(source, [])
                item = (-rank, total, reference)
                if len(heap) < token_samples_per_source:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
        except ValueError as error:
            invalid[str(error).split(":")[0]] += 1
        if time.monotonic() - last_progress >= 15:
            print(f"Scanned {total:,} JSONL records", flush=True)
            last_progress = time.monotonic()
    if tokenizer is not None and token_samples_per_source > 0:
        for source, heap in samples.items():
            for _, _, reference in sorted(heap, reverse=True):
                try:
                    measure(read_reference(reference), source)
                except ValueError as error:
                    invalid[str(error).split(":")[0]] += 1
    token_report = {}
    for source, bucket in token_stats.items():
        lengths = bucket["chat_lengths"]
        token_report[source] = {
            "measured_examples": sum(lengths.values()), "chat_tokens": quantiles(lengths),
            "assistant_tokens": quantiles(bucket["assistant_lengths"]),
            "fits_context": {str(limit): sum(count for length, count in lengths.items() if length <= limit) for limit in (2048, 4096, 8192, 16384, 32768)},
        }
    return {
        "scanned_records": total, "scan_limited": max_records is not None,
        "sources": dict(sources), "dimensions": dict(dimensions), "caption_sources": dict(caption_sources),
        "captions": {source: {**dict(bucket), "mean_characters": bucket["characters"] / bucket["records"],
                               "mean_words": bucket["words"] / bucket["records"]} for source, bucket in source_caption_statistics.items()},
        "schemas": dict(schemas), "invalid": dict(invalid), "token_lengths": token_report,
        "token_measurement": "unavailable_schema_only" if tokenizer is None else "all_valid_records" if token_samples_per_source == 0 else "reproducible_uniform_sample_per_source",
        "token_samples_per_source": token_samples_per_source, "seed": seed,
        "note": "Token lengths include the full system/user/assistant Qwen chat template. No truncation is used. Sample percentiles are not full-corpus percentiles.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="prepared_folder/jsonl")
    parser.add_argument("--output", default="reports/dataset_analysis.json")
    parser.add_argument("--tokenizer-dir", default=".cache/tokenizers/qwen2.5-coder-7b-instruct")
    parser.add_argument("--download-tokenizer", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--schema-only", action="store_true")
    parser.add_argument("--token-samples-per-source", type=int, default=32, help="0 measures all records; sampling stores file offsets, not messages")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.token_samples_per_source < 0 or (args.max_records is not None and args.max_records <= 0):
        parser.error("sample count must be nonnegative and max-records must be positive")
    tokenizer_folder = resolve_path(args.tokenizer_dir)
    if args.download_tokenizer:
        download_tokenizer(tokenizer_folder, args.revision)
    if args.download_only:
        if not args.download_tokenizer:
            parser.error("--download-only requires --download-tokenizer")
        print(f"Tokenizer assets only: {tokenizer_folder}")
        return
    tokenizer = None
    if not args.schema_only:
        tokenizer = load_tokenizer(tokenizer_folder)
    report = analyze(discover_shards(resolve_path(args.input)), tokenizer, args.token_samples_per_source, args.max_records, args.seed)
    if tokenizer is not None:
        report["tokenizer_fingerprint"] = tokenizer_fingerprint(tokenizer_folder)
    write_json(resolve_path(args.output), report)
    print(json.dumps({key: report[key] for key in ("scanned_records", "sources", "dimensions", "token_measurement")}, indent=2))
    print(f"Report: {resolve_path(args.output)}")


if __name__ == "__main__":
    main()
