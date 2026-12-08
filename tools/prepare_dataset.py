"""Clean exported PNGs and produce description-to-JavaScript pixel-matrix JSONL."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time
import zlib

import numpy as np
from PIL import Image

from extract_datasets import DESTINATION, ROOT, json_line, png_chunk, write_new


OUTPUT = ROOT / "prepared_folder"


def remove_plain_background(rgba: np.ndarray) -> tuple[np.ndarray, dict | None]:
    """Remove only an exact, opaque border color; retain enclosed same-color pixels."""
    height, width = rgba.shape[:2]
    corners = rgba[[0, 0, height - 1, height - 1], [0, width - 1, 0, width - 1]]
    color = corners[0]
    if color[3] != 255 or not np.all(corners == color):
        return rgba, None
    border = np.concatenate((rgba[0], rgba[-1], rgba[1:-1, 0], rgba[1:-1, -1]))
    if np.mean(np.all(border == color, axis=1)) < 0.95:
        return rgba, None
    matching = np.all(rgba == color, axis=2)
    connected = np.zeros((height, width), dtype=bool)
    queue = deque()
    for y in range(height):
        for x in (0, width - 1):
            if matching[y, x] and not connected[y, x]:
                connected[y, x] = True
                queue.append((y, x))
    for x in range(width):
        for y in (0, height - 1):
            if matching[y, x] and not connected[y, x]:
                connected[y, x] = True
                queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= yy < height and 0 <= xx < width and matching[yy, xx] and not connected[yy, xx]:
                connected[yy, xx] = True
                queue.append((yy, xx))
    result = rgba.copy()
    result[connected] = 0
    return result, {"rgba": color.tolist(), "removed_pixels": int(connected.sum())}


def normalize(rgba: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """Center the visible bounds in a power-of-two square without resampling."""
    ys, xs = np.nonzero(rgba[:, :, 3])
    if not len(xs):
        return None, {"reason": "empty_after_background_removal"}
    left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = rgba[top:bottom, left:right].copy()
    crop[crop[:, :, 3] == 0] = 0
    height, width = crop.shape[:2]
    frame_size = 1 << (max(width, height) + 2 - 1).bit_length()
    offset_x, offset_y = (frame_size - width) // 2, (frame_size - height) // 2
    normalized = np.zeros((frame_size, frame_size, 4), dtype=np.uint8)
    normalized[offset_y : offset_y + height, offset_x : offset_x + width] = crop
    # This is a reversible translation of every remaining visible pixel.
    if not np.array_equal(normalized[offset_y : offset_y + height, offset_x : offset_x + width], crop):
        raise ValueError("Normalization changed native pixels")
    return normalized, {"source_bbox": [left, top, right, bottom], "destination_offset": [offset_x, offset_y], "frame_size": frame_size, "scale": 1}


def encode_png(rgba: np.ndarray) -> bytes:
    height, width = rgba.shape[:2]
    scanlines = np.zeros((height, 1 + width * 4), dtype=np.uint8)
    scanlines[:, 1:] = rgba.reshape(height, width * 4)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + png_chunk(b"IDAT", zlib.compress(scanlines.tobytes(), 1))
        + png_chunk(b"IEND", b"")
    )


def pixel_matrix_code(rgba: np.ndarray) -> tuple[str, str]:
    height, width = rgba.shape[:2]
    packed = np.ascontiguousarray(rgba).view("<u4").reshape(-1)
    colors, inverse = np.unique(packed, return_inverse=True)
    palette = colors.astype("<u4").view(np.uint8).reshape(-1, 4)
    matrix = inverse.reshape(height, width)
    # Reconstruct through the palette before emitting any training record.
    if not np.array_equal(palette[matrix], rgba):
        raise ValueError("Pixel matrix failed its lossless reconstruction check")
    palette_text = json.dumps(palette.tolist(), separators=(",", ":"))
    matrix_text = json.dumps(matrix.tolist(), separators=(",", ":"))
    code = (
        "function createSprite() {\n"
        f"  const palette = {palette_text};\n"
        f"  const pixels = {matrix_text};\n"
        f"  const width = {width}, height = {height};\n"
        "  const data = new Uint8ClampedArray(width * height * 4);\n"
        "  for (let y = 0; y < height; y++) {\n"
        "    for (let x = 0; x < width; x++) {\n"
        "      data.set(palette[pixels[y][x]], (y * width + x) * 4);\n"
        "    }\n"
        "  }\n"
        "  return new ImageData(data, width, height);\n"
        "}\n"
        "function drawSprite(ctx, x = 0, y = 0) {\n"
        "  ctx.imageSmoothingEnabled = false;\n"
        "  ctx.putImageData(createSprite(), x, y);\n"
        "}\n"
    )
    return code, hashlib.sha256(rgba.tobytes()).hexdigest()


def iter_records(wait_for_extraction: bool = False):
    # Deterministic order determines which exact duplicate is kept.
    for dataset in ("game-character-sprites-golden", "lpc-4view", "pixel-art-16x16-1.4m", "GAL"):
        manifest = DESTINATION / dataset / "metadata.jsonl"
        if not manifest.exists() and wait_for_extraction:
            print(f"Waiting for the completed {dataset} extraction...", flush=True)
            while not manifest.exists():
                time.sleep(5)
        if not manifest.exists():
            raise FileNotFoundError(f"Run extraction first: {manifest}")
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                yield dataset, json.loads(line)


def process(record: tuple[str, dict]) -> dict:
    dataset, metadata = record
    path = DESTINATION / dataset / metadata["file_name"]
    result = {"dataset": dataset, "source": metadata}
    try:
        with Image.open(path) as image:
            image.load()
            original = np.asarray(image.convert("RGBA"))
        if original.shape[1::-1] != (metadata["width"], metadata["height"]):
            raise ValueError("Source PNG dimensions differ from metadata")
        cleaned, background = remove_plain_background(original)
        normalized, framing = normalize(cleaned)
        if normalized is None:
            return {**result, "rejected": framing["reason"], "background_removed": background}
        code, rgba_sha256 = pixel_matrix_code(normalized)
        size = normalized.shape[0]
        # Include dimensions in the identity, independently of PNG encoding.
        identity = hashlib.sha256(struct.pack(">II", size, size) + normalized.tobytes()).hexdigest()
        return {
            **result,
            "identity": identity,
            "rgba_sha256": rgba_sha256,
            "width": size,
            "height": size,
            "code": code,
            "png": encode_png(normalized),
            "framing": framing,
            "background_removed": background,
        }
    except (OSError, ValueError, KeyError) as error:
        return {**result, "rejected": "invalid_image", "error": str(error)}


def batches(records, size: int):
    import itertools
    iterator = iter(records)
    while batch := list(itertools.islice(iterator, size)):
        yield batch


def process_batch(records: list[tuple[str, dict]]) -> list[dict]:
    return [process(record) for record in records]


class JsonlShards:
    def __init__(self, folder: Path, rows_per_shard: int = 10000):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rows_per_shard = rows_per_shard
        self.counts = Counter()
        self.streams = {}
        self.paths = []

    def write(self, split: str, record: dict) -> None:
        index = self.counts[split]
        if index % self.rows_per_shard == 0:
            if split in self.streams:
                self.streams[split].close()
            path = self.folder / f"{split}-{index // self.rows_per_shard:05d}.jsonl"
            self.streams[split] = path.open("w", encoding="utf-8", newline="\n")
            self.paths.append(path.name)
        self.streams[split].write(json_line(record))
        self.counts[split] += 1

    def close(self) -> None:
        for stream in self.streams.values():
            stream.close()


def save_output(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new(path, blob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--wait-for-extraction", action="store_true")
    parser.add_argument("--limit", type=int, help="Optional development subset; use a different output directory.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        parser.error("output must be inside the workspace")
    output.mkdir(parents=True, exist_ok=True)
    completed_path = output / "preparation_summary.json"
    if completed_path.exists():
        parser.error("This output already contains a completed dataset; choose another output directory")
    records = iter_records(args.wait_for_extraction)
    if args.limit:
        import itertools
        records = itertools.islice(records, args.limit)
    counts = Counter()
    datasets = {}
    seen = {}
    shards = JsonlShards(output / "jsonl")
    pending_writes = deque()
    started = last_report = time.monotonic()
    try:
        with (output / "duplicates.jsonl").open("w", encoding="utf-8", newline="\n") as duplicates, (output / "rejected.jsonl").open("w", encoding="utf-8", newline="\n") as rejected, ProcessPoolExecutor(max_workers=args.workers) as executor, ThreadPoolExecutor(max_workers=8) as writers:
            processed = (item for batch in executor.map(process_batch, batches(records, 64), buffersize=args.workers * 2) for item in batch)
            for item in processed:
                counts["input"] += 1
                dataset = item["dataset"]
                dataset_counts = datasets.setdefault(dataset, Counter())
                dataset_counts["input"] += 1
                if item.get("background_removed"):
                    counts["backgrounds_removed"] += 1
                    dataset_counts["backgrounds_removed"] += 1
                if "rejected" in item:
                    rejected.write(json_line(item))
                    counts["rejected"] += 1
                    dataset_counts["rejected"] += 1
                elif item["identity"] in seen:
                    duplicates.write(json_line({"dataset": dataset, "source": item["source"], "kept_image": seen[item["identity"]], "identity": item["identity"]}))
                    counts["duplicates"] += 1
                    dataset_counts["duplicates"] += 1
                else:
                    source = item["source"]
                    split = source.get("split", "train")
                    identity = item["identity"]
                    relative = Path("images") / identity[:2] / (identity + ".png")
                    seen[identity] = relative.as_posix()
                    pending_writes.append(writers.submit(save_output, output / relative, item["png"]))
                    if len(pending_writes) >= 64:
                        pending_writes.popleft().result()
                    caption = source.get("caption")
                    caption_source = "original"
                    if not caption:
                        # Do not invent a visual description for the unlabeled GAL assets.
                        caption = "Pixel art asset named " + Path(source["source_file"]).stem.replace("_", " ") + "."
                        caption_source = "filename"
                        counts["filename_captions"] += 1
                    row = {
                        "messages": [
                            {"role": "user", "content": "Draw this pixel art in JavaScript using a palette and a 2D pixel matrix: " + caption},
                            {"role": "assistant", "content": item["code"]},
                        ],
                        "image": relative.as_posix(),
                        "source_dataset": dataset,
                        "source_image": source["file_name"],
                        "source_row_id": source.get("row_id"),
                        "split": split,
                        "caption_source": caption_source,
                        "license": source.get("license", "unknown"),
                        "width": item["width"],
                        "height": item["height"],
                        "rgba_sha256": item["rgba_sha256"],
                        "normalization": item["framing"],
                        "background_removed": item["background_removed"],
                    }
                    shards.write(split, row)
                    counts["kept"] += 1
                    dataset_counts["kept"] += 1
                now = time.monotonic()
                if now - last_report >= 15:
                    print(f"Prepared {counts['input']:,} inputs: {counts['kept']:,} kept, {counts['duplicates']:,} duplicates, {counts['rejected']:,} rejected; {counts['input'] / (now - started):,.0f}/sec", flush=True)
                    last_report = now
            while pending_writes:
                pending_writes.popleft().result()
    finally:
        shards.close()
    summary = {
        "counts": dict(counts),
        "datasets": {name: dict(value) for name, value in datasets.items()},
        "splits": dict(shards.counts),
        "shards": shards.paths,
        "settings": {"styles": "all pixel art", "background": "exact border-connected color; four matching opaque corners and at least 95% matching border", "normalization": "centered power-of-two square with at least one transparent border pixel; native pixels; no resampling", "duplicates": "exact normalized RGBA plus dimensions; captions retained in duplicates.jsonl", "conversion": "RGBA palette and 2D pixel matrix", "filename_captions": "GAL assets without descriptions use explicitly marked filename-only labels"},
        "verification": {"native_pixel_preservation": "passed for every retained image", "matrix_reconstruction": "passed for every retained image", "javascript_execution": "pending; run tools/verify_dataset.mjs"},
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    completed_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["counts"]), flush=True)
    print(f"Prepared dataset: {output}", flush=True)


if __name__ == "__main__":
    main()
