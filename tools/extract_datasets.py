"""Export the local pixel-art datasets as native-resolution PNGs and JSONL metadata."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path, PurePosixPath
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets"
DESTINATION = ROOT / "extracted_folder"


def json_line(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def write_new(path: Path, data: bytes) -> None:
    """Resume safely while refusing to replace unrelated or changed output."""
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise FileExistsError(f"Existing output differs: {path}") from None


def png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


PNG_HEADER = b"\x89PNG\r\n\x1a\n" + png_chunk(
    b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 6, 0, 0, 0)
)
PNG_END = png_chunk(b"IEND", b"")


def png16(scanlines: bytes) -> bytes:
    return PNG_HEADER + png_chunk(b"IDAT", zlib.compress(scanlines, 1)) + PNG_END


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    write_new(path, buffer.getvalue())


def copy_documentation(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "LICENSE", "LICENSE.md", "LICENSE.txt"):
        if (source / name).is_file():
            write_new(destination / name, (source / name).read_bytes())
    for name in ("assets", "captions"):
        if (source / name).is_dir():
            for item in (source / name).rglob("*"):
                if item.is_file():
                    target = destination / item.relative_to(source)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_new(target, item.read_bytes())


def decode_gal(path: Path) -> list[tuple[Image.Image, dict]]:
    """Read the unblocked, zlib-compressed GaleX200 variants present locally.

    All layer payloads are consumed, including invisible layers. RGB565 and
    BGR24 rows have Windows bitmap alignment. Layers are ordered bottom first.
    """
    data = path.read_bytes()
    if data[:8] != b"GaleX200":
        raise ValueError(f"Unsupported GraphicsGale version: {path}")
    xml_size = struct.unpack_from("<I", data, 8)[0]
    frames = ET.fromstring(zlib.decompress(data[12 : 12 + xml_size]))
    if any(int(frames.get(name, "0")) for name in ("CompType", "BlockWidth", "BlockHeight")):
        raise ValueError(f"Unsupported GraphicsGale compression: {path}")
    offset = 12 + xml_size
    results = []
    for frame_index, frame in enumerate(frames):
        canvas = Image.new("RGBA", (int(frames.get("Width")), int(frames.get("Height"))))
        layers = frame.find("Layers")
        width, height, bpp = (int(layers.get(name)) for name in ("Width", "Height", "Bpp"))
        if bpp not in (16, 24):
            raise ValueError(f"Unsupported GraphicsGale bit depth: {path}: {bpp}")
        for layer in layers:
            payloads = []
            for _ in range(2):
                size = struct.unpack_from("<I", data, offset)[0]
                offset += 4
                if offset + size > len(data):
                    raise ValueError(f"Truncated GraphicsGale data: {path}")
                payloads.append(zlib.decompress(data[offset : offset + size]) if size else b"")
                offset += size
            raw, alpha_bytes = payloads
            stride = ((width * bpp + 31) // 32) * 4
            rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
            if bpp == 16:
                values = rows[:, : width * 2].copy().view("<u2").reshape(height, width)
                red, green, blue = (values >> 11) & 31, (values >> 5) & 63, values & 31
                rgb = np.stack(
                    ((red << 3) | (red >> 2), (green << 2) | (green >> 4), (blue << 3) | (blue >> 2)),
                    axis=-1,
                ).astype(np.uint8)
            else:
                rgb = rows[:, : width * 3].reshape(height, width, 3)[:, :, ::-1].copy()
                values = (
                    rgb[:, :, 0].astype(np.uint32)
                    | (rgb[:, :, 1].astype(np.uint32) << 8)
                    | (rgb[:, :, 2].astype(np.uint32) << 16)
                )
            alpha = np.full((height, width), 255, dtype=np.uint8)
            transparent = int(layer.get("TransColor", "-1"))
            if transparent >= 0:
                alpha[values == transparent] = 0
            if alpha_bytes and int(layer.get("AlphaOn", "0")):
                alpha_stride = ((width + 3) // 4) * 4
                alpha_map = np.frombuffer(alpha_bytes, dtype=np.uint8).reshape(height, alpha_stride)[:, :width]
                alpha = (alpha.astype(np.uint16) * alpha_map // 255).astype(np.uint8)
            opacity = int(layer.get("Alpha", "255")) & 255
            alpha = (alpha.astype(np.uint16) * opacity // 255).astype(np.uint8)
            if int(layer.get("Visible", "1")):
                layer_image = Image.fromarray(np.dstack((rgb, alpha)))
                canvas.alpha_composite(layer_image, (int(layer.get("Left", "0")), int(layer.get("Top", "0"))))
        results.append((canvas, {"frame_index": frame_index, "frame": frame.attrib, "layers": [item.attrib for item in layers]}))
    if offset != len(data) or len(results) != int(frames.get("Count")):
        raise ValueError(f"Unconsumed GraphicsGale data: {path}")
    return results


def extract_gal() -> dict:
    source, destination = SOURCE / "GAL", DESTINATION / "GAL"
    destination.mkdir(parents=True, exist_ok=True)
    count = source_count = 0
    partial = destination / "metadata.jsonl.partial"
    with partial.open("w", encoding="utf-8", newline="\n") as metadata:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(source)
            if path.suffix.lower() == ".png":
                output = Path("original_pngs") / relative
                target = destination / output
                target.parent.mkdir(parents=True, exist_ok=True)
                blob = path.read_bytes()
                with Image.open(io.BytesIO(blob)) as image:
                    image.load()
                    width, height = image.size
                write_new(target, blob)
                metadata.write(json_line({"file_name": output.as_posix(), "source_file": relative.as_posix(), "width": width, "height": height, "caption": None}))
                count += 1
            elif path.suffix.lower() == ".gal":
                frames = decode_gal(path)
                source_count += 1
                for image, details in frames:
                    suffix = "" if len(frames) == 1 else f"_frame_{details['frame_index']:04d}"
                    output = Path("rendered") / relative.parent / (path.stem + suffix + ".png")
                    save_png(image, destination / output)
                    metadata.write(json_line({"file_name": output.as_posix(), "source_file": relative.as_posix(), "width": image.width, "height": image.height, "caption": None, **details}))
                    count += 1
    partial.replace(destination / "metadata.jsonl")
    print(f"GAL: {source_count:,} layered files exported; {count:,} PNGs total", flush=True)
    return {"images": count, "gal_files": source_count}


def extract_parquet() -> dict:
    source = SOURCE / "game-character-sprites-golden"
    destination = DESTINATION / source.name
    copy_documentation(source, destination)
    counts = {}
    partial = destination / "metadata.jsonl.partial"
    with partial.open("w", encoding="utf-8", newline="\n") as metadata:
        for path in sorted((source / "data").glob("*.parquet")):
            split = path.stem.split("-")[0]
            folder = destination / "images" / split
            folder.mkdir(parents=True, exist_ok=True)
            count = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    image_value = row.pop("image")
                    blob = image_value["bytes"]
                    if not blob:
                        raise ValueError(f"Missing embedded image: {path}, row {count}")
                    with Image.open(io.BytesIO(blob)) as image:
                        image.load()
                        if image.format != "PNG" or image.size != (row["width"], row["height"]):
                            raise ValueError(f"Image metadata mismatch: {path}, row {count}")
                    output = Path("images") / split / f"sprite_{count:06d}.png"
                    write_new(destination / output, blob)
                    metadata.write(json_line({"file_name": output.as_posix(), "split": split, "row_id": count, **row}))
                    count += 1
            counts[split] = count
    partial.replace(destination / "metadata.jsonl")
    print(f"{source.name}: {sum(counts.values()):,} PNGs, with original captions and metadata", flush=True)
    return {"images": sum(counts.values()), "splits": counts}


def extract_lpc() -> dict:
    source = SOURCE / "lpc-4view"
    destination = DESTINATION / source.name
    copy_documentation(source, destination)
    partial = destination / "metadata.jsonl.partial"
    count = 0
    with zipfile.ZipFile(source / "images" / "train.zip") as archive, partial.open("w", encoding="utf-8", newline="\n") as metadata:
        import csv
        with (source / "captions" / "captions.csv").open(encoding="utf-8", newline="") as stream:
            captions = {row["image_path"]: row["text"] for row in csv.DictReader(stream)}
        with (source / "captions" / "captions_optimized.csv").open(encoding="utf-8", newline="") as stream:
            optimized = {row["image_path"]: row["text"] for row in csv.DictReader(stream)}
        for member in archive.infolist():
            if member.is_dir():
                continue
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts or ":" in member.filename or "\\" in member.filename:
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if relative.suffix.lower() != ".png":
                raise ValueError(f"Unexpected archive file: {member.filename}")
            if relative.name not in captions or relative.name not in optimized:
                raise ValueError(f"Missing LPC caption: {member.filename}")
            output = Path("images") / Path(*relative.parts)
            target = destination / output
            target.parent.mkdir(parents=True, exist_ok=True)
            blob = archive.read(member)  # zipfile checks the source CRC.
            with Image.open(io.BytesIO(blob)) as image:
                width, height = image.size
            write_new(target, blob)
            metadata.write(json_line({"file_name": output.as_posix(), "split": "train", "caption": captions[relative.name], "optimized_caption": optimized[relative.name], "width": width, "height": height, "license": "cc-by-sa-3.0"}))
            count += 1
            if count % 10000 == 0:
                print(f"lpc-4view: {count:,}/50,000 PNGs", flush=True)
        if count != len(captions) or count != len(optimized):
            raise ValueError("LPC image and caption counts differ")
    partial.replace(destination / "metadata.jsonl")
    return {"images": count, "splits": {"train": count}}


def extract_atlas(workers: int) -> dict:
    source = SOURCE / "pixel-art-16x16-1.4m"
    destination = DESTINATION / source.name
    copy_documentation(source, destination)
    # The banner is documentation, not a training image.
    docs = destination / "assets"
    docs.mkdir(exist_ok=True)
    write_new(docs / "banner.png", (source / "banner.png").read_bytes())
    tokens = np.load(source / "tokens.npy", mmap_mode="r", allow_pickle=False)
    palette = np.load(source / "palette.npy", allow_pickle=False)
    splits = np.load(source / "split.npy", mmap_mode="r", allow_pickle=False)
    captions = json.loads((source / "captions.json").read_text(encoding="utf-8"))
    subjects = json.loads((source / "objects.json").read_text(encoding="utf-8"))
    count = len(tokens)
    if tokens.shape != (count, 256) or len(splits) != count or len(captions) != count or len(subjects) != count:
        raise ValueError("Atlas image, caption, subject, and split counts differ")
    if set(np.unique(splits)) != {0, 1} or int(tokens.max()) >= len(palette):
        raise ValueError("Atlas has invalid split labels or palette indices")
    palette_rgba = np.column_stack((palette, np.full(len(palette), 255, dtype=np.uint8)))
    palette_rgba[0, 3] = 0
    chunk_size = 2500

    def extract_chunk(start: int) -> tuple[int, str]:
        stop = min(start + chunk_size, count)
        rgba = palette_rgba[tokens[start:stop]].reshape(-1, 16, 64)
        scanlines = np.zeros((stop - start, 16, 65), dtype=np.uint8)
        scanlines[:, :, 1:] = rgba
        lines = []
        folders = set()
        for local_index, row_id in enumerate(range(start, stop)):
            split = "validation" if splits[row_id] else "train"
            output = Path("images") / split / f"{row_id // 10000:05d}" / f"sprite_{row_id:07d}.png"
            target = destination / output
            if target.parent not in folders:
                target.parent.mkdir(parents=True, exist_ok=True)
                folders.add(target.parent)
            blob = png16(scanlines[local_index].tobytes())
            write_new(target, blob)
            # Independently decode one export per chunk against the NumPy source.
            if local_index == 0:
                with Image.open(io.BytesIO(blob)) as check:
                    if not np.array_equal(np.asarray(check), rgba[local_index].reshape(16, 16, 4)):
                        raise ValueError(f"Atlas PNG pixel mismatch at row {row_id}")
            lines.append(json_line({"file_name": output.as_posix(), "row_id": row_id, "split": split, "caption": captions[row_id], "subject": subjects[row_id], "width": 16, "height": 16, "license": "cc0-1.0"}))
        return stop - start, "".join(lines)

    completed = 0
    started = time.monotonic()
    last_report = started
    partial = destination / "metadata.jsonl.partial"
    with partial.open("w", encoding="utf-8", newline="\n") as metadata, ThreadPoolExecutor(max_workers=workers) as executor:
        for chunk_count, lines in executor.map(extract_chunk, range(0, count, chunk_size), buffersize=workers * 2):
            metadata.write(lines)
            completed += chunk_count
            now = time.monotonic()
            if now - last_report >= 15 or completed == count:
                elapsed = now - started
                print(f"pixel-art-16x16-1.4m: {completed:,}/{count:,} PNGs ({completed / count:.1%}), {completed / elapsed:,.0f}/sec", flush=True)
                last_report = now
    partial.replace(destination / "metadata.jsonl")
    split_counts = {"train": int(np.count_nonzero(splits == 0)), "validation": int(np.count_nonzero(splits == 1))}
    return {"images": count, "splits": split_counts, "png_pixel_checks": (count + chunk_size - 1) // chunk_size}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", choices=("GAL", "game-character-sprites-golden", "lpc-4view", "pixel-art-16x16-1.4m"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    DESTINATION.mkdir(exist_ok=True)
    functions = {"GAL": extract_gal, "game-character-sprites-golden": extract_parquet, "lpc-4view": extract_lpc, "pixel-art-16x16-1.4m": lambda: extract_atlas(args.workers)}
    summary_path = DESTINATION / "extraction_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name, extract in functions.items():
        if args.only and args.only != name:
            continue
        print(f"Extracting {name}...", flush=True)
        summary[name] = extract()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Extraction complete: {sum(item['images'] for item in summary.values()):,} PNGs in {DESTINATION}", flush=True)


if __name__ == "__main__":
    main()
