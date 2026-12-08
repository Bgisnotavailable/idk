"""Statically validate and safely render base/fine-tuned JavaScript generations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from pixel_lora.common import iter_jsonl, json_line, resolve_path, safe_child, write_json
from pixel_lora.matrix import parse_sprite


def compare_reference(sprite, path: Path, max_pixels: int) -> dict:
    import numpy as np
    from PIL import Image
    with Image.open(path) as reference:
        if reference.width * reference.height > max_pixels:
            return {"reference_available": False, "reference_error": "reference_exceeds_pixel_limit"}
        if reference.size != (sprite.width, sprite.height):
            return {"reference_available": True, "dimension_match": False, "exact_rgba": False}
        expected = np.array(reference.convert("RGBA"))
    actual = np.frombuffer(sprite.rgba_bytes(), dtype=np.uint8).reshape(sprite.height, sprite.width, 4)
    expected[expected[:, :, 3] == 0] = 0
    actual = actual.copy()
    actual[actual[:, :, 3] == 0] = 0
    visible_expected, visible_actual = expected[:, :, 3] > 0, actual[:, :, 3] > 0
    union = visible_expected | visible_actual
    intersection = visible_expected & visible_actual
    difference = np.abs(expected[:, :, :3].astype(np.float32) - actual[:, :, :3].astype(np.float32))
    return {"reference_available": True, "dimension_match": True, "exact_rgba": bool(np.array_equal(expected, actual)),
            "alpha_iou": float(intersection.sum() / union.sum()) if union.any() else 1.0,
            "visible_rgb_mae": float(difference[union].mean()) if union.any() else 0.0}


def evaluate(paths: list[Path], output: Path, reference_root: Path | None = None,
             max_dimension: int = 64, max_pixels: int = 4096, max_code_bytes: int = 200000) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Evaluation output must be empty: {output}")
    database = sqlite3.connect(output / "metrics.sqlite")
    database.execute("CREATE TABLE metrics(model TEXT, id TEXT, prompt TEXT, valid INTEGER, mae REAL, PRIMARY KEY(model,id))")
    models = {}
    preview_tiles = []
    try:
        with (output / "per_example.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for record, reference in iter_jsonl(paths, max_line_bytes=max_code_bytes * 2):
                if record is None:
                    raise ValueError(f"Invalid generation record: {reference}")
                model = record.get("model")
                if model not in ("base", "finetuned"):
                    raise ValueError("Generation records must declare model='base' or 'finetuned'")
                identity = str(record.get("id", ""))
                if not identity:
                    raise ValueError("Generation record is missing its prompt id")
                counters = models.setdefault(model, {"counts": Counter(), "reasons": Counter(), "mae_sum": 0.0, "iou_sum": 0.0})
                counters["counts"]["examples"] += 1
                result = {"model": model, "id": identity, "complete": record.get("finish_reason") == "eos", "valid": False}
                counters["counts"]["complete"] += result["complete"]
                mae = None
                try:
                    if not result["complete"]:
                        raise ValueError("generation_did_not_finish_with_eos:" + str(record.get("finish_reason")))
                    sprite = parse_sprite(record.get("code"), max_dimension=max_dimension, max_pixels=max_pixels, max_code_bytes=max_code_bytes)
                    result.update(valid=True, **sprite.statistics())
                    filename = hashlib.sha256((model + "\0" + identity).encode()).hexdigest() + ".png"
                    relative = Path("renders") / model / filename
                    sprite.render(output / relative)
                    result["render"] = relative.as_posix()
                    counters["counts"]["valid"] += 1
                    if len(preview_tiles) < 40:
                        preview_tiles.append((model, identity, output / relative))
                    if reference_root is not None and record.get("image"):
                        try:
                            image_path = safe_child(reference_root, record["image"])
                            metrics = compare_reference(sprite, image_path, max_pixels)
                            result.update(metrics)
                            if metrics.get("reference_available"):
                                counters["counts"]["with_reference"] += 1
                            if metrics.get("dimension_match"):
                                counters["counts"]["matching_dimensions"] += 1
                                counters["counts"]["exact_rgba"] += metrics["exact_rgba"]
                                counters["mae_sum"] += metrics["visible_rgb_mae"]
                                counters["iou_sum"] += metrics["alpha_iou"]
                                mae = metrics["visible_rgb_mae"]
                        except (OSError, ValueError) as error:
                            result.update(reference_available=False, reference_error=str(error))
                except ValueError as error:
                    reason = str(error).split(":")[0]
                    result["error"] = str(error)
                    counters["reasons"][reason] += 1
                try:
                    database.execute("INSERT INTO metrics VALUES(?,?,?,?,?)", (model, identity, str(record.get("prompt", "")), int(result["valid"]), mae))
                except sqlite3.IntegrityError as error:
                    raise ValueError(f"Duplicate model/prompt id: {model}/{identity}") from error
                stream.write(json_line(result))
        database.commit()
        pairs = database.execute("SELECT COUNT(*),AVG(f.valid-b.valid),AVG(CASE WHEN f.mae IS NOT NULL AND b.mae IS NOT NULL THEN f.mae-b.mae END),SUM(f.mae IS NOT NULL AND b.mae IS NOT NULL) FROM metrics b JOIN metrics f ON b.id=f.id AND b.prompt=f.prompt WHERE b.model='base' AND f.model='finetuned'").fetchone()
        report = {"execution_policy": "No JavaScript execution. Strict approved-kernel validation plus bounded JSON literal rendering in Python.",
                  "models": {}, "paired": {"matching_prompt_ids_and_text": pairs[0], "finetuned_minus_base_validity": pairs[1],
                                           "finetuned_minus_base_rgb_mae": pairs[2], "pairs_with_comparable_references": pairs[3] or 0}}
        for model, values in models.items():
            counts = values["counts"]
            comparable = counts["matching_dimensions"]
            report["models"][model] = {**dict(counts), "validity_rate": counts["valid"] / counts["examples"],
                                       "completion_rate": counts["complete"] / counts["examples"],
                                       "exact_rgba_rate": counts["exact_rgba"] / counts["with_reference"] if counts["with_reference"] else None,
                                       "mean_visible_rgb_mae": values["mae_sum"] / comparable if comparable else None,
                                       "mean_alpha_iou": values["iou_sum"] / comparable if comparable else None,
                                       "errors": dict(values["reasons"])}
        report["paired"]["unpaired_or_different_prompt_records"] = sum(item["counts"]["examples"] for item in models.values()) - 2 * pairs[0]
        if preview_tiles:
            from PIL import Image, ImageDraw
            tile_size = 144
            sheet = Image.new("RGB", (tile_size * 5, tile_size * ((len(preview_tiles) + 4) // 5)), "#dddddd")
            draw = ImageDraw.Draw(sheet)
            for index, (model, identity, path) in enumerate(preview_tiles):
                x, y = (index % 5) * tile_size, (index // 5) * tile_size
                with Image.open(path) as image:
                    factor = max(1, min(112 // image.width, 112 // image.height))
                    preview = image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)
                    sheet.paste(preview, (x + 8, y + 24), preview)
                draw.text((x + 8, y + 4), model + " " + identity[:10], fill="black")
            sheet.save(output / "contact_sheet.png")
        write_json(output / "report.json", report)
        return report
    finally:
        database.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="Repeat for separate base/fine-tuned files")
    parser.add_argument("--output", default="reports/evaluation")
    parser.add_argument("--reference-root", help="prepared_folder, if reference PNGs are available")
    parser.add_argument("--max-dimension", type=int, default=64)
    parser.add_argument("--max-pixels", type=int, default=4096)
    parser.add_argument("--max-code-bytes", type=int, default=200000)
    args = parser.parse_args()
    report = evaluate([resolve_path(path) for path in args.input], resolve_path(args.output), resolve_path(args.reference_root) if args.reference_root else None,
                      args.max_dimension, args.max_pixels, args.max_code_bytes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
