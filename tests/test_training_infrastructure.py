from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
import sqlite3
import sys
import types

import pytest

from analyze_dataset import analyze, quantiles
from evaluate import evaluate
from pixel_lora.common import ROOT, json_line, safe_child
from pixel_lora.grouping import create_metadata_index, family_for_record, group_split
from pixel_lora.matrix import KERNEL, parse_sprite
from pixel_lora.modeling import load_quantized_model
from pixel_lora.tokenization import TOKENIZER_FILES, canonical_messages, download_tokenizer, encode_assistant_only, load_tokenizer, pad_features
from prepare_training import DEFAULTS, cheap_filter, prepare
from train import resolve_checkpoint, training_signature


class FixtureTokenizer:
    """Deterministic test double; never reported as real Qwen token measurements."""
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        assert kwargs.get("truncation") is False
        ids = []
        for message in messages:
            ids += [1] + [ord(character) + 10 for character in message["role"] + "\n" + message["content"]] + [2, 20]
        if add_generation_prompt:
            ids += [1] + [ord(character) + 10 for character in "assistant\n"]
        return ids


def sprite_code(value=200):
    palette = [[0, 0, 0, 0], [value % 256, value // 256, 20, 255]]
    matrix = [[1, 0], [0, 1]]
    return KERNEL.replace("PALETTE_LITERAL", json.dumps(palette)).replace("PIXELS_LITERAL", json.dumps(matrix)).replace("WIDTH_LITERAL", "2").replace("HEIGHT_LITERAL", "2")


def record(value=200, family="hero"):
    code = sprite_code(value)
    return {"messages": [{"role": "user", "content": f"Draw a bright red fantasy character {family}."}, {"role": "assistant", "content": code}],
            "source_dataset": "pixel-art-16x16-1.4m", "source_image": f"images/train/{value}.png", "caption_source": "original",
            "image": f"images/{value}.png", "width": 2, "height": 2, "rgba_sha256": hashlib.sha256(parse_sprite(code).rgba_bytes()).hexdigest()}


def test_assistant_mask_and_padding_preserve_targets():
    tokenizer = FixtureTokenizer()
    messages = canonical_messages(record())
    encoded = encode_assistant_only(tokenizer, messages)
    prefix = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, truncation=False)
    assert encoded["labels"][:len(prefix)] == [-100] * len(prefix)
    assert encoded["labels"][len(prefix):] == encoded["input_ids"][len(prefix):]
    shorter = {name: values[:-9] for name, values in encoded.items()}
    padded = pad_features([encoded, shorter], 0)
    assert padded["labels"][1][-9:] == [-100] * 9
    assert padded["attention_mask"][1][-9:] == [0] * 9


def test_long_matrices_raise_instead_of_truncating():
    original = record()
    with pytest.raises(ValueError, match="never truncated"):
        encode_assistant_only(FixtureTokenizer(), canonical_messages(original), max_length=32)
    assert original["messages"][-1]["content"] == sprite_code()


def test_multi_turn_mask_excludes_all_user_turns():
    tokenizer = FixtureTokenizer()
    messages = [{"role": "user", "content": "one"}, {"role": "assistant", "content": "answer1"},
                {"role": "user", "content": "two"}, {"role": "assistant", "content": "answer2"}]
    encoded = encode_assistant_only(tokenizer, messages)
    first_end = len(tokenizer.apply_chat_template(messages[:2], truncation=False))
    second_start = len(tokenizer.apply_chat_template(messages[:3], add_generation_prompt=True, truncation=False))
    assert all(value == -100 for value in encoded["labels"][first_end:second_start])
    assert any(value != -100 for value in encoded["labels"][:first_end])
    assert any(value != -100 for value in encoded["labels"][second_start:])


@pytest.mark.parametrize("extra", ["\nrequire('fs').writeFileSync('pwned','yes');", "\nwhile(true){}", "\nfetch('https://example.com');"])
def test_generated_javascript_is_never_executed(extra, tmp_path):
    with pytest.raises(ValueError):
        parse_sprite(sprite_code() + extra)
    assert not (tmp_path / "pwned").exists()


def test_incomplete_matrix_and_bad_indices_are_rejected():
    with pytest.raises(ValueError, match="height"):
        parse_sprite(sprite_code().replace("[[1, 0], [0, 1]]", "[[1, 0]]"))
    with pytest.raises(ValueError, match="palette_index"):
        parse_sprite(sprite_code().replace("[[1, 0], [0, 1]]", "[[5, 0], [0, 1]]"))
    assert parse_sprite("```javascript\n" + sprite_code() + "\n```").width == 2


@pytest.mark.parametrize("code", [
    sprite_code().replace("return new", "return\nnew"),
    sprite_code().replace("return new", "return/*\n*/new"),
    sprite_code().replace("y++)", "y\n++)"),
    sprite_code() + "//\rfetch('https://example.com');",
])
def test_javascript_line_terminators_cannot_hide_or_change_behavior(code):
    with pytest.raises(ValueError):
        parse_sprite(code)


def test_group_override_merges_entire_related_family(tmp_path):
    folder = tmp_path / "metadata" / "pixel-art-16x16-1.4m"
    folder.mkdir(parents=True)
    rows = [{"file_name": "front.png", "subject": "hero"}, {"file_name": "back.png", "subject": "hero"}, {"file_name": "other.png", "subject": "other"}]
    (folder / "metadata.jsonl").write_text("".join(json_line(row) for row in rows))
    override = tmp_path / "overrides.jsonl"
    override.write_text(json_line({"source_dataset": folder.name, "source_image": "front.png", "group_id": "same-character"})
                        + json_line({"source_dataset": folder.name, "source_image": "other.png", "group_id": "same-character"}))
    connection = sqlite3.connect(":memory:")
    create_metadata_index(connection, folder.parent, override)
    families = {family_for_record(connection, {"source_dataset": folder.name, "source_image": row["file_name"]})[0] for row in rows}
    assert len(families) == 1
    assert len({group_split(family, 42, {"train": .8, "validation": .1, "test": .1}) for family in families}) == 1


def preparation_fixture(tmp_path):
    input_folder = tmp_path / "input"
    input_folder.mkdir()
    metadata = tmp_path / "metadata" / "pixel-art-16x16-1.4m"
    metadata.mkdir(parents=True)
    tokenizer_folder = tmp_path / "tokenizer"
    tokenizer_folder.mkdir()
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        (tokenizer_folder / filename).write_text("{}")
    rows = [record(group * 2 + variant + 100, f"hero-{group}") for group in range(60) for variant in range(2)]
    (input_folder / "data.jsonl").write_text("".join(json_line(row) for row in rows), encoding="utf-8")
    (metadata / "metadata.jsonl").write_text("".join(json_line({"file_name": row["source_image"], "subject": f"hero-{index // 2}"}) for index, row in enumerate(rows)))
    configuration = {**DEFAULTS, "input": str(input_folder), "metadata_root": str(metadata.parent), "tokenizer_dir": str(tokenizer_folder),
                     "fractions": {"train": .6, "validation": .2, "test": .2}, "max_examples": 60,
                     "min_dimension": 1, "min_visible_pixels": 1}
    return configuration


def test_streaming_preparation_is_reproducible_and_has_disjoint_groups(tmp_path):
    configuration = preparation_fixture(tmp_path)
    outputs = []
    for name, seed in (("first", 42), ("second", 42), ("different", 99)):
        path = tmp_path / name
        result = prepare({**configuration, "seed": seed, "output": str(path)}, FixtureTokenizer())
        assert result["group_leakage"] is False
        assert 0 < sum(result["splits"].values()) <= 60
        if seed == 42:
            assert sum(result["splits"].values()) == 60
        assert sum(result["shortfalls"].values()) == 60 - sum(result["splits"].values())
        outputs.append(path)
    for split in ("train", "validation", "test"):
        assert (outputs[0] / f"{split}.jsonl").read_bytes() == (outputs[1] / f"{split}.jsonl").read_bytes()
    assert (outputs[0] / "train.jsonl").read_bytes() != (outputs[2] / "train.jsonl").read_bytes()
    groups = {}
    for split in ("train", "validation", "test"):
        groups[split] = {json.loads(line)["group_id"] for line in (outputs[0] / f"{split}.jsonl").read_text().splitlines()}
    assert groups["train"].isdisjoint(groups["validation"] | groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])


@pytest.mark.parametrize("legacy", [False, True])
def test_reusing_index_after_dependency_failure_skips_corpus_scan(tmp_path, monkeypatch, legacy):
    configuration = {**preparation_fixture(tmp_path), "output": str(tmp_path / "interrupted")}

    class MissingTemplateDependency(FixtureTokenizer):
        def apply_chat_template(self, *args, **kwargs):
            raise ImportError("missing template dependency")

    with pytest.raises(ImportError):
        prepare(configuration, MissingTemplateDependency())
    folder = Path(configuration["output"])
    if legacy:
        (folder / "index_state.json").unlink()

    def unexpected_rescan(*args, **kwargs):
        raise AssertionError("Recovery must not scan the corpus or import grouping metadata again")

    monkeypatch.setattr("prepare_training.iter_jsonl", unexpected_rescan)
    if not legacy:
        with pytest.raises(ValueError, match="changed after indexing"):
            prepare({**configuration, "seed": 99}, FixtureTokenizer(), reuse_index=True)
    result = prepare(configuration, FixtureTokenizer(), reuse_index=True)
    assert result["reused_index"] is True
    assert result["legacy_index_recovery"] is legacy
    assert result["group_leakage"] is False
    assert sum(result["splits"].values()) == 60
    assert not (folder / ".incomplete").exists()


def test_chat_template_dependency_is_checked_before_a_corpus_scan(monkeypatch, tmp_path):
    class MissingTemplateDependency:
        chat_template = "<|im_start|> template <|im_end|>"
        unk_token_id = -1

        def encode(self, *args, **kwargs):
            return [1]

        def apply_chat_template(self, *args, **kwargs):
            raise ImportError("jinja2 is not installed")

    module = types.ModuleType("transformers")
    module.Qwen2TokenizerFast = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: MissingTemplateDependency())
    monkeypatch.setitem(sys.modules, "transformers", module)
    (tmp_path / "tokenizer.json").write_text("{}")
    with pytest.raises(RuntimeError, match="python -m pip install -r requirements-local.txt"):
        load_tokenizer(tmp_path)


def test_quality_filters_reject_filename_and_empty_captions():
    assert cheap_filter({**record(), "caption_source": "filename"}, {**DEFAULTS, "min_dimension": 1}) == "non_original_caption"
    row = record()
    row["messages"][0]["content"] = "unknown"
    assert cheap_filter(row, {**DEFAULTS, "min_dimension": 1}) == "caption_too_short"


def test_safe_evaluation_pairs_models_and_detects_length_limit(tmp_path):
    code = sprite_code()
    rows = [
        {"id": "a", "model": "base", "prompt": "red hero", "code": code, "finish_reason": "length_limit"},
        {"id": "a", "model": "finetuned", "prompt": "red hero", "code": code, "finish_reason": "eos"},
        {"id": "b", "model": "base", "prompt": "green hero", "code": code, "finish_reason": "eos"},
        {"id": "b", "model": "finetuned", "prompt": "green hero", "code": code, "finish_reason": "eos"},
    ]
    source = tmp_path / "generations.jsonl"
    source.write_text("".join(json_line(row) for row in rows))
    report = evaluate([source], tmp_path / "evaluation")
    assert report["models"]["base"]["validity_rate"] == .5
    assert report["models"]["base"]["completion_rate"] == .5
    assert report["models"]["finetuned"]["validity_rate"] == 1
    assert report["paired"]["matching_prompt_ids_and_text"] == 2
    assert report["paired"]["finetuned_minus_base_validity"] == .5
    assert report["models"]["base"]["mean_visible_rgb_mae"] is None


def test_reference_metrics_compare_rendered_pixels_and_reject_path_escape(tmp_path):
    code = sprite_code()
    parse_sprite(code).render(tmp_path / "references" / "sprite.png")
    rows = [{"id": "same", "model": "base", "prompt": "red hero", "code": code,
             "finish_reason": "eos", "image": "sprite.png"},
            {"id": "escape", "model": "base", "prompt": "red hero", "code": code,
             "finish_reason": "eos", "image": "../sprite.png"}]
    source = tmp_path / "generations.jsonl"
    source.write_text("".join(json_line(row) for row in rows))
    result = evaluate([source], tmp_path / "evaluation", tmp_path / "references")
    assert result["models"]["base"]["with_reference"] == 1
    assert result["models"]["base"]["exact_rgba_rate"] == 1
    assert result["models"]["base"]["mean_visible_rgb_mae"] == 0
    assert result["models"]["base"]["mean_alpha_iou"] == 1


def test_tokenizer_downloader_has_no_weight_file_requests(monkeypatch, tmp_path):
    calls = []
    module = types.ModuleType("huggingface_hub")
    errors = types.ModuleType("huggingface_hub.errors")
    errors.EntryNotFoundError = type("EntryNotFoundError", (Exception,), {})

    def download(repository, filename, revision, local_dir):
        calls.append(filename)
        (Path(local_dir) / filename).write_text("{}")

    module.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    download_tokenizer(tmp_path / "tokenizer")
    assert calls == list(TOKENIZER_FILES)
    assert not any(name.endswith((".bin", ".safetensors", ".pt")) for name in calls)


def test_gpu_guard_fails_before_importing_unsloth(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="No model weights have been requested"):
        load_quantized_model("not-downloaded", 4096)


def test_resume_skips_incomplete_checkpoint_and_signatures_bind_data(tmp_path):
    complete = tmp_path / "checkpoint-100"
    incomplete = tmp_path / "checkpoint-200"
    complete.mkdir()
    incomplete.mkdir()
    for filename in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt", "adapter_config.json", "adapter_model.safetensors"):
        (complete / filename).touch()
    (incomplete / "trainer_state.json").touch()
    assert resolve_checkpoint(tmp_path, "auto") == complete
    manifest = {"split_sha256": {"train": "a"}, "tokenizer_fingerprint": "b", "system_prompt": "c"}
    assert training_signature({"seed": 42}, manifest) != training_signature({"seed": 43}, manifest)
    with pytest.raises(ValueError):
        safe_child(tmp_path, "../outside.png")


def test_analysis_schema_mode_never_loads_a_tokenizer(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json_line(record()))
    result = analyze([path], tokenizer=None)
    assert result["scanned_records"] == 1
    assert result["token_measurement"] == "unavailable_schema_only"
    assert result["token_lengths"] == {}


def test_token_analysis_preserves_existing_system_and_counts_histograms(tmp_path):
    row = record()
    row["messages"].insert(0, {"role": "system", "content": "A custom existing system instruction."})
    path = tmp_path / "data.jsonl"
    path.write_text(json_line(row))
    result = analyze([path], tokenizer=FixtureTokenizer(), token_samples_per_source=0)
    assert result["invalid"] == {}
    bucket = result["token_lengths"][row["source_dataset"]]
    assert bucket["measured_examples"] == 1
    assert bucket["chat_tokens"]["max"] == len(FixtureTokenizer().apply_chat_template(row["messages"], truncation=False))
    assert quantiles(Counter({10: 2, 100: 1}))["p50"] == 10


def test_real_qwen_chat_mask_when_tokenizer_is_available():
    folder = ROOT / ".cache/tokenizers/qwen2.5-coder-7b-instruct"
    if not (folder / "tokenizer.json").exists():
        pytest.skip("Official Qwen tokenizer not cached; network access is unavailable in this environment")
    pytest.importorskip("transformers")
    pytest.importorskip("jinja2", minversion="3.1")
    from pixel_lora.tokenization import load_tokenizer
    tokenizer = load_tokenizer(folder)
    messages = canonical_messages(record())
    encoded = encode_assistant_only(tokenizer, messages)
    assert 0 < sum(label != -100 for label in encoded["labels"]) < len(encoded["labels"])
    target = tokenizer.decode([label for label in encoded["labels"] if label != -100], skip_special_tokens=False)
    assert target == messages[-1]["content"] + "<|im_end|>\n"
