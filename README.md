# PixelLora local QLoRA infrastructure

This project prepares description-to-JavaScript pixel-art examples for
`Qwen/Qwen2.5-Coder-7B-Instruct`. The existing 1,463,665 examples remain in
`prepared_folder/jsonl`. New training subsets are written to `training_data/`.

Local development needs neither CUDA nor model weights. `train.py` and
`inference.py` default to dry runs; their `--run` flags explicitly enable GPU
model loading. Google Colab has not been configured by these scripts.

| Script | Purpose |
| --- | --- |
| `analyze_dataset.py` | Stream schema/source/dimension/caption statistics and measure full Qwen chat token lengths |
| `prepare_training.py` | Filter examples, select reproducible subsets, and assign independent families to train/validation/test |
| `train.py` | Train an Unsloth NF4 QLoRA adapter with FP16 and assistant-only labels |
| `inference.py` | Generate with the original model, the adapter, or both |
| `evaluate.py` | Validate the restricted JavaScript contract, render PNGs without executing JavaScript, and compare models |

## Local Windows setup

Run commands from the project directory in the VS Code terminal. Python 3.11 is
recommended for compatibility with the later GPU environment; the new scripts
support Python 3.10+. Existing extraction scripts and their environment are
independent and may require Python 3.14.

```powershell
py -3.11 -m venv .venv-local
.\.venv-local\Scripts\python.exe -m pip install -r requirements-local.txt
```

Select `.venv-local` as the VS Code Python interpreter. The remaining local
examples use `python` for that selected/activated environment. There is no
PyTorch, Unsloth, bitsandbytes, or CUDA dependency in `requirements-local.txt`.
`requirements-common.txt` contains the shared CPU tokenizer/rendering libraries;
`requirements-gpu.txt` is a separate installation for a future GPU runtime.
Jinja2 is required to compile Qwen's chat template even when only its tokenizer
is used. Preparation checks this before scanning the dataset. A notice that no
PyTorch/TensorFlow/Flax backend is installed is expected locally.

If reusing the older extraction `venv` with `datasets` 5.x, its Hub dependency
conflicts with Transformers 4.57. Use the separate `.venv-local` above, or align
the existing environment with the compatible dataset utility version:

```powershell
python -m pip install -r requirements-local.txt "datasets>=3.6,<4.4"
python -m pip check
```

Download **only the tokenizer**:

```powershell
python analyze_dataset.py --download-tokenizer --download-only
```

The downloader requests only `tokenizer_config.json`, `tokenizer.json`,
`vocab.json`, `merges.txt`, and optional tokenizer special-token/template files.
It never requests `.safetensors`, `.bin`, `.pt`, or model configuration/weights.
Assets and their hashes are saved under
`.cache/tokenizers/qwen2.5-coder-7b-instruct`. `--revision <commit>` can pin a
tokenizer revision. All ordinary tokenizer loads are local-only; they do not
fall back to a different model or silently initiate a download.

The managed agent environment may deny outbound connections even when your VS
Code terminal can access Hugging Face and PyPI. Run setup/download commands in
your connected terminal, or copy tokenizer assets from another connected machine. A different
tokenizer must not be used as a stand-in for Qwen token-length measurements.

## Analyze the dataset

```powershell
python analyze_dataset.py --output reports/dataset_analysis.json
```

This scans all shards one JSONL line at a time. It records schema variants,
source counts, dimensions, supplied-versus-filename captions, caption length
statistics, malformed records, and context-fit counts. By default, tokenization
uses a reproducible uniform sample of 32 examples **per source**; only file
offsets are retained for sampling. Token statistics include the full official
Qwen chat template and the system instruction used for training, not just the
JavaScript. Source-specific percentiles describe the sample, not the full
corpus. Length histograms are accumulated instead of storing all token arrays.

```powershell
# Exact token statistics over every valid example; potentially expensive.
python analyze_dataset.py --token-samples-per-source 0 --output reports/all_tokens.json

# Quick bounded inspection.
python analyze_dataset.py --max-records 1000 --output reports/first_1000.json

# Schema inspection works before tokenizer dependencies/assets are installed.
python analyze_dataset.py --schema-only --max-records 1000
```

`--max-records` inspects a prefix and is intentionally reported as limited; it
is not a representative sample of the complete dataset. To inspect a specific
shard, use `--input prepared_folder/jsonl/train-00006.jsonl`. Very large sprite
sheets may have extremely long token sequences; sampling limits the number of
tokenized examples, while each chosen example is measured in full.

## Prepare a training subset

```powershell
python prepare_training.py --config configs/dataset.json
python prepare_training.py --config configs/dataset.json --max-examples 2000 --seed 123 --output training_data/experiment_123
```

The default preset requests 10,000 examples at 90%/5%/5% train/validation/test,
with a 4,096-token context. It keeps complete matrices, dimensions 8–64, at most
4,096 pixels and 256 palette entries, and at least eight visible pixels. It
rejects malformed messages, reserved chat-token injection, filename-only or
placeholder captions, captions that are too short/long/repetitive, unsupported
render programs, checksum/dimension mismatches, and examples that exceed the
context. Caption checks are heuristics; they do not establish semantic
image/description agreement. No model is downloaded for filtering.

All settings are in `configs/dataset.json`; unlisted settings inherit the
documented `DEFAULTS` in `prepare_training.py`. Important controls:

| Setting | Effect |
| --- | --- |
| `include_sources`, `exclude_sources` | Select dataset sources |
| `per_source_limits` | Maximum accepted examples per source, across splits |
| `max_per_group` | Cap variants from a single family, across splits |
| `min_dimension`, `max_dimension`, `max_pixels`, `max_palette` | Restrict suitable sprites |
| `min_visible_pixels`, `max_transparent_fraction` | Exclude blank/nearly blank sprites |
| `min_caption_words`, `min_caption_chars`, `max_caption_chars`, `min_unique_word_fraction` | Caption filters |
| `require_original_caption` | Exclude filename labels by default |
| `max_sequence_length` | Reject complete examples over this token budget |
| `group_overrides`, `family_aliases` | Merge known related identities across records/sources |
| `max_scan_records` | Development-only prefix scan; its manifest is marked limited |

The full corpus is indexed incrementally in SQLite. Selection then visits
candidates by a stable seeded hash and tokenizes candidates until split budgets
are met or candidates are exhausted. Sampling ranks use source identities, not
machine-specific absolute paths. The existing train/validation assignment is
replaced so it cannot preserve existing variant leakage.

Family grouping joins `extracted_folder/*/metadata.jsonl`:

* Atlas examples with the same normalized subject stay together.
* Golden sprites keep each upstream source collection together, because reliable
  character/animation IDs were not retained in the prepared schema.
* GAL actor IDs/projects keep directional views and frames together.
* LPC and unidentified records use a conservative whole-source group.

Known groups cannot appear in multiple splits. Coarse grouping can reduce the
number of independent groups. The manifest reports actual counts and shortfalls;
examples are never moved across family boundaries just to fill a quota. An empty
split stops preparation. Cross-source identity relationships not present in
metadata require explicit aliases; automatic character recognition is not claimed.

`configs/group_overrides.example.jsonl` shows the override schema. Use the same
`group_id` for known related records across sources. An override merges the
**entire known family**, preventing a partial override from moving just one
animation frame across splits. `family_aliases` maps existing family IDs to
shared IDs, e.g. `{"atlas-subject:hero a":"character:hero_a"}`.

Output contains:

```text
training_data/pixel_art_qlora/
  train.jsonl
  validation.jsonl
  test.jsonl
  tokenizer/             # small tokenizer assets only
  manifest.json          # counts, filtering reasons, groups, hashes, token limits
  preparation.sqlite    # local grouping/selection audit index
```

Each record retains its complete assistant code and source metadata, adds the
system instruction, and records `example_id`, `group_id`, `token_length`, and
`assistant_tokens`. New output directories must be empty. Failed preparations
retain an `.incomplete` marker and cannot be trained. If the index scan completed,
reuse it and restart split selection with the same configuration:

```powershell
python prepare_training.py --config configs/dataset.json --reuse-index
```

New scans persist `index_state.json`. Reuse checks the configuration, tokenizer
fingerprint, and input/metadata file sizes and modification times. It rewrites
partial split files from the deterministic selection order, without repeating
the corpus scan. An incomplete index requires a new output directory.

For the older failure caused by missing Jinja2, recovery also supports a completed
legacy index with empty split files and no selected records. Its original
configuration must be unchanged: the old version did not save configuration
provenance. Recovery checks sampled ranks, group assignments and filters, and
marks this limitation in the final manifest. Original legacy scan/rejection
totals are unavailable. Use a new output directory for a changed experiment.
`max_examples` is a maximum, not a guarantee of exact counts.

## Inspect training locally

```powershell
python train.py --config configs/train_t4.json --dry-run
```

This checks configuration and the prepared manifest without importing GPU
libraries, probing CUDA, downloading weights, or training. Before a subset has
been prepared, the dry run reports `ready: false` and explains what is missing.

The T4 preset uses 4-bit NF4 double quantization, FP16 compute/training,
LoRA rank 16/alpha 32 on Qwen attention/MLP projections, batch size one, gradient
accumulation 16, and Unsloth gradient checkpointing. It uses neither BF16 nor
FlashAttention 2. Actual memory use must be checked on the eventual GPU runtime.

Assistant labels cover assistant content and its end-of-turn token. System and
user tokens, assistant headers, and padding are masked with `-100`. The code
uses the official tokenizer chat template, verifies token-boundary consistency,
and preserves labels in the custom collator. There is no packing or automatic
sequence truncation. Training re-tokenizes each complete example, rejects
over-length records, and checks that lengths agree with preparation.
Validation retains loss values only, avoiding accumulation of full vocabulary
logits in GPU memory.

## Later, in a configured GPU runtime

These are future commands, not actions performed locally. A Linux/Colab NVIDIA
runtime with Python 3.11 and a CUDA-compatible PyTorch installation is the
intended GPU environment. No notebook, Drive mount, account connection, or Colab
runtime has been configured.

Copy this code, `configs/`, and the selected subset's three JSONL files,
`manifest.json`, and `tokenizer/` to the runtime. The original 1.46M-example
corpus, original extraction manifests, SQLite index, and PNGs are unnecessary for
training. Reference PNGs are optional inputs to evaluation.

```bash
python -m pip install -r requirements-gpu.txt
python train.py --config configs/train_t4.json --dry-run
python train.py --config configs/train_t4.json --run
```

The GPU dependency ranges target the Unsloth 2025 API and Transformers 4.56–4.57
used here. They have not been installed or exercised on a GPU in this local
environment. Keep PyTorch compatible with the runtime's CUDA driver and let pip
resolve the listed constraints together. Record the resolved environment for
long-running experiments rather than forcing incompatible packages with
`--no-deps`.

Only `--run` can request model weights. CUDA availability is checked before the
model loader is called; absent CUDA produces an error without requesting weights.
`max_steps > 0` overrides the configured epoch count. Adjust hyperparameters in
`configs/train_t4.json` and use a separate output directory for a new experiment.
Logging stays local (`report_to="none"`). The test split is never used by Trainer.

Checkpoints live in `runs/qwen_pixel_art/checkpoint-<step>/` and contain adapter,
optimizer, scheduler, FP16 scaler, RNG and Trainer state. Press Ctrl+C once for
a graceful checkpoint at the next optimizer-step boundary. A hard kill/OOM can
recover only from the last complete checkpoint:

```bash
python train.py --config configs/train_t4.json --run --resume auto
python train.py --config configs/train_t4.json --run --resume runs/qwen_pixel_art/checkpoint-500
```

`auto` skips incomplete checkpoints. Resume requires the same training settings,
tokenizer fingerprint and split hashes; a changed experiment needs a new output
directory. `save_total_limit` controls retention. Checkpoints and outputs should
be put on persistent storage before using an ephemeral Colab runtime.

The final export is `runs/qwen_pixel_art/adapter/`: LoRA weights, PEFT adapter
configuration, tokenizer assets and `pixel_lora.json` provenance. It does not
merge or export a full 7B model. This export is for inference; optimizer recovery
uses a complete checkpoint instead.

## Inference

Plan locally without loading weights:

```powershell
python inference.py --prompt "A red armored knight with a silver sword"
```

Later in the GPU runtime:

```bash
python inference.py --run --mode base --tokenizer-dir training_data/pixel_art_qlora/tokenizer --prompt "A red armored knight with a silver sword" --output outputs/base.jsonl
python inference.py --run --mode finetuned --adapter runs/qwen_pixel_art/adapter --prompt "A red armored knight with a silver sword" --output outputs/finetuned.jsonl
python inference.py --run --mode both --adapter runs/qwen_pixel_art/adapter --tokenizer-dir training_data/pixel_art_qlora/tokenizer --prompts training_data/pixel_art_qlora/test.jsonl --limit 20 --output outputs/comparison.jsonl
```

Base mode uses the canonical Qwen model; fine-tuned mode loads the adapter and
its base in 4-bit. `both` loads/releases models sequentially. Both receive the
same prompt/system settings, seed and generation parameters. Greedy decoding is
the default; set `--temperature` and `--top-p` for sampling. `--prompts` also
accepts ordinary JSONL rows with `id` and `prompt` fields.

The generation budget plus the complete prompt must fit the configured context.
Prompt text is never silently shortened. A generation that hits its token limit
is recorded as `finish_reason="length_limit"`, retained for diagnosis, and treated
as incomplete by evaluation. No generated JavaScript is executed by inference.
Output files must not already exist.

## Safe evaluation and base/adapter comparison

```powershell
python evaluate.py --input outputs/comparison.jsonl --reference-root prepared_folder --output reports/comparison
# Or provide independently generated files:
python evaluate.py --input outputs/base.jsonl --input outputs/finetuned.jsonl --output reports/separate_comparison
```

Evaluation accepts only numeric literal RGBA palettes, complete rectangular 2D
index matrices, literal dimensions, and the exact `createSprite`/`drawSprite`
rendering kernel used by the dataset (see `pixel_lora/matrix.py`). Whitespace,
comments outside literals, and a single code fence are permitted. Alternate
JavaScript programs, imports, I/O, dynamic expressions, additional statements,
infinite loops and network calls are rejected. Dimensions, palette indices,
code size and pixel counts are bounded before rendering. This is an intentional
restricted format, not a general JavaScript sandbox. Node `vm`, `eval`, a
browser and generated subprocesses are never used.
Line breaks that change `return` or postfix-increment behavior are rejected.

Python reconstructs accepted matrices into RGBA PNGs. Outputs include per-example
results, `renders/`, a small nearest-neighbor `contact_sheet.png`, an audit SQLite
database, and `report.json`. The report compares completion/validity rates and,
when reference PNGs are available at matching dimensions, exact RGBA agreement,
visible RGB MAE and alpha-mask IoU. Base/fine-tuned differences are paired by both
prompt ID and prompt text; unmatched prompts and metric denominators are reported.
Missing references produce unavailable metrics, not invented zero errors. Pixel
agreement measures fidelity to the supplied reference; several valid drawings
can satisfy the same description.

## Focused CPU checks

```powershell
python -m pytest -q
```

The fixtures cover assistant/padding loss masks, multi-turn masking, refusal to
truncate, reproducible sampling, family separation/alias merging, caption
filters, malicious JavaScript rejection, completion-limit handling, paired
evaluation, tokenizer download allowlisting, CUDA guards and incomplete
checkpoint recovery. They use a clearly identified test tokenizer when official
assets are unavailable. The separate real-Qwen mask integration check is skipped
until the actual tokenizer is cached. These tests do not start model training or
download model weights, and do not restart the earlier full-dataset JavaScript
verification job.
