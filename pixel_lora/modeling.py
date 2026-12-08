"""GPU imports and weight downloads occur only inside explicit runtime calls."""
from __future__ import annotations

from typing import Any


def load_quantized_model(model_id: str, max_sequence_length: int, seed: int = 42):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("GPU execution requires requirements-gpu.txt in a CUDA environment; local development does not need PyTorch") from error
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available. No model weights have been requested. Use a configured NVIDIA GPU runtime later.")
    capability = torch.cuda.get_device_capability()
    if capability[0] < 7:
        raise RuntimeError("This FP16 QLoRA configuration requires a supported NVIDIA GPU (T4 or newer)")
    # Import Unsloth before transformers/PEFT so its training patches are applied.
    from unsloth import FastLanguageModel
    torch.manual_seed(seed)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id, max_seq_length=max_sequence_length, dtype=torch.float16,
        load_in_4bit=True, trust_remote_code=False, use_safetensors=True,
        device_map={"": torch.cuda.current_device()}, attn_implementation="sdpa",
    )
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected a 4-bit model; refusing to train or infer with an unexpected full-precision load")
    quantization = getattr(model.config, "quantization_config", {})
    if hasattr(quantization, "to_dict"):
        quantization = quantization.to_dict()
    if quantization.get("bnb_4bit_quant_type") != "nf4" or not quantization.get("bnb_4bit_use_double_quant"):
        raise RuntimeError("Expected Unsloth NF4 double quantization for QLoRA")
    return model, tokenizer, FastLanguageModel, torch


def ensure_matching_vocabulary(reference: Any, loaded: Any) -> None:
    loaded_vocabulary = loaded.get_vocab()
    if any(loaded_vocabulary.get(token) != index for token, index in reference.get_vocab().items()):
        raise ValueError("GPU model tokenizer IDs differ from the tokenizer used to prepare the dataset")
