"""CPU-safe utilities for the local pixel-art QLoRA workflow."""

MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
PROMPT_PREFIX = "Draw this pixel art in JavaScript using a palette and a 2D pixel matrix: "
SYSTEM_PROMPT = (
    "You generate pixel art as JavaScript. Return only JavaScript, without Markdown. "
    "Use literal RGBA palette and 2D pixels arrays in createSprite(), returning ImageData. "
    "Include drawSprite(ctx, x = 0, y = 0), using putImageData and disabling smoothing. "
    "Use the complete pixel matrix; do not omit rows, abbreviate arrays, or use external resources."
)
