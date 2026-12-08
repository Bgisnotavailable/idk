"""Validate a bounded JavaScript data contract and render it without executing JS.

Node's vm module is not a security boundary. Generated programs are never sent to
eval, a browser, Node, or an OS process. Only JSON literals and the exact approved
rendering kernel are accepted; all other JavaScript is rejected.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re


KERNEL = """function createSprite() {
  const palette = PALETTE_LITERAL;
  const pixels = PIXELS_LITERAL;
  const width = WIDTH_LITERAL, height = HEIGHT_LITERAL;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      data.set(palette[pixels[y][x]], (y * width + x) * 4);
    }
  }
  return new ImageData(data, width, height);
}
function drawSprite(ctx, x = 0, y = 0) {
  ctx.imageSmoothingEnabled = false;
  ctx.putImageData(createSprite(), x, y);
}
"""

LEXEME = re.compile(
    r"[ \t\v\f\r\n\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+|"
    r"//[^\r\n\u2028\u2029]*|/\*[\s\S]*?\*/|[A-Za-z_$][A-Za-z_0-9$]*|[0-9]+|"
    r"\+\+|===|!==|==|!=|<=|>=|=>|&&|\|\||[-+*/=<>!.,;:()\[\]{}]"
)


def _tokens(code: str) -> list[str]:
    output = []
    position = 0
    previous_end = 0
    while position < len(code):
        match = LEXEME.match(code, position)
        if match is None:
            raise ValueError(f"unsupported_javascript_token_at:{position}")
        token = match.group()
        position = match.end()
        if token[0].isspace() or token[0] == "\ufeff" or token.startswith("//") or token.startswith("/*"):
            continue
        if output and (output[-1] == "return" or token == "++"):
            if any(character in code[previous_end:match.start()] for character in "\r\n\u2028\u2029"):
                raise ValueError("line_break_changes_javascript_semantics")
        output.append(token)
        previous_end = match.end()
    return output


def _reject_constant(value: str):
    raise ValueError(f"non_json_numeric_constant:{value}")


@dataclass
class Sprite:
    width: int
    height: int
    palette: list[list[int]]
    pixels: list[list[int]]

    def rgba_bytes(self) -> bytes:
        return b"".join(bytes(self.palette[index]) for row in self.pixels for index in row)

    def statistics(self) -> dict:
        visible = sum(self.palette[index][3] != 0 for row in self.pixels for index in row)
        return {"width": self.width, "height": self.height, "palette_colors": len(self.palette),
                "visible_pixels": visible, "transparent_fraction": 1 - visible / (self.width * self.height)}

    def render(self, path: Path) -> None:
        from PIL import Image
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.frombytes("RGBA", (self.width, self.height), self.rgba_bytes()).save(path, format="PNG")


def parse_sprite(code: str, max_dimension: int = 64, max_pixels: int = 4096,
                 max_palette: int = 256, max_code_bytes: int = 2 * 1024 * 1024) -> Sprite:
    if not isinstance(code, str) or len(code.encode("utf-8")) > max_code_bytes:
        raise ValueError("code_exceeds_byte_limit")
    text = code.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:javascript|js)?\s*\n([\s\S]*?)\n```", text)
        if match is None:
            raise ValueError("incomplete_code_fence")
        text = match.group(1)
    dimensions = re.findall(r"\bconst\s+width\s*=\s*([0-9]+)\s*,\s*height\s*=\s*([0-9]+)\s*;", text)
    if len(dimensions) != 1:
        raise ValueError("missing_literal_dimensions")
    width, height = map(int, dimensions[0])
    if not (1 <= width <= max_dimension and 1 <= height <= max_dimension and width * height <= max_pixels):
        raise ValueError("dimensions_exceed_limit")
    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    spans = []
    literals = {}
    for name in ("palette", "pixels"):
        matches = list(re.finditer(r"\bconst\s+" + name + r"\s*=\s*", text))
        if len(matches) != 1:
            raise ValueError(f"missing_literal_{name}")
        start = matches[0].end()
        try:
            literal, length = decoder.raw_decode(text[start:])
        except (ValueError, RecursionError) as error:
            raise ValueError(f"invalid_{name}_json") from error
        literals[name] = literal
        spans.append((start, start + length, name.upper() + "_LITERAL"))
    normalized = text
    for start, end, replacement in sorted(spans, reverse=True):
        normalized = normalized[:start] + replacement + normalized[end:]
    expected = KERNEL.replace("WIDTH_LITERAL", str(width)).replace("HEIGHT_LITERAL", str(height))
    if _tokens(normalized) != _tokens(expected):
        raise ValueError("unsupported_render_program: only the approved createSprite/drawSprite kernel is accepted")
    palette, pixels = literals["palette"], literals["pixels"]
    if not isinstance(palette, list) or not 1 <= len(palette) <= max_palette:
        raise ValueError("invalid_palette_size")
    for color in palette:
        if not isinstance(color, list) or len(color) != 4 or any(type(channel) is not int or not 0 <= channel <= 255 for channel in color):
            raise ValueError("invalid_rgba_color")
    if not isinstance(pixels, list) or len(pixels) != height:
        raise ValueError("incomplete_pixel_matrix_height")
    for row in pixels:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("incomplete_pixel_matrix_width")
        if any(type(index) is not int or not 0 <= index < len(palette) for index in row):
            raise ValueError("invalid_palette_index")
    return Sprite(width, height, palette, pixels)
