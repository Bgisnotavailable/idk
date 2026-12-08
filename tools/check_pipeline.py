"""Check background/framing behavior and compare real browser Canvas output."""

from __future__ import annotations

import base64
import argparse
import html
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from extract_datasets import DESTINATION, ROOT
from prepare_dataset import normalize, process, remove_plain_background


def check_transforms() -> None:
    source = np.full((5, 5, 4), (220, 220, 220, 255), dtype=np.uint8)
    source[1:4, 1:4] = (0, 0, 0, 255)
    source[2, 2] = (220, 220, 220, 255)
    cleaned, details = remove_plain_background(source)
    assert details["removed_pixels"] == 16
    assert cleaned[2, 2].tolist() == [220, 220, 220, 255], "Enclosed sprite color was removed"
    assert np.all(cleaned[0] == 0)
    normalized, framing = normalize(cleaned)
    assert normalized.shape == (8, 8, 4)
    x, y = framing["destination_offset"]
    assert np.array_equal(normalized[y:y+3, x:x+3], source[1:4, 1:4])
    assert framing["scale"] == 1
    varied = source.copy()
    varied[0, 0] = (0, 255, 0, 255)
    unchanged, details = remove_plain_background(varied)
    assert details is None and np.array_equal(unchanged, varied)
    blank = np.zeros((16, 16, 4), dtype=np.uint8)
    assert normalize(blank)[0] is None
    print("PASS: background connectivity, enclosed colors, native pixels, framing, and blank-image filtering", flush=True)


def browser_check() -> None:
    output = ROOT / "artifacts" / "browser_check"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in ("game-character-sprites-golden", "lpc-4view", "pixel-art-16x16-1.4m", "GAL"):
        manifest = DESTINATION / name / "metadata.jsonl"
        if not manifest.exists():
            manifest = manifest.with_suffix(manifest.suffix + ".partial")
        with manifest.open(encoding="utf-8") as stream:
            source = json.loads(next(stream))
        item = process((name, source))
        if "rejected" in item:
            raise ValueError(item)
        (output / (name + ".png")).write_bytes(item["png"])
        records.append({"name": name, "png": "data:image/png;base64," + base64.b64encode(item["png"]).decode("ascii"), "code": item["code"], "width": item["width"], "height": item["height"]})
    javascript = "const samples = " + json.dumps(records, separators=(",", ":")) + ";\n" + r"""
(async () => {
  const results = [];
  for (const sample of samples) {
    const original = document.createElement('canvas');
    const rendered = document.createElement('canvas');
    original.width = rendered.width = sample.width;
    original.height = rendered.height = sample.height;
    const referenceContext = original.getContext('2d', {willReadFrequently: true});
    const resultContext = rendered.getContext('2d', {willReadFrequently: true});
    const image = new Image();
    image.src = sample.png;
    await image.decode();
    referenceContext.drawImage(image, 0, 0);
    const drawSprite = new Function(sample.code + '\nreturn drawSprite;')();
    drawSprite(resultContext);
    const expected = referenceContext.getImageData(0, 0, sample.width, sample.height).data;
    const actual = resultContext.getImageData(0, 0, sample.width, sample.height).data;
    let mismatchedBytes = 0;
    for (let i = 0; i < expected.length; i++) {
      if (expected[i] !== actual[i]) mismatchedBytes++;
    }
    results.push({dataset: sample.name, width: sample.width, height: sample.height, mismatchedBytes});
    if (mismatchedBytes) throw new Error(JSON.stringify(results));
  }
  document.querySelector('#result').textContent = JSON.stringify({status: 'passed', results});
})().catch(error => {
  document.querySelector('#result').textContent = JSON.stringify({status: 'failed', error: String(error)});
});
"""
    (output / "check.js").write_text(javascript, encoding="utf-8")
    page = output / "check.html"
    page.write_text('<!doctype html><meta charset="utf-8"><title>PNG / JavaScript verification</title><pre id="result">pending</pre><script src="check.js"></script>', encoding="utf-8")
    candidates = (Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"), Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
    browser = next((candidate for candidate in candidates if candidate.exists()), None)
    if browser is None:
        raise FileNotFoundError("Chrome or Edge is required for the Canvas check")
    command = [str(browser), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-networking", "--allow-file-access-from-files", "--user-data-dir=" + str(output / "profile-local"), "--disk-cache-dir=" + str(output / "cache-local"), "--virtual-time-budget=10000", "--dump-dom", page.as_uri()]
    stdout_path, stderr_path = output / "browser_stdout.html", output / "browser_stderr.txt"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        browser_process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        try:
            browser_process.wait(timeout=50)
        except subprocess.TimeoutExpired:
            # Only terminate the specific browser tree launched for this check.
            subprocess.run(["taskkill", "/PID", str(browser_process.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            raise RuntimeError("Browser check timed out; browser subprocesses may be restricted") from None
    match = re.search(r'<pre id="result">(.*?)</pre>', stdout_path.read_text(encoding="utf-8"), re.DOTALL)
    if not match or match.group(1) == "pending":
        raise RuntimeError(f"Browser check did not complete; exit={browser_process.returncode}")
    report = json.loads(html.unescape(match.group(1)))
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report["status"] != "passed":
        raise ValueError(report)
    print("PASS: browser Canvas rendering matches PNGs from all four source formats", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", action="store_true", help="Also run the optional actual Chromium Canvas check")
    args = parser.parse_args()
    check_transforms()
    if args.browser:
        browser_check()
