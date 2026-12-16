"""Compare multimodal GGUF pairs using a local CPU-only llama-server."""

import argparse
import base64
from contextlib import contextmanager
from io import BytesIO
import hashlib
import json
import statistics
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

SAMPLES = [
    ("Maomi OCR 2026", 40),
    ("中文文字识别", 38),
    ("金额 128.50 元", 32),
    ("订单编号 AB-73019", 28),
    ("2026-12-15 14:08", 26),
    ("Total USD 1,238.90", 22),
    ("上海市浦东新区\n世纪大道 100 号", 32),
    ("Invoice No. XQ-5042\nQty 8   Price 25.60", 26),
    ("易混字符 O0Il1 B8S5", 24),
    ("发票号码 03758142  校验码 9826", 18),
]


def samples(font):
    for text, size in SAMPLES:
        face = ImageFont.truetype(font, size)
        box = ImageDraw.Draw(Image.new("RGB", (1, 1))).multiline_textbbox(
            (0, 0), text, font=face, spacing=12
        )
        img = Image.new("RGB", (box[2] - box[0] + 48, box[3] - box[1] + 40), "white")
        ImageDraw.Draw(img).multiline_text(
            (24 - box[0], 20 - box[1]), text, fill="black", font=face, spacing=12
        )
        buf = BytesIO()
        img.save(buf, "PNG")
        yield text, buf.getvalue()


def distance(left, right):
    row = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        new = [i]
        for j, b in enumerate(right, 1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (a != b)))
        row = new
    return row[-1]


def normalize(text):
    return "".join(text.split())


def edge_options(page=False):
    """OvisOCR3 on a memory-constrained x86 CPU."""
    return [
        "--batch-size",
        "128",
        "--ubatch-size",
        "128",
        "--threads-http",
        "1",
        "--poll",
        "0",
        "--poll-batch",
        "0",
        "--no-cache-prompt",
        "--cache-ram",
        "0",
        "--no-repack",
        "--image-min-tokens",
        "256" if page else "16",
        "--image-max-tokens",
        "1024" if page else "128",
    ]


@contextmanager
def server(args, log):
    edge = getattr(args, "edge", False)
    page = getattr(args, "page", False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        args.server,
        "-m",
        args.model,
        "--mmproj",
        args.mmproj,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        "ocr",
        "-ngl",
        "0",
        "--device",
        "none",
        "--no-mmproj-offload",
        "--offline",
        "--no-webui",
        "--parallel",
        "1",
        "--ctx-size",
        ("2048" if page else "512") if edge else "4096",
        "--threads",
        str(args.threads),
        "--threads-batch",
        str(args.threads),
    ]
    if edge:
        cmd.extend(edge_options(page))
    elif args.min_tokens:
        cmd.extend(["--image-min-tokens", str(args.min_tokens)])
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with log.open("xb") as output, subprocess.Popen(
        cmd, stdout=output, stderr=subprocess.STDOUT
    ) as proc:
        try:
            deadline = time.monotonic() + 300
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with client.open(url + "/health", timeout=2) as r:
                        if json.load(r).get("status") == "ok":
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError(f"Server failed to start. See {log}")
            yield client, url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def recognize(client, url, image, prompt, max_tokens=96):
    data = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    content = [
        {"type": "image_url", "image_url": {"url": data}},
        {"type": "text", "text": prompt},
    ]
    body = {
        "model": "ocr",
        "temperature": 0,
        "max_tokens": max_tokens,
        "seed": 42,
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with client.open(req, timeout=120) as r:
            choice = json.load(r)["choices"][0]
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read().decode(errors="replace")) from e
    return (
        choice["message"]["content"],
        choice["finish_reason"],
        round((time.perf_counter() - start) * 1000, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="llama-server")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prompt", default="OCR:")
    parser.add_argument("--min-tokens", type=int)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--font", help="TrueType font with Chinese and Latin glyphs")
    source.add_argument(
        "--cases", type=Path, help="JSON array of {image, text}, paths relative to JSON"
    )
    args = parser.parse_args()
    if args.cases:
        cases = []
        for c in json.loads(args.cases.read_text(encoding="utf-8")):
            image = (args.cases.parent / c["image"]).read_bytes()
            if "sha256" in c and hashlib.sha256(image).hexdigest() != c["sha256"]:
                parser.error(f"Image checksum mismatch: {c['image']}")
            cases.append((c["text"], image))
    else:
        cases = list(samples(args.font))
    if not cases or any(not normalize(t) for t, _ in cases):
        parser.error("Expected non-empty OCR references")
    if args.output.exists():
        parser.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with server(args, args.output.with_suffix(".log")) as (client, url):
        for text, image in cases:
            result, reason, ms = recognize(client, url, image, args.prompt)
            errors = distance(normalize(text), normalize(result))
            rows.append(
                dict(expected=text, actual=result, errors=errors, finish=reason, ms=ms)
            )
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    report = dict(
        model=args.model.name,
        mmproj=args.mmproj.name,
        threads=args.threads,
        font=args.font,
        prompt=args.prompt,
        min_tokens=args.min_tokens,
        cases=len(rows),
        exact=sum(r["errors"] == 0 for r in rows),
        cer=sum(r["errors"] for r in rows) / sum(len(normalize(t)) for t, _ in cases),
        median_ms=statistics.median(r["ms"] for r in rows),
        truncated=sum(r["finish"] != "stop" for r in rows),
        results=rows,
    )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'{report["exact"]}/{len(rows)}  CER={report["cer"]:.2%}')


if __name__ == "__main__":
    main()
