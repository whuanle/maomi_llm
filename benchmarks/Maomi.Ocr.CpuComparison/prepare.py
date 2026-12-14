from pathlib import Path
import struct
import json
import hashlib
import yaml
import sys
from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np

root, d, work = map(Path, sys.argv[1:])
work.mkdir(parents=True, exist_ok=False)


def sha(b):
    return hashlib.sha256(b).hexdigest()


m = json.loads((d / "export-manifest.json").read_text())
for f, k in [
    ("static-48x320.onnx", "static_sha256"),
    ("model-f32.gguf", "sha256"),
    ("original.onnx", "original_sha256"),
]:
    h = sha((d / f).read_bytes())
    assert h == m[k]
    print(f, h)
labels = yaml.safe_load((d / "upstream-inference.yml").read_text(encoding="utf8"))[
    "PostProcess"
]["character_dict"]
canon = b"".join(
    struct.pack("<I", len(c.encode())) + c.encode() for c in ["blank"] + labels + [" "]
)
assert sha(canon) == m["dictionary_sha256"] and len(labels) == 18383
print(len(labels), sha(canon))
(work / "dict.txt").write_bytes(("\n".join(labels) + "\n").encode())
dest = work / "data"
dest.mkdir(exist_ok=True)
rows = []


def add(key, w, h, pixels, truth):
    assert len(pixels) == w * h * 3 and w * 48 <= 320 * h and truth.strip()
    (dest / (key + ".rgb")).write_bytes(pixels)
    rows.append(f"{key}\t{w}\t{h}\t{truth}\t{sha(pixels)}")


def save():
    (dest / "rows.tsv").write_bytes(("\n".join(rows) + "\n").encode())
    print("rows", len(rows))


base = Path(__file__).resolve().parents[2] / "tests/fixtures/real-models/ocr"
for x in json.loads((base / "manifest.json").read_text(encoding="utf8"))["raw_assets"]:
    if x["pixel_format"] != "RGB24" or not x["key"].startswith("line-"):
        continue
    w, h, s = x["width"], x["height"], x["stride_bytes"]
    b = (base / x["path"]).read_bytes()
    assert sha(b) == x["sha256"]
    add(
        x["key"],
        w,
        h,
        b"".join(b[y * s : y * s + w * 3] for y in range(h)),
        x["truth"]["text"],
    )


def crops(group, path, spec):
    img = Image.open(root / path).convert("RGB")
    for i, (x, y, r, b, t) in enumerate(spec):
        a = img.crop((x, y, r, b))
        add(group + str(i), *a.size, a.tobytes(), t)


crops(
    "product-",
    "examples/sample.jpg",
    [
        (17, 23, 315, 80, "纯臻营养护发素"),
        (20, 78, 180, 107, "产品信息/参数"),
        (18, 139, 129, 170, "每瓶22元"),
        (140, 140, 271, 169, "1000瓶起订"),
        (22, 171, 87, 204, "【品牌】"),
        (103, 172, 198, 203, "代加工方式"),
        (22, 203, 86, 233, "【品名】"),
        (102, 203, 244, 234, "纯臻营养护发素"),
        (21, 235, 123, 265, "【产品编号】"),
        (140, 234, 252, 265, "YM-X-3011"),
        (22, 266, 108, 294, "【净含量】"),
        (119, 265, 188, 295, "220ml"),
        (22, 296, 123, 327, "【适用人群】"),
        (138, 296, 261, 327, "适合所有肤质"),
        (21, 329, 123, 357, "【主要成分】"),
        (22, 452, 147, 484, "发足够的滋养"),
    ],
)
spec = []
for y, texts in zip(
    [29, 73, 117, 161, 205, 249],
    [
        ["Item", "Qty", "Unit price", "Amount"],
        ["Notebook", "12", "3.50", "42.00"],
        ["Pencil", "40", "0.80", "32.00"],
        ["Stapler", "2", "15.90", "31.80"],
        ["Paper A4", "5", "26.00", "130.00"],
        ["Total", "", "", "235.80"],
    ],
):
    for x, r, t in zip([14, 214, 315, 464], [122, 268, 424, 558], texts):
        if t:
            spec.append((x, y - 17, r, y + 17, t))
crops("table-", "test/assets/v3/table-wireless.png", spec)
crops(
    "book-",
    "test/assets/v3/unwarp.jpg",
    [
        (180, 116, 309, 136, "The disappearing sum"),
        (543, 506, 670, 530, "Look! No bottom."),
        (298, 542, 330, 570, "94"),
        (700, 549, 735, 575, "95"),
    ],
)
texts = [
    "文字识别",
    "北京欢迎你",
    "上海浦东新区",
    "配送中",
    "账户余额",
    "清华大学",
    "发票号码",
    "合计金额",
    "重庆火锅",
    "快速开始",
    "中华人民共和国",
    "机器学习",
    "车牌A1234",
    "订单号913",
    "版本V2.0",
    "3月15日",
    "CPU测试",
    "图像OCR",
    "数量12件",
    "第5页",
    "OpenAI",
    "Data 2026",
    "Hello World",
    "NET 10.0",
    "A0O1Il",
    "Q4_K_M",
    "ABC-123",
    "99.95%",
    "12:34:56",
    "2026/12/12",
    "+86 138",
    "7.50元",
]
rng = np.random.default_rng(1212)
for i, t in enumerate(texts):
    f = ImageFont.truetype(
        "C:/Windows/Fonts/"
        + ["msyh.ttc", "simsun.ttc", "simhei.ttf", "simkai.ttf"][i % 4],
        32,
    )
    x, y, r, b = f.getbbox(t)
    w = r - x + 14
    h = max(b - y + 14, (w * 48 + 319) // 320, 40)
    a = Image.new("RGB", (w, h), (249, 250, 251))
    ImageDraw.Draw(a).text(
        (7 - x, (h - (b - y)) // 2 - y), t, font=f, fill=(29, 40, 56)
    )
    v = np.asarray(a)
    for group, p in [
        ("clean", v),
        (
            "lowres",
            cv2.resize(
                v,
                (max(1, round(w * 0.35)), round(h * 0.35)),
                interpolation=cv2.INTER_AREA,
            ),
        ),
        (
            "noise",
            np.clip(
                cv2.GaussianBlur(v, (5, 5), 1.4) * 0.36
                + 120
                + rng.normal(0, 17, v.shape),
                0,
                255,
            ).astype("uint8"),
        ),
        (
            "tilt",
            cv2.warpAffine(
                v,
                cv2.getRotationMatrix2D((w / 2, h / 2), (-1) ** i * 5, 0.91),
                (w, h),
                borderValue=(249, 250, 251),
            ),
        ),
    ]:
        add(f"{group}-{i}", p.shape[1], p.shape[0], p.tobytes(), t)
save()
