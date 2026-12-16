"""Additional holdout for business strings. No text reuse from calibration."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

CASES = [
    "柜台流水号：B0I1L8-590276",
    "实付金额 ￥78,406.09\n找零 ￥0.00",
    "仓位 D-03-29\n净重 17.85 kg",
    "客户：邱鑫垚\n经办：翟钰霖",
    "开户行：昆山市花桥支行\n尾号 0097",
    "深圳市南山区粤海街道科苑路16号",
    "有效期至 2029/02/28 23:59",
    "校准偏差 ±0.05 mm\n环境温度 23.8℃",
    "SKU: R7-QX-408B\nLOT: 004215",
    "Refund EUR 2,310.08\nVAT 13%",
    "退货原因：玻璃瓶破损，缺少封签。",
    "分拣区 ⑦号架 3层\n托盘 090076",
    "发往：贵州省黔南州瓮安县",
    "设备 SN: 5S2Z-0O8B\n版本 v1.08.07",
    "门诊收费收据\n医保支付 152.30 元",
]


STRESS = [
    "退料单号 TK-0426673\n可退数量 306 箱",
    "质保截止日 2028-02-29\n维修记录 A-275-08",
    "价税合计 62,035.71 元\n不含税 54,898.86 元",
    "待办事项：请在周五前完成盘点。",
    "签收地：重庆市渝北区龙山街道",
    "Receipt #308491\nPaid by card **** 7301",
    "型号 T8-55W\n输入电压 220V 50Hz",
    "标称容量 4.7 μF\n误差 ±10%",
    "快递单号：SF137405622809",
    "Bin A7 / Shelf C\nLot 9G-241228-X",
    "用途：研发样机，不得销售。",
    "开票日期 2026年11月30日",
    "出库 2,718.00 kg\n结余 6,290.54 kg",
    "请核对机柜编号及电源指示灯。",
    "Balance: $103.08\nDiscount: 7.5%",
]


def render(out, fonts, stress=False):
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for i, text in enumerate(STRESS if stress else CASES):
        font = ImageFont.truetype(str(fonts[i % len(fonts)]), [24, 30, 32, 28][i % 4])
        box = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox(
            (0, 0), text, font=font, spacing=11
        )
        image = Image.new("RGB", (box[2] - box[0] + 48, box[3] - box[1] + 42), "white")
        ImageDraw.Draw(image).multiline_text(
            (24 - box[0], 21 - box[1]), text, font=font, fill="black", spacing=11
        )
        if stress:
            angle = [-1.4, 0.7, 1.2][i % 3]
            image = image.rotate(
                angle, Image.Resampling.BICUBIC, expand=True, fillcolor="white"
            )
            image = image.resize(
                tuple(round(n * 0.65) for n in image.size), Image.Resampling.LANCZOS
            )
            image = image.filter(ImageFilter.GaussianBlur(0.45))
            buf = BytesIO()
            image.save(buf, "JPEG", quality=50)
            image = Image.open(BytesIO(buf.getvalue())).convert("RGB")
        path = out / f"{i}.png"
        image.save(path)
        cases.append(
            dict(
                image=path.name,
                text=text,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    (out / "cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("fonts", nargs="+", type=Path)
    p.add_argument(
        "--stress",
        action="store_true",
        help="New strings with rotation, downsampling, blur and JPEG artifacts",
    )
    a = p.parse_args()
    render(a.out, a.fonts, a.stress)
