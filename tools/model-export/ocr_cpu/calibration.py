"""Generate a deterministic, synthetic business-text calibration split."""

from pathlib import Path
import argparse
import random
from PIL import Image, ImageDraw, ImageFont

FIELDS = [
    "入库批号 采购单位 质检记录 复核人 包装规格",
    "发货地址 合同金额 纳税识别号 收款方",
    "本月实际生产数量合计 应收账款 预计交付日期",
    "产品型号 设备编号 物料编码 仓库名称",
    "支付方式 银行转账 户名 发票代码 费用明细",
    "物流运单 目的地 收件人 服务网点 联系电话",
    "操作员 批次 生产线 检查结果 合格 返工 备注",
    "财务专用 电子凭证 合同有效期 税额",
    "Sales order Delivery note Item code Reference Total",
    "Product details Assembly date Revision Status",
    "Quantity Unit price Shipping charges Tax Amount",
    "Invoice number Received Payment due Account",
    "申请日期：请仔细核对以下资料并签字确认。",
    "供应商名称与地址 结算日期 折扣 小计",
    "Inspection report: voltage, temperature and pressure",
    "Stock available / Reserved / Dispatched",
    "工艺说明 零部件序列号 试验环境 签收时间",
    "费用报销单 部门 项目 主管审批 凭证号",
    "请在收到货物后检查外包装是否完好。",
    "Purchase request Cost center Batch ID USD",
    "序号|品名|单价|数量|小计|合计",
    "服务时间 08:00-18:00 节假日除外",
    "企业名称 有限责任公司 统一社会信用代码",
    "Customer Name: Example Ltd. PO Number",
]


def generate(folder, fonts):
    rng = random.Random(20261215)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "calibration.tsv").open("x", encoding="utf8", newline="\n") as f:
        for i in range(72):
            text = FIELDS[i % len(FIELDS)]
            code = "".join(rng.choices("ABCDEFGHJKMNPQRSTUVWXYZ", k=3)) + str(
                rng.randrange(10000, 99999)
            )
            lines = [
                text,
                f"{code}  {rng.randrange(1,90000)}.{rng.randrange(100):02d}  2026-{rng.randrange(1,13):02d}-{rng.randrange(1,29):02d}",
            ]
            if i % 3 == 0:
                lines.append(FIELDS[(i + 7) % len(FIELDS)])
            if i % 3 == 1:
                lines = [text + " " + code]
            font = ImageFont.truetype(
                str(fonts[(i // len(FIELDS) + i) % len(fonts)]), rng.randrange(20, 37)
            )
            data = "\n".join(lines)
            box = ImageDraw.Draw(Image.new("L", (1, 1))).multiline_textbbox(
                (0, 0), data, font=font, spacing=9
            )
            image = Image.new(
                "RGB", (box[2] - box[0] + 38, box[3] - box[1] + 36), "white"
            )
            ImageDraw.Draw(image).multiline_text(
                (19 - box[0], 18 - box[1]), data, font=font, fill="black", spacing=9
            )
            path = folder / f"{i:03}.png"
            image.save(path)
            print(path, " ".join(lines), sep="\t", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("fonts", nargs="+", type=Path)
    a = p.parse_args()
    generate(a.folder, a.fonts)
