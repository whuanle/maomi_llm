"""Freeze local evaluation assets before loading any of the candidate models."""
import hashlib
import json
from pathlib import Path
import shutil

from download import write_json


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/community-reference/data"


def main():
    from PIL import Image, ImageDraw, ImageFont
    OUT.mkdir(parents=True, exist_ok=True)
    # Preserve the original license/corpus rather than silently substituting data.
    original = ROOT / "artifacts/model-research/translation/evaluation-corpus.jsonl"
    shutil.copyfile(original, OUT / "translation.jsonl")
    decisions = []
    templates = {
        "billing": ["I was charged twice for the same order.", "Please send me a VAT invoice.", "My payment was declined.", "The refund has not reached my bank.", "You billed the wrong credit card.", "I need to update my payment method.", "An unexpected fee appears on my statement.", "My subscription renewed at the wrong price."],
        "shipping": ["My parcel has not arrived.", "The tracking number does not work.", "Please change the delivery address.", "The courier delivered to the wrong house.", "When will my order ship?", "The package was lost in transit.", "Can you deliver on Saturday?", "The parcel arrived three days late."],
        "technical": ["The application crashes when I sign in.", "The screen stays black after startup.", "I cannot reset my password.", "The USB port does not detect my device.", "The latest update broke audio playback.", "How do I connect this printer to Wi-Fi?", "The download stops with an error code.", "My account login fails even with the right password."]
    }
    for label, texts in templates.items():
        for index, text in enumerate(texts):
            decisions.append({"id": f"routing-{label}-{index}", "truth": label, "language": "en", "license": "CC0-1.0", "request": {
                "state": text, "questions": {"route": {"type": "choice", "instructions": "Which support department should handle this request?", "criteria": {
                    "billing": "Payments, invoices, charges, subscriptions and refunds",
                    "shipping": "Delivery status, couriers, addresses, lost or delayed parcels",
                    "technical": "Software errors, account access, device setup and malfunctions"}}}}})
    # Fixed interleaving avoids evaluating a long run of one class first.
    decisions.sort(key=lambda row: (int(row["id"].rsplit("-", 1)[1]), row["truth"]))
    chinese = {"billing": ["同一个订单被扣了两次钱。", "请为我开具增值税发票。", "退款还没有到账。", "订阅续费的金额不正确。"],
               "shipping": ["我的包裹还没有送到。", "请修改收货地址。", "物流单号查询不到。", "快递送到了错误的地址。"],
               "technical": ["软件登录时闪退。", "打印机无法连接无线网络。", "更新以后没有声音。", "点击下载按钮会显示错误代码。"]}
    for label, texts in chinese.items():
        for index, text in enumerate(texts):
            decisions.append({"id": f"routing-zh-{label}-{index}", "truth": label, "language": "zh", "license": "CC0-1.0", "request": {
                "state": text, "questions": {"route": {"type": "choice", "instructions": "Which support department should handle this request?", "criteria": {
                    "billing": "Payments, invoices, charges, subscriptions and refunds", "shipping": "Delivery status, couriers, addresses, lost or delayed parcels",
                    "technical": "Software errors, account access, device setup and malfunctions"}}}}})
    human_cases = [("Please connect me to a real person.", True), ("I want to speak to a human agent.", True), ("Stop the bot and get me a representative.", True),
                   ("Can a support specialist call me?", True), ("I need a person, not an automated reply.", True), ("Transfer this conversation to a human.", True),
                   ("The chatbot answer solved my problem.", False), ("What time does the store open?", False), ("Please email my invoice.", False),
                   ("My parcel is late.", False), ("Where can I find the setup guide?", False), ("Thank you, that was all I needed.", False)]
    for index, (text, truth) in enumerate(human_cases):
        decisions.append({"id": f"human-{index}", "kind": "noul", "truth": truth, "language": "en", "license": "CC0-1.0", "request": {
            "state": text, "questions": {"route": {"type": "noul", "instructions": "Is the customer asking to speak to a human support agent?",
            "criteria": {"true": "Explicit request to talk to a real person or support representative", "false": "No request to speak to a human"}}}}})
    for level, texts in enumerate([["I am calm and happy with the service.", "Everything is fine, thank you.", "No problem at all, I am relaxed."],
                                   ["I am a little annoyed about this delay.", "This is mildly irritating.", "I feel slightly frustrated."],
                                   ["I am angry about the repeated failures.", "This makes me very upset.", "I am really mad about this problem."],
                                   ["I am absolutely furious and outraged!", "This is completely unacceptable! I am livid!", "I am enraged by this terrible treatment!"]]):
        for index, text in enumerate(texts):
            decisions.append({"id": f"emotion-{level}-{index}", "kind": "score", "truth": level, "language": "en", "license": "CC0-1.0", "request": {
                "state": text, "questions": {"route": {"type": "score", "instructions": "How angry is the customer?", "criteria": ["calm", "annoyed", "angry", "furious"]}}}})
    (OUT / "decision.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in decisions), "utf-8")
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 28)
    texts = [
        "猫咪智能助手", "中文文字识别", "Hello world", "OpenAI 12345", "模型引擎性能测试", "Invoice total: 128.50 USD",
        "订单编号 A20261208001", "Meeting starts at 09:30.", "CPU threads: 4, memory: 64 GB", "联系电话：13800138000",
        "温度 23.5°C，湿度 60%", "Email: support@example.com", "请保留大小写、数字和标点。", "Version 3.8.0 / build 2026-12-08",
        "第一行：模型加载速度\n第二行：运行时间与内存消耗", "Item    Quantity    Price\nApple     2         12.00\nOrange    3         15.00",
        "收据 RECEIPT\n日期：2026年12月8日\n总计：人民币 128.50 元", "Latency p50: 12 ms\nLatency p95: 28 ms\nThroughput: 80 requests/s",
        "数据安全与隐私保护\n所有推理任务均在本地执行。", "Order status: delivered\nTracking: CN123456789\nAddress: 18 Garden Road",
        "请勿截断较长的文字内容，完整保留每一个字符。", "Numbers: 0 1 2 3 4 5 6 7 8 9", "括号（测试）[test] {value} <tag>", "人工智能 AI 与机器学习 Machine Learning"
    ]
    ocr = []
    for index, text in enumerate(texts):
        lines = text.splitlines()
        width = max(320, int(max(font.getlength(l) for l in lines)) + 48)
        height = max(96, 46 * len(lines) + 40)
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        for line_index, line in enumerate(lines):
            draw.text((24, 15 + line_index * 46), line, font=font, fill=(12, 12, 12))
        name = f"ocr-{index:02d}.png"
        image.save(OUT / name)
        ocr.append({"id": f"ocr-{index:02d}", "image": name, "truth": text, "layout": "line" if len(lines) == 1 else "page", "license": "CC0-1.0", "imageSha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest()})
    (OUT / "ocr.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ocr), "utf-8")
    write_json(OUT / "manifest.json", {"frozenBeforeInference": True, "scope": "Preliminary local comparison: 56 en-zh translation samples (48 FLORES + 8 boundary), 24 synthetic OCR images, 60 decisions (36 bilingual routing, 12 yes/no, 12 ordinal emotion scores). Each task frozen before its inference. Not a public full benchmark or production certification.",
        "licenses": {"translation": "Original row licenses retained; FLORES attribution in artifacts/model-research/translation/sources; CC-BY-SA-4.0 for FLORES, CC0 boundaries.", "ocr": "Self-authored CC0 rendered pixels. Windows Microsoft YaHei font is used locally and is not distributed.", "decision": "Self-authored CC0, deterministic balanced 3-class routing; no training/fine-tuning."},
        "files": [{"file": p.name, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(OUT.iterdir()) if p.name != "manifest.json"]})
    print(OUT)


if __name__ == "__main__":
    main()
