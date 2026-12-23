"""Project-authored business, subtitle and malformed requests plus reserved FLORES document excerpts."""
import argparse
import json
from pathlib import Path

import sentencepiece as sp

from corpus import ARCHIVE, QINGYI, ROOT, digest, read_archive, write_rows

CASES = [
    ("ui", "Save draft", "保存草稿", []),
    ("ui", "Sign out on all devices?", "要在所有设备上退出登录吗？", []),
    ("ticket", "Please refund USD 89.50 for order AB-20491.", "请退还订单 AB-20491 的 89.50 美元。", ["AB-20491", "89.50"]),
    ("ticket", "We did not charge your card twice.", "我们没有对您的银行卡重复扣款。", []),
    ("ticket", "Contact Mei Lin at mei.lin@example.org.", "请通过 mei.lin@example.org 联系林梅。", ["mei.lin@example.org"]),
    ("technical", "The gateway listens on TCP port 8443.", "网关监听 TCP 端口 8443。", ["TCP", "8443"]),
    ("technical", "Run git status before editing config.yaml.", "编辑 config.yaml 前请运行 git status。", ["git status", "config.yaml"]),
    ("technical", "Set MAX_RETRIES=3 and wait 250 ms.", "请设置 MAX_RETRIES=3 并等待 250 ms。", ["MAX_RETRIES=3", "250", "ms"]),
    ("variables", "Hello, {name}! Your order {{order_id}} is ready.", "您好，{name}！您的订单 {{order_id}} 已备妥。", ["{name}", "{{order_id}}"]),
    ("variables", "Open https://example.org/pay?id=71&lang=en to continue.", "请打开 https://example.org/pay?id=71&lang=en 继续。", ["https://example.org/pay?id=71&lang=en"]),
    ("mixed", "In 北京, select Wi-Fi and tap Connect.", "在北京选择 Wi-Fi，然后点击 Connect。", ["Wi-Fi"]),
    ("news", "On 2025-08-17, the city opened a 4.2 km rail line.", "该市于 2025-08-17 开通了一条长 4.2 公里的铁路线。", ["2025-08-17", "4.2"]),
    ("news", "Revenue fell by 8.5% in Q3. Operating costs rose by 2%.", "第三季度营收下降了 8.5%，运营成本上升了 2%。", ["8.5%", "2%"]),
    ("technical", "Do not restart the server until the backup finishes.", "备份完成前，请勿重启服务器。", []),
    ("punctuation", "Stop!\nDid you see that?", "等等！\n你看到了吗？", ["\n"]),
    ("paragraph", "The train was delayed by fog. We missed our connection, so the station manager arranged a bus. It left at 19:40.", "大雾导致列车晚点。我们没赶上换乘的列车，站长便安排了一辆大巴。大巴于 19:40 发车。", ["19:40"]),
    ("subtitle", "Hey, wait up!", "哎，等等我！", []),
    ("subtitle", "I thought you'd left.", "我还以为你走了。", []),
    ("subtitle", "No, I'm just getting coffee.", "没，我只是去买杯咖啡。", []),
    ("subtitle", "Make that two, please.", "那就帮我也买一杯吧。", []),
]


def request(pair, key, group, data, checks, spm, **extra):
    src, tgt = pair.split("-")
    return dict(id=f"{key}.{pair}", source=src, target=tgt, text=data[src], reference=data[tgt],
                group=group, checks=checks, refTokens=len(spm.encode(data[src])), **extra)


def main(args):
    spm = sp.SentencePieceProcessor(model_file=str(args.spm))
    manifest = json.loads((args.data / "manifest.json").read_bytes())
    if digest(args.archive) != manifest["archiveSha256"] or digest(args.spm) != manifest["spmSha256"]:
        raise ValueError("Corpus or tokenizer changed")
    dev, _ = read_archive(args.archive, {"members": {}})
    files = {}
    for pair in ["en-zh", "zh-en"]:
        source, target = pair.split("-")
        business = []
        for i, (kind, en, zh, checks) in enumerate(CASES, 1):
            extra = {}
            if kind == "subtitle":
                extra = dict(document="coffee", paragraph=1, sentence=i-16,
                             subtitleId=f"coffee-{i-16}", startMs=2000*(i-17), endMs=2000*(i-16)-100)
            business.append(request(pair, f"business.{i:02}", kind, dict(en=en, zh=zh), checks, spm, **extra))
        files["business."+pair] = write_rows(args.data, "business."+pair, business)
        invalid = []
        for i, text in enumerate(["", "  \n\t ", "A " * 520, "常" * 22000]):
            invalid.append(request(pair, f"invalid.{i}", "invalid", {source: text, target: ""}, [], spm))
        files["invalid."+pair] = write_rows(args.data, "invalid."+pair, invalid)
        # Generate near-limit source inputs independently of proportional target length.
        near = []
        for n in [508, 510, 511]:
            unit = " test" if source == "en" else " 我"
            text = (unit * n).strip()
            row = request(pair, f"context.{n}", "context", {source: text, target: ""}, [], spm)
            if row["refTokens"] != n:
                raise ValueError((source, n, row["refTokens"]))
            near.append(row)
        files["context."+pair] = write_rows(args.data, "context."+pair, near)

        documents = []
        segments = []
        lines = manifest["reservedLongLines"]
        for doc_index in range(3):
            doc = f"extracts.{doc_index}"
            current = []
            for pos, line in enumerate(lines[doc_index*32:(doc_index+1)*32]):
                src = {lang: dev[lang][line-1] for lang in (source, target)}
                segment = request(pair, f"{doc}.{line:04}", "excerpt", src, [], spm,
                                  document=doc, paragraph=1+pos//4, sentence=1+pos%4, line=line)
                current.append(segment)
                segments.append(segment)
            def combine(field, lang):
                return "\n\n".join((" " if lang == "en" else "").join(item[field] for item in current[j:j+4])
                                   for j in range(0, len(current), 4))
            combined = {source: combine("text", source), target: combine("reference", target)}
            documents.append(request(pair, doc, "document", combined, [], spm, document=doc,
                                     segments=[item["id"] for item in current]))
        files["long."+pair] = write_rows(args.data, "long."+pair, documents)
        files["segments."+pair] = write_rows(args.data, "segments."+pair, segments)
    (args.data / "cases.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--spm", type=Path, default=QINGYI / "spm.model")
    main(parser.parse_args())
