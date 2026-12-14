"""Independent, CPU-only Transformers oracle. Not imported or launched by production packages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import transformers
from transformers import AutoModel, AutoTokenizer


def prefix(model, role):
    if model.startswith("e5-"):
        return "query: " if role == "Query" else "passage: " if role == "Passage" else ""
    if model.startswith("bge-") and role == "Query":
        return "为这个句子生成表示以用于检索相关文章：" if "-zh-" in model else "Represent this sentence for searching relevant passages: "
    return ""


EN_DOCS = [
    "Cats are small pets that love sleeping in warm sunny places.",
    "Bread is baked from flour, yeast, water and salt in a hot oven.",
    "A database index speeds up finding rows and executing SQL queries.",
    "A bicycle uses two wheels and pedals for riding around the city.",
    "Rain falls from clouds and an umbrella keeps a person dry.",
    "The piano is a musical instrument with black and white keys.",
    "A spaceship takes astronauts from Earth into outer space.",
    "A camera records photographs using a lens and an image sensor."
]
EN_QUERIES = ["Where do pet cats like to sleep?", "What ingredients are used to bake bread?",
              "How can I make an SQL database lookup faster?", "What vehicle has pedals and two wheels?",
              "What protects me from rain?", "Which instrument has black and white keys?",
              "How do astronauts travel into space?", "What device takes photographs?"]
ZH_DOCS = ["猫咪喜欢躺在温暖的阳光下睡觉，是常见的家庭宠物。", "制作面包需要面粉、酵母、水和盐，然后放入烤箱烘烤。",
           "数据库索引可以加快数据查找和SQL查询的速度。", "自行车有两个轮子，骑行者通过踩踏板使它前进。",
           "下雨时使用雨伞可以避免衣服被雨水淋湿。", "钢琴是有黑白琴键的键盘乐器，可以演奏音乐。",
           "宇宙飞船可以搭载宇航员从地球进入太空。", "照相机通过镜头和图像传感器拍摄照片。"]
ZH_QUERIES = ["家养的猫喜欢在哪里睡觉？", "烤面包需要哪些材料？", "如何让数据库查询更快？", "哪种交通工具有踏板和两个轮子？",
              "下雨天怎样避免被淋湿？", "什么乐器有黑白琴键？", "宇航员乘坐什么去太空？", "用什么设备拍照片？"]


def records(model):
    zh = "-zh-" in model
    data = [("empty", "Raw", ""), ("basic", "Raw", "hello world"), ("chinese", "Raw", "你好，世界！"),
            ("unicode", "Raw", "café İstanbul Σß e\u0301"), ("pad", "Raw", "hello [PAD] world"),
            ("specials", "Raw", "[CLS][SEP][MASK]"), ("control", "Raw", "a\0b\tC"),
            ("supplementary", "Raw", "a\U00020000b"), ("unknown", "Raw", "x" * 101),
            ("query-mode", "Query", "猫咪喜欢在哪里睡觉？" if zh else "How do cats sleep?"),
            ("passage-mode", "Passage", "猫咪喜欢温暖和阳光。" if zh else "Cats love warmth and sunlight.")]
    word = "中" if zh else "hello"
    data.extend([("max512", "Raw", " ".join([word] * 510)), ("truncated", "Raw", " ".join([word] * 511))])
    data.extend((f"doc-{i}", "Passage", text) for i, text in enumerate(ZH_DOCS if zh else EN_DOCS))
    data.extend((f"query-{i}", "Query", text) for i, text in enumerate(ZH_QUERIES if zh else EN_QUERIES))
    return data


def run(root, lock, output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    for entry in lock["models"]:
        folder = root / entry["id"]
        for asset in entry["files"]:
            with (folder / asset["path"]).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != asset["sha256"]:
                    raise ValueError(f"Changed source asset: {entry['id']}/{asset['path']}")
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_fast=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                          attn_implementation="eager", dtype=torch.float32).float().cpu().eval()
        cls_pool = entry["id"].startswith("bge-")
        result = []
        for key, role, text in records(entry["id"]):
            prepared = prefix(entry["id"], role) + text
            all_ids = tokenizer(prepared, truncation=False)["input_ids"]
            tokens = tokenizer(prepared, max_length=512, truncation=True, return_tensors="pt")
            tick = time.perf_counter()
            with torch.inference_mode():
                computed = model(**tokens, output_hidden_states=True, return_dict=True)
                hidden = computed.last_hidden_state
                if cls_pool:
                    vector = hidden[:, 0, :]
                else:
                    masked = hidden.masked_fill(~tokens["attention_mask"][..., None].bool(), 0.0)
                    vector = masked.sum(dim=1) / tokens["attention_mask"].sum(dim=1)[..., None]
                vector = torch.nn.functional.normalize(vector, p=2, dim=1)
            count = int(tokens["input_ids"].shape[1]); width = int(hidden.shape[2])
            indices = [row * width + col for row in sorted({0, min(1, count - 1), count - 1}) for col in range(16)]
            samples = [dict(layer=i - 1, indices=indices, values=value[0].flatten()[indices].tolist())
                       for i, value in enumerate(computed.hidden_states)]
            result.append(dict(key=key, role=role, text=text, prepared=prepared, ids=tokens["input_ids"][0].tolist(),
                               truncated=len(all_ids) > 512, vector=vector[0].tolist(), hidden=samples,
                               referenceMs=(time.perf_counter() - tick) * 1000))
        lookup = {v["key"]: v for v in result}
        docs = torch.tensor([lookup[f"doc-{i}"]["vector"] for i in range(8)])
        queries = torch.tensor([lookup[f"query-{i}"]["vector"] for i in range(8)])
        similarity = queries @ docs.T
        rankings = [sorted(range(8), key=lambda i: (-row[i], i)) for row in similarity.tolist()]
        recall = sum(row[0] == i for i, row in enumerate(rankings)) / 8
        report = dict(schemaVersion=1, model=entry, layers=model.config.num_hidden_layers, dimensions=model.config.hidden_size,
                      pooling="Cls" if cls_pool else "Mean", records=result, retrievalRankings=rankings,
                      retrievalRecallAt1=recall, fixedQualityFloor=.75,
                      reference=dict(torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version(),
                                     device="cpu", computation="F32 eager attention; native F16 weights converted to F32 before evaluation", threads=2))
        target = output / (entry["id"] + ".json")
        rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if target.exists():
            raise ValueError(f"Reference is immutable; choose a new directory: {target}")
        target.write_text(rendered, encoding="utf-8")
        print(f"REFERENCE {entry['id']} records={len(result)} dim={model.config.hidden_size} layers={model.config.num_hidden_layers} Recall@1={recall} max_tokens={max(len(v['ids']) for v in result)}", flush=True)
        if recall < .75:
            raise ValueError(f"Independent model quality below the fixed .75 smoke-test floor: {entry['id']}")
        del model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.root, json.loads(args.lock.read_text(encoding="utf-8")), args.output)
