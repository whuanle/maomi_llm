"""Pin the process and configure offline loading before importing inference libraries."""

# ruff: noqa: E402
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import psutil

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser()
parser.add_argument("vendor", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument(
    "--questions", type=Path, default=Path(__file__).with_name("questions.json")
)
parser.add_argument("--cpus", nargs=4, type=int, default=[2, 4, 6, 8])
parser.add_argument("--threads", nargs="+", type=int, choices=[1, 4], default=[4, 1])
options = parser.parse_args()
here = options.output
here.mkdir(parents=True, exist_ok=True)


def pin(threads):
    psutil.Process().cpu_affinity(options.cpus[:threads])


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
pin(4)
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(options.vendor))
from watt_flash.calibrate import probabilities
from watt_flash.layout import Layout, collate
from watt_flash.model import WattModel

root = options.weights
plan = json.loads(options.questions.read_text("utf8"))


def measure(name, run):
    for threads in options.threads:
        pin(threads)
        torch.set_num_threads(threads)
        for row in plan["warmup"]:
            run(row["evidence"], row["question"])
        records = []
        for k, order in enumerate(plan["orders"]):
            for i in order:
                row = plan["cases"][i]
                start = time.perf_counter()
                p, n = run(row["evidence"], row["question"])
                ms = (time.perf_counter() - start) * 1000
                records.append(
                    dict(id=row["id"], round=k, prob=float(p), count=n, ms=ms)
                )
        print(
            name,
            threads,
            round(statistics.median(x["ms"] for x in records), 2),
            flush=True,
        )
        data = dict(
            name=name, threads=threads, records=records, version=torch.__version__
        )
        (here / f"torch-{name}-{threads}-pinned.json").write_text(
            json.dumps(data), "utf8"
        )


@torch.inference_mode()
def verdict():
    folder = root / "verdict-small"
    model = (
        AutoModel.from_pretrained(
            folder, local_files_only=True, attn_implementation="eager"
        )
        .float()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)

    def run(evidence, question):
        vectors = []
        n = 0
        for text in [
            "query: " + evidence,
            "passage: " + question + " No",
            "passage: " + question + " Yes",
        ]:
            data = tokenizer(text, return_tensors="pt")
            n += data["input_ids"].shape[1]
            vectors.append(
                F.normalize(
                    F.normalize(model(**data).last_hidden_state.mean(1), dim=1), dim=1
                )[0]
            )
        z = torch.stack(vectors[1:]) @ vectors[0] * 20
        return z.double().softmax(0)[1].item(), n

    def batched(evidence, question):
        texts = [
            "query: " + evidence,
            "passage: " + question + " No",
            "passage: " + question + " Yes",
        ]
        data = tokenizer(texts, padding=True, return_tensors="pt")
        mask = data["attention_mask"].unsqueeze(-1)
        hidden = model(**data).last_hidden_state
        mean = (hidden * mask).sum(1) / mask.sum(1)
        vectors = F.normalize(F.normalize(mean, dim=1), dim=1)
        scores = vectors[1:] @ vectors[0] * 20
        return scores.double().softmax(0)[1].item(), int(mask.sum())

    measure("verdict", run)
    measure("verdict-batch", batched)


@torch.inference_mode()
def watt():
    folder = root / "watt-flash-0.1"
    model = WattModel.load(str(folder), "cpu").float().eval()
    tokenizer = AutoTokenizer.from_pretrained(
        folder / "tokenizer", local_files_only=True
    )
    layout = Layout(tokenizer, max_len=8192)

    def run(evidence, question):
        qs = {
            "route": {
                "type": "choice",
                "instructions": question,
                "criteria": {"No": "", "Yes": ""},
            }
        }
        packed = layout.pack_request(evidence, qs)
        z = model(collate([packed], layout.pad)).float().numpy()[0, :2]
        return probabilities(z, packed.qtypes[0], model.cfg.temperature)[1], len(packed)

    measure("watt", run)


for fn in (verdict, watt):
    pin(4)
    torch.set_num_threads(4)
    fn()
