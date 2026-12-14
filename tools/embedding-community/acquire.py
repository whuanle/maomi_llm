"""Reproduce pinned community assets without overwriting different local files."""
import argparse
import concurrent.futures
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("verified_acquire", Path(__file__).parents[1] / "embedding-models/acquire.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
helper.FILES |= {"sentencepiece.bpe.model", "sentencepiece.model", "vocab.json", "merges.txt", "added_tokens.json", "sentence_bert_config.json", "config_sentence_transformers.json"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("G:/models/maomi-bench"))
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("models.lock.json"))
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text("utf8"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda item: helper.acquire(item["repo"], inventory, args.root), inventory))
    args.lock.write_text(json.dumps(dict(schemaVersion=1, models=receipts), ensure_ascii=False, indent=2) + "\n", encoding="utf8")
