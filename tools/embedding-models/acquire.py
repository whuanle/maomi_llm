"""Download pinned, hash-checked source assets; never overwrite a different local file."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import uuid
import requests

REPOS = ["BAAI/bge-small-en-v1.5", "BAAI/bge-small-zh-v1.5", "intfloat/e5-small-v2", "thenlper/gte-small"]
FILES = {"model.safetensors", "config.json", "tokenizer.json", "vocab.txt", "tokenizer_config.json",
         "special_tokens_map.json", "README.md", "modules.json", "1_Pooling/config.json", "LICENSE", "LICENSE.txt"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(repo, inventory, root):
    item = next(v for v in inventory if v["repo"] == repo)
    folder = root / repo.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for info in item["files"]:
        name = info["rfilename"]
        if name not in FILES:
            continue
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or any(p.is_symlink() for p in target.parents):
            raise ValueError(f"Refusing reparse/symlink path: {target}")
        expected = info.get("lfs", {}).get("sha256")
        if not target.exists():
            partial = target.with_name(target.name + ".part-" + uuid.uuid4().hex)
            try:
                for attempt in range(5):
                    try:
                        url = f"https://huggingface.co/{repo}/resolve/{item['revision']}/{name}?download=true&cache={time.time_ns()}"
                        with requests.get(url, timeout=(30, 60), stream=True) as source, partial.open("wb") as out:
                            source.raise_for_status()
                            for chunk in source.iter_content(1024 * 1024):
                                out.write(chunk)
                        verify(partial, info, expected)
                        break
                    except (requests.RequestException, OSError):
                        if attempt == 4:
                            raise
                        time.sleep(2 * (attempt + 1))
                # Do not replace a file created concurrently.
                try:
                    os.link(partial, target)
                except FileExistsError:
                    verify(target, info, expected)
            finally:
                partial.unlink(missing_ok=True)
        sha = verify(target, info, expected)
        records.append(dict(path=name, bytes=target.stat().st_size, sha256=sha))
        print(f"verified {repo}/{name}: {target.stat().st_size} bytes {sha}", flush=True)
    result = dict(id=folder.name, repo=repo, revision=item["revision"], license=item["license"], files=records)
    destination = folder / "MODEL-SOURCE.json"
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if destination.exists() and destination.read_text(encoding="utf-8") != rendered:
        raise ValueError(f"Refusing to replace source receipt: {destination}")
    destination.write_text(rendered, encoding="utf-8")
    return result


def verify(path, info, expected):
    if path.stat().st_size != info["size"]:
        raise ValueError(f"Wrong length, preserved: {path}")
    sha = digest(path)
    if expected:
        if sha != expected:
            raise ValueError(f"Wrong LFS hash, preserved: {path}")
    else:
        blob = b"blob " + str(path.stat().st_size).encode() + b"\0" + path.read_bytes()
        if hashlib.sha1(blob).hexdigest() != info["blobId"]:
            raise ValueError(f"Wrong git blob identity, preserved: {path}")
    return sha


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--lock", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(lambda repo: acquire(repo, inventory, args.root), REPOS))
    args.lock.parent.mkdir(parents=True, exist_ok=True)
    args.lock.write_text(json.dumps(dict(schemaVersion=1, models=receipts), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
