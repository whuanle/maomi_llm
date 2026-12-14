"""Pinned model acquisition. Standard library only; no inference dependencies.

An immutable API snapshot is the lock. Check size and upstream LFS SHA-256 (or
Git blob SHA-1) before publishing each file. Resume only with validated HTTP
Content-Range; a server ignoring Range causes a safe restart. Never overwrite
an existing invalid final file. Partial files remain for a later retry.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
import urllib.parse
import urllib.request


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def safe_path(root, relative):
    parts = PurePosixPath(relative)
    if parts.is_absolute() or not parts.parts or any(p in ("..", ".") or ":" in p or "\\" in p for p in parts.parts):
        raise ValueError(f"Unsafe model path: {relative}")
    result = Path(root).joinpath(*parts.parts).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Path escapes model root: {relative}")
    return result


def selected(name, model):
    if "include" in model:
        return name in model["include"]
    if name.startswith(("assets/", "imgs/", "train/", "lora/", ".")):
        return False
    if "/" in name:
        return name == "1_Pooling/config.json"
    if name.endswith((".png", ".jpg", ".gif", ".mp4", ".sig", ".h5", ".msgpack", ".ot")):
        return False
    return name.endswith((".json", ".safetensors", ".bin", ".model", ".spm", ".txt", ".md", ".jinja", ".yaml", ".yml", ".pdiparams", ".py")) or name.upper().startswith("LICENSE")


def lock_model(model, root):
    folder = safe_path(root, model["id"])
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / "hf-api.json"
    if snapshot.exists():
        api = read_json(snapshot)
    else:
        url = f"https://huggingface.co/api/models/{model['repo']}/revision/{model['revision']}?blobs=true"
        with urllib.request.urlopen(url, timeout=60) as response:
            api = json.load(response)
        write_json(snapshot, api)
    if api["sha"] != model["revision"]:
        raise ValueError("Immutable revision mismatch")
    if api.get("gated"):
        raise ValueError(f"Gated model requires user access: {model['repo']}")
    files = []
    for entry in api["siblings"]:
        name = entry["rfilename"]
        if selected(name, model):
            safe_path(folder, name)
            files.append({"file": name, "bytes": entry["size"], "sha256": entry.get("lfs", {}).get("sha256"),
                          "gitBlobSha1": None if entry.get("lfs") else entry.get("blobId"),
                          "url": f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{urllib.parse.quote(name)}"})
    if not files or not any(f["file"].endswith((".safetensors", ".bin", ".pdiparams", ".gguf")) for f in files):
        raise ValueError(f"No inference weights selected for {model['id']}")
    if "include" in model and set(model["include"]) != {f["file"] for f in files}:
        raise ValueError(f"Required files missing from {model['id']}")
    return {**model, "files": files}


def digest(path):
    size = path.stat().st_size
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha.update(block)
            git.update(block)
    return sha.hexdigest(), git.hexdigest()


def verify(path, entry):
    if not path.exists() or path.stat().st_size != entry["bytes"]:
        return None
    sha, blob = digest(path)
    if entry.get("sha256") and sha != entry["sha256"]:
        return None
    if entry.get("gitBlobSha1") and blob != entry["gitBlobSha1"]:
        return None
    if not entry.get("sha256") and not entry.get("gitBlobSha1"):
        raise ValueError("Upstream supplied no integrity hash")
    return sha


def parallel_remainder(partial, entry, lanes=8):
    """Parallel bounded ranges after the existing contiguous verified-length prefix.

    Parts are atomic, then appended in byte order. Final upstream hashing remains
    mandatory. A failed transfer preserves the prefix and completed range parts.
    """
    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix >= entry["bytes"]:
        return
    parts = partial.with_name(partial.name + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = 8 * 1024 * 1024
    ranges = [(start, min(start + chunk, entry["bytes"])) for start in range(prefix, entry["bytes"], chunk)]

    def one(bounds):
        start, end = bounds
        final = parts / f"{start}-{end}.part"
        if final.exists() and final.stat().st_size == end - start:
            return final
        temporary = final.with_suffix(".working")
        for attempt in range(6):
            try:
                request = urllib.request.Request(entry["url"], headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity", "User-Agent": "Maomi-model-bench/1"})
                with urllib.request.urlopen(request, timeout=45) as response:
                    expected = f"bytes {start}-{end - 1}/{entry['bytes']}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Server did not honor bounded range {expected}")
                    count = 0
                    with temporary.open("wb") as output:
                        while block := response.read(1024 * 1024):
                            count += len(block)
                            if count > end - start:
                                raise ValueError("Range exceeds expected bytes")
                            output.write(block)
                    if count != end - start:
                        raise IOError("Truncated range")
                os.replace(temporary, final)
                return final
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(min(2 ** attempt, 8))

    with concurrent.futures.ThreadPoolExecutor(max_workers=lanes) as executor:
        futures = [executor.submit(one, bounds) for bounds in ranges]
        with partial.open("ab") as output:
            for bounds, future in zip(ranges, futures):
                segment = future.result()
                with segment.open("rb") as source:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                output.flush()
                if bounds[1] % (128 * 1024 * 1024) < chunk or bounds[1] == entry["bytes"]:
                    print(f"RANGES {partial.name} {bounds[1]}/{entry['bytes']}", flush=True)


def fetch(model, entry, root):
    target = safe_path(safe_path(root, model["id"]), entry["file"])
    target.parent.mkdir(parents=True, exist_ok=True)
    sha = verify(target, entry)
    if sha:
        return {**entry, "path": str(target), "sha256": sha, "status": "verified"}
    if target.exists():
        raise ValueError(f"Existing file fails integrity; preserved without overwrite: {target}")
    partial = target.with_name(target.name + ".partial")
    if model.get("reuseDirectory"):
        source = safe_path(model["reuseDirectory"], entry["file"])
        if verify(source, entry):
            shutil.copyfile(source, partial)
    for attempt in range(6):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if offset > entry["bytes"]:
                raise ValueError(f"Partial larger than expected: {partial}")
            if entry["bytes"] - offset > 16 * 1024 * 1024:
                parallel_remainder(partial, entry)
                offset = partial.stat().st_size
            while offset < entry["bytes"]:
                headers = {"User-Agent": "Maomi-model-bench/1", "Accept-Encoding": "identity"}
                # Bounded requests avoid proxies buffering multi-GB responses.
                last = min(entry["bytes"] - 1, offset + 16 * 1024 * 1024 - 1)
                headers["Range"] = f"bytes={offset}-{last}"
                request = urllib.request.Request(entry["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    if response.status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if content_range != f"bytes {offset}-{last}/{entry['bytes']}":
                            raise ValueError(f"Invalid resume range: {content_range}")
                    elif response.status == 200:
                        offset = 0
                    else:
                        raise ValueError(f"Unexpected HTTP status {response.status}")
                    with partial.open("ab" if offset else "wb") as stream:
                        count = offset
                        while block := response.read(4 * 1024 * 1024):
                            count += len(block)
                            if count > entry["bytes"]:
                                raise ValueError("Response exceeds expected file size")
                            stream.write(block)
                    if count <= offset:
                        raise IOError("Empty response before end of file")
                    offset = count
                if entry["bytes"] > 64 * 1024 * 1024 and (offset % (256 * 1024 * 1024) == 0 or offset == entry["bytes"]):
                    print(f"PROGRESS {model['id']}/{entry['file']} {offset}/{entry['bytes']}", flush=True)
            sha = verify(partial, entry)
            if not sha:
                if partial.exists() and partial.stat().st_size == entry["bytes"]:
                    raise ValueError(f"Integrity failure; partial retained: {partial}")
                raise IOError("Incomplete response")
            os.replace(partial, target)
            parts = partial.with_name(partial.name + ".parts")
            if parts.exists():
                # Only delete this fetch's exact .parts directory after the final
                # upstream digest passed. No computed recursive parent removal.
                for part in parts.iterdir():
                    if part.is_file() and part.name.endswith((".part", ".working")):
                        part.unlink()
                parts.rmdir()
            print(f"VERIFIED {model['id']}/{entry['file']} {entry['bytes']}", flush=True)
            return {**entry, "path": str(target), "sha256": sha, "status": "verified"}
        except (OSError, ValueError) as error:
            print(f"RETRY {attempt + 1} {model['id']}/{entry['file']}: {error}", flush=True)
            if isinstance(error, ValueError) or attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 16))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default=str(Path(__file__).with_name("catalog.json")))
    parser.add_argument("--root", default="G:/models/maomi-bench")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be 1..8")
    catalog = read_json(args.catalog)
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    models = [lock_model(m, root) for m in catalog["models"]]
    write_json(root / "catalog.lock.json", {**catalog, "root": str(root), "models": models})
    total = sum(f["bytes"] for m in models for f in m["files"])
    print(f"LOCKED {len(models)} components, {total:,} bytes", flush=True)
    if args.lock_only:
        return 0
    results, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(fetch, model, entry, root): (model, entry)
                   for model in models if not args.only or model["id"] in args.only for entry in model["files"]}
        for future in concurrent.futures.as_completed(futures):
            model, entry = futures[future]
            try:
                result = future.result()
                results.append({"model": model["id"], **result})
            except Exception as error:
                errors.append({"model": model["id"], "file": entry["file"], "error": str(error)})
            write_json(root / "download-status.json", {"complete": not errors and len(results) == len(futures), "verified": results, "errors": errors})
    print(f"Finished: {len(results)} verified, {len(errors)} errors", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
