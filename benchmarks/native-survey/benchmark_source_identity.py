"""Capture or verify the source identity used by the benchmark runner."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def git(repository, *arguments, text=False):
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=text, stderr=subprocess.DEVNULL
    )


def path_under(parent, child):
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def capture(repository, exclusions):
    repository = repository.resolve()
    exclusions = [path.resolve() for path in exclusions]
    commit = git(repository, "rev-parse", "HEAD", text=True).strip()
    tracked_patch = git(repository, "diff", "--binary", "--full-index", "HEAD")
    untracked_output = git(repository, "ls-files", "--others", "--exclude-standard", "-z")
    untracked = []
    digest = hashlib.sha256()
    digest.update(tracked_patch)
    for raw in untracked_output.split(b"\0"):
        if not raw:
            continue
        relative = os.fsdecode(raw)
        path = repository / relative
        if any(path_under(exclusion, path) for exclusion in exclusions):
            continue
        if not path.is_file():
            continue
        content = path.read_bytes()
        untracked.append(relative)
        digest.update(b"\0untracked\0")
        digest.update(relative.encode("utf-8", "surrogateescape"))
        digest.update(b"\0")
        digest.update(content)
    patch_sha256 = digest.hexdigest()
    dirty = bool(tracked_patch or untracked)
    return {
        "schemaVersion": 1,
        "commit": commit,
        "worktree_patch_sha256": patch_sha256,
        "benchmark_source_id": commit + (f"-dirty-{patch_sha256[:12]}" if dirty else ""),
        "dirty": dirty,
        "tracked_patch_bytes": len(tracked_patch),
        "untracked_source_files": sorted(untracked),
        "excluded_paths": [str(path) for path in exclusions],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--exclude", action="append", type=Path, default=[])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expect", type=Path)
    arguments = parser.parse_args()
    actual = capture(arguments.repository, arguments.exclude)
    if arguments.expect:
        expected = json.loads(arguments.expect.read_text(encoding="utf-8"))
        for key in ("commit", "worktree_patch_sha256", "benchmark_source_id"):
            if actual.get(key) != expected.get(key):
                raise ValueError(
                    f"Benchmark source identity drifted for {key}: "
                    f"expected {expected.get(key)}, got {actual.get(key)}"
                )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(actual["benchmark_source_id"])


if __name__ == "__main__":
    main()
