"""Negative controls for the snapshot/publisher plus a full, separately loaded export replay."""
from common import (NATIVE, OUT, REF, SOURCE, TOOLS, check, digest, identity, jsonload, language_map,
                    lock, prompt, runtime, snapshot, write_json, write_payload)
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from export import export, publish_bundle


def expect(kind, call):
    try:
        call()
    except kind:
        return
    raise ValueError(f"Negative control did not raise {kind.__name__}")


def snapshot_controls(tmp, files):
    source = tmp / "synthetic-source"
    source.mkdir()
    snapshots = tmp / "stages"
    snapshots.mkdir()
    allowed = [r for r in files if r["file"] != "model.safetensors"]
    for r in allowed:
        shutil.copyfile(SOURCE/r["file"],source/r["file"])
    # The actual HF tokenizer is loaded from the restricted snapshot, not the input folder.
    poison = source/"chat_templates"
    poison.mkdir()
    (poison/"rogue.jinja").write_bytes(b"unlocked template")
    (source/"added_tokens.json").write_bytes(b"{I am malformed JSON")
    (source/"generation_config.rogue.json").write_bytes(b"null")
    with snapshot(source,allowed,snapshots) as stage:
        check({p.name for p in stage.iterdir()} == {r["file"] for r in allowed}, "Unbound source sidecar staged")
        tokenizer = AutoTokenizer.from_pretrained(stage,local_files_only=True,trust_remote_code=False)
        check(prompt(tokenizer,language_map(stage),"Hello, world!","en","zh")["promptIds"] ==
              jsonload(REF/"numeric.json")["promptIds"], "Poisoned tokenizer behavior")
        for src,target in (("xx","zh"),("en","zh-tr")):
            expect(ValueError,lambda: prompt(tokenizer,language_map(stage),"A",src,target))
        expect(ValueError,lambda: prompt(tokenizer,language_map(stage),"A"*65537,"en","zh"))
        expect(ValueError,lambda: prompt(tokenizer,language_map(stage)," hello"*512,"en","zh"))
        expect(UnicodeEncodeError,lambda: prompt(tokenizer,language_map(stage),"\ud800","en","zh"))
        original = stage / "config.json"
        source_config = source / "config.json"
        content = source_config.read_bytes()
        source_config.write_bytes(bytes([content[0]^1])+content[1:])
        check(original.read_bytes() == content,"Snapshot file changed with source")
    def consume():
        with snapshot(source,allowed,snapshots):
            raise AssertionError("Invalid input survived snapshot verification")
    expect(ValueError,consume)
    check(not any(snapshots.iterdir()), "Corrupt input leaked staging files")
    source_config.unlink()
    expect(FileNotFoundError,consume)
    check(not any(snapshots.iterdir()), "Missing input leaked staging files")


def publisher_controls(tmp):
    dest = tmp / "publication"
    dest.mkdir()
    final = dest / "frozen.data"
    payload = b"complete payload"
    def produce(stream):
        stream.write(payload)
    class Faulty:
        def __init__(self,stream,mode):
            self.stream = stream
            self.mode = mode
        def __getattr__(self,key):
            return getattr(self.stream,key)
        def flush(self):
            if self.mode == "flush":
                raise OSError("Injected staging flush failure")
            self.stream.flush()
    def opener(mode):
        @contextlib.contextmanager
        def open_file(path,flags):
            with path.open(flags) as stream:
                yield Faulty(stream,mode)
            if mode == "close":
                raise OSError("Injected staging close failure")
        return open_file
    for mode in ("flush","close"):
        expect(OSError,lambda: write_payload(final,produce,opener(mode)))
        check(not any(dest.iterdir()),f"{mode} published or leaked a partial file")
    with patch("common.os.link",side_effect=OSError("Injected publication failure")):
        expect(OSError,lambda: write_payload(final,produce))
    check(not any(dest.iterdir()),"Failed commit leaked staging files")
    write_payload(final,produce)
    before = (final.stat().st_ino, final.stat().st_mtime_ns, identity(final))
    write_payload(final,produce)
    expect(ValueError,lambda: write_payload(final,lambda f:f.write(b"changed")))
    after = (final.stat().st_ino, final.stat().st_mtime_ns, identity(final))
    check(before == after and list(dest.iterdir()) == [final], "Prior publication overwritten or stage leaked")


def bundle_controls(tmp):
    staged = tmp/"new-bundle"
    target = tmp/"published-bundle"
    staged.mkdir()
    target.mkdir()
    names = ("model.safetensors","config.json","export-manifest.json")
    for name in names:
        (staged/name).write_bytes(name.encode("ascii"))
    original_link = os.link
    def fail_on_manifest(src,dst):
        if Path(dst).name == "export-manifest.json":
            raise OSError("Injected final manifest publication failure")
        original_link(src,dst)
    with patch("export.os.link", side_effect=fail_on_manifest):
        expect(OSError,lambda:publish_bundle(staged,target))
    check(not any(target.iterdir()),"Partial bundle or lock survived failed final link")
    original_link(staged/names[0],target/names[0])
    with patch("export.os.link", side_effect=fail_on_manifest):
        expect(OSError,lambda:publish_bundle(staged,target))
    check(list(target.iterdir()) == [target/names[0]],"Bundle rollback altered prior file")
    lock_path = target/".publishing"
    lock_path.touch()
    expect(FileExistsError,lambda:publish_bundle(staged,target))
    check(lock_path.exists(),"Concurrent writer's lock was removed")
    lock_path.unlink()
    publish_bundle(staged,target)
    expected = {name:identity(target/name) for name in names}
    # Unlink the disposable staging inode so this negative test cannot modify a published hard link.
    (staged/names[1]).unlink()
    (staged/names[1]).write_bytes(b"different")
    expect(ValueError,lambda:publish_bundle(staged,target))
    check(expected == {name:identity(target/name) for name in names}, "Conflicting bundle overwrote original")


def optimized_controls(tmp):
    controls = []
    for mode in ("-O","-OO"):
        for entry in ("predictions","fixtures","export","qualification","run"):
            cmd = [sys.executable,"-B",mode,str(TOOLS/(entry+".py"))]
            ran = subprocess.run(cmd,cwd=tmp,capture_output=True,text=True)
            check(ran.returncode != 0 and "Qualification requires ordinary Python execution" in ran.stderr,
                  f"Optimized Python bypass for {entry} {mode}")
            controls.append(dict(command=cmd,exitCode=ran.returncode,stdout=ran.stdout,stderr=ran.stderr))
    return controls


def main():
    runtime()
    lk = lock()
    with tempfile.TemporaryDirectory(dir=OUT,prefix=".controls-") as tmp:
        tmp = Path(tmp)
        snapshot_controls(tmp,lk["files"])
        publisher_controls(tmp)
        bundle_controls(tmp)
        optimized = optimized_controls(tmp)
    names = ["model.safetensors","config.json","export-manifest.json"]
    before = {name:identity(NATIVE/name) for name in names}
    inodes = [(NATIVE/name).stat().st_ino for name in names]
    with snapshot(SOURCE,lk["files"],OUT) as staged, torch.inference_mode():
        export(staged,lk)
    check(before == {name:identity(NATIVE/name) for name in names} and
          inodes == [(NATIVE/name).stat().st_ino for name in names], "Independent full export replay changed files")
    write_json(REF/"qualification.json",dict(fullExportReplay=before,optimizedNegativeControls=optimized,
               passed=["allowlisted HF tokenizer ignores unlocked malformed sidecars", "verified copies have detached storage",
                       "missing/corrupt source rejects and cleans stage", "invalid languages, input sizes and surrogate rejected",
                       "flush, close and publish failures leave no payload or temporary file",
                       "same bytes accepted without replacing file; different bytes rejected",
                       "separate full verified source snapshot, fresh model/tokenizer initialization and byte-identical export replay",
                       "optimized Python -O and -OO fail before qualification I/O"]))
    print("All qualification controls passed",flush=True)
    write_json(REF/"bundle-publication-controls.json",dict(passed=["failure linking manifest rolls back newly installed siblings",
               "rollback preserves files present before this attempt","concurrent writers reject without removing another lock",
               "partial prior bundles can be completed","conflicts reject before changes"]))


if __name__ == "__main__":
    main()
