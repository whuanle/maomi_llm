"""Repeat public HTTP entry points with and without dynamic pairing."""
import os
import sys
import subprocess

from run import HERE


def run(script, *args):
    print(script, *args, flush=True)
    subprocess.run([sys.executable, "-X", "utf8", HERE / script, *args], check=True)


version = os.environ.setdefault("MT_WEB", "web-pair")
os.environ.setdefault("MT_HTTP_ROOT", "http-" + version)
for label, flags in [
    ("paired", "--rounds 3 --lifecycle"),
    ("independent", "--rounds 3 --batch 1"),
    ("limit", "--clients 32 --timeout 10 --lifecycle"),
    ("bad-input", "--clients 8 --split invalid"),
    ("overload", "--clients 48 --hz 80 --queue 8"),
]:
    run("http_bench.py", version, label, *flags.split())
run("traffic.py")
run("service_cases.py")
