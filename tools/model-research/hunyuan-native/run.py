"""Launch an offline stage with retained write-once stdout, stderr, command, versions and exit status."""
from common import OUT, TOOLS, identity, write_json
import datetime
import os
import subprocess
import sys
import uuid


def main():
    stage, *args = sys.argv[1:]
    if stage not in ("predictions", "fixtures", "codec_bounds", "export", "qualification", "seal"):
        raise ValueError("Unknown qualification stage")
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = OUT / "runs" / (timestamp + "-" + stage + "-" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True)
    command = [sys.executable, "-B", "-u", str(TOOLS / (stage + ".py")), *args]
    print(run, flush=True)
    meta = dict(command=command, cwd=os.getcwd(), startedAtUtc=timestamp,
                scripts={p.name: identity(p) for p in sorted(TOOLS.glob("*.py"))})
    write_json(run / "command.json", meta)
    with (run/"stdout.log").open("xb") as stdout, (run/"stderr.log").open("xb") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr,
                                env={**os.environ, "PYTHONIOENCODING":"utf-8", "PYTHONDONTWRITEBYTECODE":"1"})
    write_json(run / "result.json", dict(exitCode=result.returncode,
               endedAtUtc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               files={n: identity(run / n) for n in ("command.json", "stdout.log", "stderr.log")}))
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
