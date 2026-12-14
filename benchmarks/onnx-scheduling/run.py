"""Run from the repository root. Each row reports one worker in one process."""
import csv
import io
import os
from pathlib import Path
import subprocess
import sys

exe, reference, output = sys.argv[1:4]
iterations = int(sys.argv[4]) if len(sys.argv) > 4 else 64
env = dict(os.environ, DOTNET_TieredCompilation="0", DOTNET_PROCESSOR_COUNT="2", ONNX_BENCH_AFFINITY="20")
subprocess.run([exe, "--slice-checks"], env=env, timeout=30, check=True)
modes = [(0, 256), (2, 256), (1, 256), (1, 64)]
with Path(output).open("x", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    for i, (interval, minimum) in enumerate(modes + modes[::-1], 1):
        env.update(SLICE_INTERVAL=str(interval), SLICE_MINIMUM=str(minimum))
        result = subprocess.run([exe, "--minilm-stress", reference, str(iterations)],
                                env=env, timeout=240, check=True, text=True, stdout=subprocess.PIPE)
        rows = list(csv.reader(io.StringIO(result.stdout)))
        if len(rows) != 5 or any(len(row) != 10 for row in rows):
            raise ValueError(result.stdout)
        if i == 1:
            writer.writerow(["process", "interval", "minimum", *rows[0]])
        assert sum(int(r[1]) for r in rows[1:]) == 39 * iterations
        assert all(int(r[-2]) == 2 and (int(r[-1]) > 0) == (interval > 0) for r in rows[1:])
        # Each 256-token request can hand off at most five times. The combined
        # mode must show that the 64-token worker also relinquished permits.
        if minimum == 64 and int(rows[1][-1]) <= 5 * iterations:
            raise ValueError("No evidence of handoffs from the medium worker")
        for row in rows[1:]:
            writer.writerow([i, interval, minimum, *row])
        stream.flush()
        print(i, interval, minimum, [row[3] for row in rows[1:]], rows[1][5], rows[1][-1], flush=True)
