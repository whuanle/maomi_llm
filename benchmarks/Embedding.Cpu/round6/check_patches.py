"""Check every patch on disposable CRLF copies of the R3 inputs."""

import subprocess
import tempfile
from pathlib import Path
from run6 import lab, exp, here


def check():
    exp.mkdir(exist_ok=True, parents=True)
    sources = [
        Path("src/ModelKernels/JevPanel.cs"),
        lab.pkg / "JevEmbedProjection.cs",
        lab.pkg / "JevWideProjection.cs",
        Path("Program.cs"),
    ]
    with tempfile.TemporaryDirectory(dir=exp) as temp:
        dst = Path(temp)
        for path in sources:
            origin = here.parent if path == Path("Program.cs") else lab.root
            (dst / path).parent.mkdir(parents=True, exist_ok=True)
            (dst / path).write_text(
                (origin / path).read_text(encoding="utf-8"),
                encoding="utf-8",
                newline="\r\n",
            )
        for name in ("kernel", "stream", "blocked", "balance"):
            patch = here / f"{name}.patch"
            if b"\r" in patch.read_bytes():
                raise ValueError(f"Expected LF patch {patch}")
            subprocess.run(
                ["git", "apply", "--ignore-space-change", patch], cwd=dst, check=True
            )
        for path, marker in zip(
            sources,
            ["ThreeRows", "JevPanel.Interleaved", "for (int k", "pending.RemoveAt"],
        ):
            assert marker in (dst / path).read_text(encoding="utf-8")
        assert "int groups =" in (dst / sources[1]).read_text()
        wide = (dst / sources[2]).read_text()
        assert wide.index("for (int k") < wide.index("for (int col")
        (dst / sources[1]).write_text(
            (lab.root / sources[1]).read_text(), newline="\r\n"
        )
        subprocess.run(
            ["git", "apply", "--ignore-space-change", here / "longonly.patch"],
            cwd=dst,
            check=True,
        )
        assert "LongColumns" in (dst / sources[1]).read_text()
    print("PASS CRLF source / LF patches")


if __name__ == "__main__":
    check()
