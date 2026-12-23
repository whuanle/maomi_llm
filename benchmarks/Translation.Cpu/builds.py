"""Record the hashes of archived measurement builds, including the HTTP hosts."""
import hashlib
from report import write
from run import LAB


def collect():
    for group, variants in [
        ("Runner", ("base", "opt", "check", "candidate", "release", "pair", "marian-batch")),
        ("Batch", ("batch",)),
        ("Documents", ("doc-base", "doc-opt", "doc-solo", "doc-pair")),
        ("Streaming", ("stream",)),
        ("Maomi.LLM.Web", ("web-base", "web-opt", "web-check", "web-pair", "web-small", "web-flow")),
    ]:
        for variant in variants:
            folder = LAB / variant / "bin" / group / "release"
            if not folder.is_dir():
                continue
            names = {group + ".dll", "Maomi.LLM.Runtime.dll"}
            for file in sorted(folder.glob("*.dll")):
                if file.name in names or file.name.startswith("Maomi.LLM.Runtime.Translation."):
                    data = file.read_bytes()
                    yield dict(variant=variant, file=file.name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    write("validation/builds.csv", list(collect()))
