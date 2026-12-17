"""Download and verify the published SofaSpace v1.0.0 archives. No login needed."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/ZeRong7777/SofaSpace/resolve/da6c72d358f97fa7546d165f300e0506b6a4869c/"
HASHES = json.loads(Path(__file__).with_name("checksums.json").read_text(encoding="utf-8"))


def fetch(name, expected, root=ROOT):
    path = root / name
    if path.exists():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local file differs from the published checksum. Move it first: {path}")
        print("Verified", name)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    digest = sha256()
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            with urlopen(BASE + name, timeout=90) as source:
                while block := source.read(1024 * 512):
                    output.write(block)
                    digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. No archive installed.")
        temp.replace(path)
        print("Downloaded and verified", name)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "dev", "all"])
    args = parser.parse_args()
    for name, digest in HASHES.items():
        if args.split == "all" or name.startswith(args.split + "/"):
            fetch(name, digest)
