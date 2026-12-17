"""Fetch the official coordinate source, epoch-five adapters and pinned backbone."""
from hashlib import file_digest
from pathlib import Path
import tarfile
import urllib.request
import zipfile

from huggingface_hub import snapshot_download

BASE = "https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/download/"
FILES = [
    ("noema-exp3/NOEMA-3.tar.gz",
     "50aff1a26b53af6623551842cc0653f0c3adea776104c3005657f4157e4affa1"),
    ("noema-ablations-v1/NOEMA-ablation-weights-v1.zip",
     "c5e5fd82799edfb079e83449210203c3288383e7ccda82756a59cd83ea0e3bb7"),
]


def main():
    for relative, expected in FILES:
        archive = Path(relative).name
        if not Path(archive).exists():
            urllib.request.urlretrieve(BASE + relative, archive)
        with open(archive, "rb") as f:
            actual = file_digest(f, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Wrong SHA-256 for {archive}: {actual}")
        print("Verified", archive)
        if archive.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                for name in ("weights/coordinate-epoch5/runs/C/best.pt", "weights/C2-epoch5/runs/C/best.pt"):
                    if not Path(name).exists():
                        z.extract(name)
        elif not Path("NOEMA-3").exists():
            with tarfile.open(archive) as t:
                t.extractall(filter="data")
    snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct",
                      revision="66285546d2b821cf421d4f5eb2576359d3770cd3",
                      allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"])


if __name__ == "__main__":
    main()
