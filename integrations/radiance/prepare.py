"""Export a clean, pinned Radiance tree and install the RadeonCPTC adapter."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

PIN = "5a82446fe12c2f2e0b0cd4c9d87d6bc9dbd713c9"
HERE = Path(__file__).resolve().parent


def prepare(repo, dest, stock=False):
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError("Choose a new directory: " + str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
        root = Path(scratch) / "src"
        root.mkdir()
        archive = Path(scratch) / "host.tar"
        subprocess.run(["git", "-C", str(repo), "archive", "-o", str(archive), PIN], check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(root)], check=True)
        if not stock:
            subprocess.run(["git", "apply", "--no-index", "--whitespace=error-all",
                            str(HERE / "adapter.patch")], cwd=root, check=True,
                           env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(root.parent)))
            if not (root / "libr4d/r4d_cptc_args.h").is_file():
                raise RuntimeError("Adapter patch did not apply")
            for path in [HERE / "r4d_cptc.hip", HERE.parents[1] / "src/hip/cptc4.inl"]:
                shutil.copy2(path, root / "libr4d" / path.name)
        root.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--stock", action="store_true")
    args = p.parse_args()
    prepare(args.repo, args.dest, args.stock)
