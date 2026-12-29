"""Install a pinned CUDA compiler and link libraries on a CI runner."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
MANIFESTS = {
    "11.8.0": "941a950a4ab3b95311c50df7b3c8bca973e0cdda76fc2f4b456d2d5e4dac0281",
    "12.8.1": "249e28a83008d711d5f72880541c8be6253f6d61608461de4fcb715554a6cf17",
}


def download(filename, digest, destination):
    subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--silent", "--show-error",
                    BASE + filename, "-o", destination], check=True)
    sha = hashlib.sha256()
    with destination.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    if sha.hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {filename}")


def install(version, root):
    root.mkdir(parents=True, exist_ok=True)
    target = "windows-x86_64" if sys.platform == "win32" else "linux-x86_64"
    with tempfile.TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "redistrib.json"
        download(f"redistrib_{version}.json", MANIFESTS[version], manifest)
        packages = json.loads(manifest.read_bytes())
        # ggml includes nvml.h even though it loads the driver library at runtime.
        components = ["cuda_nvcc", "cuda_cccl", "cuda_cudart", "cuda_nvml_dev", "libcublas"]
        if version == "11.8.0":
            components.append("cuda_cuobjdump")
        for name in components:
            package = packages[name][target]
            archive = Path(tmp) / Path(package["relative_path"]).name
            print(f"Installing {archive.name}", flush=True)
            download(package["relative_path"], package["sha256"], archive)
            tar = "C:/Windows/System32/tar.exe" if sys.platform == "win32" else "tar"
            subprocess.run([tar, "-xf", archive, "-C", root, "--strip-components=1"], check=True)
            archive.unlink()
    if sys.platform == "linux" and not (root / "lib64").exists():
        (root / "lib64").symlink_to("lib")


if __name__ == "__main__":
    install(sys.argv[1], Path(sys.argv[2]))
