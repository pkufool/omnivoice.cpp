"""Verify the installed CUDA 11 wheel's device code on a runner without a GPU."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from omnivoice_cpp import omnivoice_cpp as native


def check_ptx(directory, expected):
    tools = Path(os.environ["CUDAToolkit_ROOT"]) / "bin"
    suffix = ".exe" if sys.platform == "win32" else ""
    subprocess.run([tools / ("cuobjdump" + suffix), "--extract-ptx", "all", native.__file__],
                   cwd=directory, check=True)
    targets = set()
    for path in directory.glob("*.ptx"):
        code = path.read_bytes()
        match = re.search(rb"\.target\s+(sm_\d+)", code)
        if not match or b".entry" not in code:
            continue
        target = match[1].decode("ascii")
        targets.add(target)
        # The ggml objects are shared across Python ABIs. Assemble the Maxwell
        # kernels once per OS to catch instructions that sm_52 cannot execute.
        if target == "sm_52" and sys.version_info[:2] == (3, 12):
            subprocess.run([tools / ("ptxas" + suffix), "-arch=sm_52", path,
                            "-o", directory / "check.cubin"], check=True)
    if not targets or targets != expected:
        raise RuntimeError(f"Expected CUDA 11 PTX targets {sorted(expected)}, found {sorted(targets)}")
    print("Verified CUDA 11 PTX targets", sorted(targets))


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_ptx(Path(directory), set(sys.argv[1:]))
