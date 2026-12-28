"""Configure a disposable Actions checkout for one GPU wheel distribution."""

from pathlib import Path
import argparse
import sys
import tomllib

import tomli_w


def configure(config, variant, windows):
    project = config["project"]
    project["name"] = f"omnivoice-cpp-{variant}"
    skbuild = config["tool"]["scikit-build"]
    cibw = config["tool"]["cibuildwheel"]
    cmake = skbuild["cmake"]["define"]
    # Keep Ninja's native objects (including Shaderc or CUDA) across Python ABIs.
    skbuild["build-dir"] = "build/gpu"
    skbuild["cmake"]["version"] = ">=3.31.8"
    cibw["environment"] = {"CMAKE_BUILD_PARALLEL_LEVEL": "3", "CMAKE_GENERATOR": "Ninja"}
    linux = cibw["linux"]
    win = cibw["windows"]
    # Shaderc and vulkan-shaders-gen cache Ninja's absolute path. It must
    # survive the deletion of each Python version's isolated build environment.
    linux["before-all"] = "set -e\n" + linux["before-all"] + """
python -m pip install --target /opt/wheel-tools ninja==1.13.2
install -m 755 /opt/wheel-tools/bin/ninja /usr/local/bin/ninja
"""

    if variant == "cu12":
        project["dependencies"] += [
            "nvidia-cuda-runtime-cu12>=12.8.90,<13",
            "nvidia-cublas-cu12>=12.8.4.1,<13",
        ]
        cmake.update(GGML_CUDA="ON", GGML_CUDA_NO_VMM="ON", GGML_CUDA_NCCL="OFF",
                     OMNIVOICE_PYTHON_CUDA_RUNTIME="ON",
                     CMAKE_CUDA_ARCHITECTURES="75-virtual;80-virtual;90-virtual")
        # Let pip supply the runtime libraries. Never bundle the GPU driver.
        linux["repair-wheel-command"] = (
            "auditwheel repair --exclude libcudart.so.12 --exclude libcublas.so.12 "
            "--exclude libcublasLt.so.12 -w {dest_dir} {wheel}"
        )
        win["repair-wheel-command"] += " --exclude cudart64_12.dll;cublas64_12.dll;cublasLt64_12.dll"
        cuda = "C:/cuda-12.8" if windows else "/opt/cuda-12.8"
        cibw["environment"]["CUDA_PATH"] = cuda
        cibw["environment"]["CUDAToolkit_ROOT"] = cuda
        setup = f"python .github/wheels/cuda.py {cuda}"
        if windows:
            win["before-all"] = setup
        else:
            linux["before-all"] += setup
    else:
        cmake["GGML_VULKAN"] = "ON"
        skbuild["wheel"]["license-files"].append("LICENSE.vulkan")
        if windows:
            win["before-all"] = (
                'vcpkg install vulkan-loader:x64-windows && '
                'copy "%ICU_ROOT%\\share\\vulkan-loader\\copyright" LICENSE.vulkan'
            )
            cibw["environment"]["VULKAN_SDK"] = "$ICU_ROOT"
        else:
            # The manylinux loader works with newer Vulkan-Hpp headers.
            cmake["Vulkan_INCLUDE_DIR"] = "/opt/vulkan/include"
            linux["before-all"] += """
dnf install -y vulkan-loader-devel &&
cp "$(rpm -ql vulkan-loader | grep '/LICENSE.txt$')" LICENSE.vulkan &&
mkdir -p /opt/vulkan &&
curl -fsSL --retry 3 https://codeload.github.com/KhronosGroup/Vulkan-Headers/tar.gz/ee0b92e09f4288aaae520d0779a456d7c64d9294 -o /tmp/headers.tar.gz &&
echo '46dff4041163d15b40f1ef3405853bff4643863afa9772119c5a0349f7f6c815  /tmp/headers.tar.gz' | sha256sum -c - &&
tar -xzf /tmp/headers.tar.gz --strip-components=1 -C /opt/vulkan
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("cu12", "vulkan"))
    args = parser.parse_args()
    path = Path("pyproject.toml")
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    configure(config, args.variant, sys.platform == "win32")
    path.write_text(tomli_w.dumps(config), encoding="utf-8")
