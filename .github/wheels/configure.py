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

    if variant in ("cu11", "cu12"):
        if variant == "cu11":
            version = "11.8.0"
            # Maxwell needs compute_52 PTX. Keep Turing kernels for newer GPUs.
            architectures = "52-virtual;75-virtual"
            # OmniVoice uses floating-point attention, even with quantized
            # weights. Omit unused KV formats to keep the dual-target wheel small.
            cmake["GGML_CUDA_FA_QUANTS"] = "f16-f16"
            cibw["test-command"].append('python "{project}/.github/wheels/check_cu11.py"')
            project["dependencies"] += [
                "nvidia-cuda-runtime-cu11==11.8.89",
                "nvidia-cublas-cu11==11.11.3.6",
            ]
            if not windows:
                # The default manylinux compiler is too new for nvcc 11.8.
                linux["before-all"] += "dnf install -y gcc-toolset-11-gcc-c++\n"
                gcc = "/opt/rh/gcc-toolset-11/root/usr/bin"
                cibw["environment"].update(CC=f"{gcc}/gcc", CXX=f"{gcc}/g++", CUDAHOSTCXX=f"{gcc}/g++")
        else:
            version = "12.8.1"
            architectures = "75-virtual;80-virtual;90-virtual"
            project["dependencies"] += [
                "nvidia-cuda-runtime-cu12>=12.8.90,<13",
                "nvidia-cublas-cu12>=12.8.4.1,<13",
            ]
        cmake.update(GGML_CUDA="ON", GGML_CUDA_NO_VMM="ON", GGML_CUDA_NCCL="OFF",
                     OMNIVOICE_PYTHON_CUDA_RUNTIME="ON",
                     CMAKE_CUDA_ARCHITECTURES=architectures)
        # Let pip supply the runtime libraries. Never bundle the GPU driver.
        major = version.split(".")[0]
        cudart = "11.0" if major == "11" else major
        linux["repair-wheel-command"] = (
            f"auditwheel repair --exclude libcudart.so.{cudart} --exclude libcublas.so.{major} "
            f"--exclude libcublasLt.so.{major} -w {{dest_dir}} {{wheel}}"
        )
        win["repair-wheel-command"] += (
            f" --exclude cudart64_{cudart.replace('.', '')}.dll;cublas64_{major}.dll;cublasLt64_{major}.dll"
        )
        cuda = ("C:/" if windows else "/opt/") + "cuda-" + version.rsplit(".", 1)[0]
        cibw["environment"]["CUDA_PATH"] = cuda
        cibw["environment"]["CUDAToolkit_ROOT"] = cuda
        setup = f"python .github/wheels/cuda.py {version} {cuda}"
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
    parser.add_argument("variant", choices=("cu11", "cu12", "vulkan"))
    args = parser.parse_args()
    path = Path("pyproject.toml")
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    configure(config, args.variant, sys.platform == "win32")
    path.write_text(tomli_w.dumps(config), encoding="utf-8")
