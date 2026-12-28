cmake_minimum_required(VERSION 3.18)

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 2.13 CONFIG REQUIRED HINTS "${pybind11_cmake_dir}")

pybind11_add_module(omnivoice_cpp MODULE bindings.cpp)
target_link_libraries(omnivoice_cpp PRIVATE omnivoice-cli-core)
install(FILES omnivoice_server.py DESTINATION . COMPONENT python)

option(OMNIVOICE_PYTHON_CUDA_RUNTIME "Load CUDA runtime libraries from NVIDIA Python packages" OFF)
if (OMNIVOICE_PYTHON_CUDA_RUNTIME)
    if (NOT TARGET ggml-cuda)
        message(FATAL_ERROR "The CUDA wheel requires the ggml CUDA backend")
    endif()
    find_package(CUDAToolkit REQUIRED)
    configure_file(cuda/__init__.py.in __init__.py @ONLY)
    install(TARGETS omnivoice_cpp LIBRARY DESTINATION omnivoice_cpp COMPONENT python)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/__init__.py" cuda/py.typed DESTINATION omnivoice_cpp COMPONENT python)
    install(FILES omnivoice_cpp.pyi DESTINATION omnivoice_cpp RENAME __init__.pyi COMPONENT python)
else()
    install(TARGETS omnivoice_cpp LIBRARY DESTINATION . COMPONENT python)
    install(FILES omnivoice_cpp.pyi DESTINATION . COMPONENT python)
endif()

if (GGML_VULKAN AND NOT GGML_VULKAN_SHADERC_SOURCE_DIR AND SKBUILD)
    foreach(dep IN ITEMS shaderc glslang spirv-tools spirv-headers)
        set(dep_dir "${CMAKE_BINARY_DIR}/vk-shaderc/_deps/${dep}-src")
        install(FILES "${dep_dir}/LICENSE" "${dep_dir}/LICENSE.txt"
                DESTINATION "omnivoice_cpp.licenses/${dep}" COMPONENT python OPTIONAL)
        install(DIRECTORY "${dep_dir}/LICENSES"
                DESTINATION "omnivoice_cpp.licenses/${dep}" COMPONENT python OPTIONAL)
    endforeach()
endif()

target_link_options(omnivoice_cpp PRIVATE /MAP)
