cmake_minimum_required(VERSION 3.14)
project("omnivoice.cpp" C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(OMNIVOICE_BUILD_EXAMPLES "Build examples" ON)
option(OMNIVOICE_BUILD_PYTHON "Build the pybind11 Python extension" OFF)

if (OMNIVOICE_BUILD_PYTHON)
    # The Python wheel links the static ggml libraries into a shared module.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# ggml
if (NOT TARGET ggml)
    if (NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
        message(FATAL_ERROR
            "The ggml submodule is missing. From the omnivoice.cpp checkout, run "
            "'git submodule update --init --recursive' and configure again.")
    endif()
    add_subdirectory(ggml)
endif()

add_subdirectory(src)

if (OMNIVOICE_BUILD_EXAMPLES OR OMNIVOICE_BUILD_PYTHON)
    add_subdirectory(examples)
endif()

if (OMNIVOICE_BUILD_PYTHON)
    add_subdirectory(python)
endif()

if (CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
    include(CTest)
    if (BUILD_TESTING)
        add_subdirectory(tests)
    endif()
endif()
