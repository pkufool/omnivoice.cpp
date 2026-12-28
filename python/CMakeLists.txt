cmake_minimum_required(VERSION 3.18)

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
find_package(pybind11 2.13 CONFIG REQUIRED HINTS "${pybind11_cmake_dir}")

pybind11_add_module(omnivoice_cpp MODULE bindings.cpp)
target_link_libraries(omnivoice_cpp PRIVATE omnivoice)
install(TARGETS omnivoice_cpp LIBRARY DESTINATION . COMPONENT python)
install(FILES omnivoice_cpp.pyi DESTINATION . COMPONENT python)
