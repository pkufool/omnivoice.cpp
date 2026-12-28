add_executable(omnivoice-test test-api.cpp)
target_link_libraries(omnivoice-test PRIVATE omnivoice)
add_test(NAME omnivoice-api COMMAND omnivoice-test)

if (TARGET omnivoice-cli OR TARGET omnivoice_cpp)
    find_package(Python3 QUIET COMPONENTS Interpreter)
endif()

if (TARGET omnivoice-cli)
    add_test(NAME cli-help COMMAND omnivoice-cli --help)
    add_test(NAME cli-missing-value COMMAND omnivoice-cli --text)
    add_test(NAME cli-invalid-number COMMAND omnivoice-cli --num-step 3oops)
    add_test(NAME cli-invalid-backend COMMAND omnivoice-cli --backend unknown)
    set_tests_properties(cli-missing-value PROPERTIES PASS_REGULAR_EXPRESSION "missing value.*--text")
    set_tests_properties(cli-invalid-number PROPERTIES PASS_REGULAR_EXPRESSION "invalid value for --num-step")
    set_tests_properties(cli-invalid-backend PROPERTIES PASS_REGULAR_EXPRESSION "invalid value for --backend")
    if (Python3_Interpreter_FOUND)
        add_test(NAME converter-cli COMMAND Python3::Interpreter
            ${CMAKE_CURRENT_SOURCE_DIR}/test-conversion.py $<TARGET_FILE:omnivoice-cli>)
        set_tests_properties(converter-cli PROPERTIES SKIP_RETURN_CODE 77)

        # Python loads the converter's shared library directly. For sanitizer
        # builds use a separate uninstrumented converter library if provided.
        set(OMNIVOICE_TEST_GGML_LIB "" CACHE FILEPATH "Shared ggml-base for the quantized converter test")
        if (NOT OMNIVOICE_TEST_GGML_LIB AND BUILD_SHARED_LIBS
                AND NOT CMAKE_C_FLAGS MATCHES "sanitize" AND NOT CMAKE_CXX_FLAGS MATCHES "sanitize"
                AND NOT GGML_SANITIZE_ADDRESS AND NOT GGML_SANITIZE_UNDEFINED AND NOT GGML_SANITIZE_THREAD)
            set(OMNIVOICE_TEST_GGML_LIB $<TARGET_FILE:ggml-base>)
        endif()
        if (OMNIVOICE_TEST_GGML_LIB)
            add_test(NAME quantized-cli COMMAND Python3::Interpreter
                ${CMAKE_CURRENT_SOURCE_DIR}/test-conversion.py $<TARGET_FILE:omnivoice-cli> "${OMNIVOICE_TEST_GGML_LIB}")
            set_tests_properties(quantized-cli PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
endif()

add_executable(omnivoice-test-audio test-audio.cpp)
target_link_libraries(omnivoice-test-audio PRIVATE omnivoice)
add_test(NAME wav-and-resampling COMMAND omnivoice-test-audio)

set(OMNIVOICE_TEST_MODEL "" CACHE FILEPATH "Full converted OmniVoice model for optional Higgs integration tests")
if (OMNIVOICE_TEST_MODEL)
    add_test(NAME higgs-encoder COMMAND omnivoice-test-audio "${OMNIVOICE_TEST_MODEL}")
endif()

if (TARGET omnivoice_cpp)
    add_test(NAME python-synthesis COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/test-python.py" "$<TARGET_FILE_DIR:omnivoice_cpp>")
    set_tests_properties(python-synthesis PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME python-server COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/test-server.py" "$<TARGET_FILE_DIR:omnivoice_cpp>" "${PROJECT_SOURCE_DIR}/python")
    set_tests_properties(python-server PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    if (OMNIVOICE_TEST_MODEL)
        add_test(NAME python-cloning COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test-python.py" "$<TARGET_FILE_DIR:omnivoice_cpp>" "${OMNIVOICE_TEST_MODEL}")
        set_tests_properties(python-cloning PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

foreach(backend IN ITEMS METAL CUDA VULKAN)
    option(OMNIVOICE_TEST_${backend} "Compare full ${backend} inference against the CPU" OFF)
    if (OMNIVOICE_TEST_${backend})
        string(TOLOWER "${backend}" name)
        if (NOT OMNIVOICE_TEST_MODEL OR NOT TARGET ggml-${name})
            message(FATAL_ERROR "OMNIVOICE_TEST_${backend} requires OMNIVOICE_TEST_MODEL and GGML_${backend}=ON")
        endif()
        add_test(NAME ${name}-inference COMMAND omnivoice-test-audio "${OMNIVOICE_TEST_MODEL}" --${name})
        set_tests_properties(${name}-inference PROPERTIES RESOURCE_LOCK gpu)
        # Exercise AUTO with lower-priority backends still visible.
        if (backend STREQUAL "CUDA")
            set_tests_properties(cuda-inference PROPERTIES ENVIRONMENT "GGML_METAL_DEVICES=0")
        elseif (backend STREQUAL "VULKAN")
            set_tests_properties(vulkan-inference PROPERTIES ENVIRONMENT "GGML_METAL_DEVICES=0;CUDA_VISIBLE_DEVICES=-1")
        endif()
    endif()
endforeach()

if (TARGET omnivoice-cli AND (OMNIVOICE_TEST_METAL OR OMNIVOICE_TEST_CUDA OR OMNIVOICE_TEST_VULKAN))
    add_test(NAME gpu-cli COMMAND omnivoice-cli -m "${OMNIVOICE_TEST_MODEL}" --backend gpu
        --num-step 2 --duration 0.8 --language en -t "Hello." -o test-gpu-cli.wav)
    set_tests_properties(gpu-cli PROPERTIES RESOURCE_LOCK gpu FAIL_REGULAR_EXPRESSION "backend: CPU")
endif()
