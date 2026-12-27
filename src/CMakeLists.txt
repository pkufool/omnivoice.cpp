# ICU provides Unicode normalization, character classes and Qwen's split regex.
if (APPLE AND NOT ICU_ROOT AND NOT DEFINED ENV{ICU_ROOT})
    find_path(ICU_ROOT include/unicode/normalizer2.h
        HINTS /opt/homebrew/opt/icu4c /usr/local/opt/icu4c)
endif()
find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(omnivoice
    omnivoice.cpp
    higgs.cpp
    higgs-encoder.cpp
    wav.cpp
    tokenizer.cpp
)

target_include_directories(omnivoice PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(omnivoice PUBLIC
    ggml
    ggml-base
    ggml-cpu
    PRIVATE ICU::uc ICU::i18n
)

set_target_properties(omnivoice PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
