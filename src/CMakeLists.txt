add_library(omnivoice
    omnivoice.cpp
)

target_include_directories(omnivoice PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)

target_link_libraries(omnivoice PUBLIC
    ggml
    ggml-base
    ggml-cpu
)

set_target_properties(omnivoice PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
