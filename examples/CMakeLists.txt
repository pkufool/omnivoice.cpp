add_library(common STATIC
    common.cpp
)

target_include_directories(common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(common PUBLIC
    omnivoice
)

add_subdirectory(cli)
