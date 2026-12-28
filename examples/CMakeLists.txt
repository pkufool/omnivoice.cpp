# The standalone executable and the Python entry point run the same CLI.
add_library(omnivoice-cli-core STATIC
    common.cpp
    cli/cli.cpp
)

target_include_directories(omnivoice-cli-core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(omnivoice-cli-core PUBLIC
    omnivoice
)

if (OMNIVOICE_BUILD_EXAMPLES)
    add_subdirectory(cli)
endif()
