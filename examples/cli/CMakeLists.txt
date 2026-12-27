add_executable(omnivoice-cli cli.cpp)

target_link_libraries(omnivoice-cli PRIVATE
    omnivoice
    common
)
