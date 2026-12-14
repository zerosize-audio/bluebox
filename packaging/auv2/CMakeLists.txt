# Bluebox as an Audio Unit (v2, macOS only).
#
# The AU is the CLAP build wrapped by free-audio/clap-wrapper: build the CLAP first
# (`cargo xtask bundle bluebox --release`), then
#
#   cmake -S packaging/auv2 -B target/auv2 -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build target/auv2
#
# which writes target/auv2/Bluebox.component with the CLAP embedded in it.
# clap-wrapper fetches the AudioUnit SDK and the CLAP headers at configure time.

cmake_minimum_required(VERSION 3.21)
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "Minimum macOS version")
project(bluebox-auv2 VERSION 0.1.0 LANGUAGES C CXX OBJC OBJCXX)

set(BLUEBOX_CLAP "${CMAKE_CURRENT_SOURCE_DIR}/../../target/bundled/Bluebox.clap"
    CACHE PATH "The Bluebox.clap bundle to wrap")
if(NOT EXISTS "${BLUEBOX_CLAP}/Contents/MacOS")
    message(FATAL_ERROR "No CLAP bundle at ${BLUEBOX_CLAP}; run `cargo xtask bundle bluebox --release` first")
endif()

set(CMAKE_CXX_STANDARD 17)
# The fmt copy inside clap-wrapper trips these newer clang deprecations, which the wrapper
# builds as an error.
add_compile_options(-Wno-deprecated-literal-operator -Wno-deprecated-declarations)
set(CLAP_WRAPPER_DOWNLOAD_DEPENDENCIES ON CACHE BOOL "" FORCE)
set(CLAP_WRAPPER_BUILD_AUV2 ON CACHE BOOL "" FORCE)
set(CLAP_WRAPPER_DONT_ADD_TARGETS ON CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(clap-wrapper
    GIT_REPOSITORY https://github.com/free-audio/clap-wrapper.git
    GIT_TAG v0.9.1
    GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(clap-wrapper)

add_library(Bluebox_auv2 MODULE)
target_add_auv2_wrapper(
    TARGET Bluebox_auv2
    OUTPUT_NAME "Bluebox"
    BUNDLE_IDENTIFIER "audio.bluebox.synth.auv2"
    BUNDLE_VERSION "${PROJECT_VERSION}"
    MANUFACTURER_NAME "Bluebox"
    MANUFACTURER_CODE "Blbx"
    SUBTYPE_CODE "Evlv"
    INSTRUMENT_TYPE "aumu"
    MACOS_EMBEDDED_CLAP_LOCATION "${BLUEBOX_CLAP}"
)
