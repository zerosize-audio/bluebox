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
# The Audio Unit carries the plugin's own version: hosts cache what they learn about a
# plugin by version, so a fixed one would keep them on what an old build told them.
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/bluebox/Cargo.toml" BLUEBOX_VERSION
    REGEX "^version = " LIMIT_COUNT 1)
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" BLUEBOX_VERSION "${BLUEBOX_VERSION}")
project(bluebox-auv2 VERSION ${BLUEBOX_VERSION} LANGUAGES C CXX OBJC OBJCXX)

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
    # 0.17 is the first release that carries the editor's parameter changes to the plugin
    # while the host is not rendering; before it, controls snapped back in a stopped host.
    GIT_TAG v0.18.0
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
    PREFER_CMAKE_AUV2_CONFIGURATION TRUE
    MACOS_EMBEDDED_CLAP_LOCATION "${BLUEBOX_CLAP}"
)

# Seal the finished bundle, with the CLAP inside it. The linker signs only the arm64 half
# of the wrapper and seals nothing, which macOS reports as an invalid signature.
add_custom_command(TARGET Bluebox_auv2 POST_BUILD
    COMMAND codesign --force --sign - "$<TARGET_BUNDLE_DIR:Bluebox_auv2>"
    VERBATIM)

# The host-side check CI runs on the finished Audio Unit (see edit_check.mm).
add_executable(edit_check EXCLUDE_FROM_ALL edit_check.mm)
target_link_libraries(edit_check PRIVATE "-framework AppKit" "-framework AudioToolbox"
    "-framework CoreAudioKit")
