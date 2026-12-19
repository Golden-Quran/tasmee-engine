cmake_minimum_required(VERSION 3.18)

# One version for every package: the one the Android library is published under.
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/../android/tasmee/build.gradle.kts TASMEE_GRADLE)
string(REGEX MATCH "\"VERSION\"\\)\\.orElse\\(\"([0-9]+\\.[0-9]+\\.[0-9]+)" TASMEE_UNUSED "${TASMEE_GRADLE}")
set(TASMEE_VERSION ${CMAKE_MATCH_1})
project(tasmee VERSION ${TASMEE_VERSION} LANGUAGES C)

file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/include/tasmee.h TASMEE_HEADER_VERSION REGEX "#define TSM_VERSION")
if(NOT TASMEE_HEADER_VERSION MATCHES "\"${TASMEE_VERSION}\"")
  message(FATAL_ERROR "TSM_VERSION in include/tasmee.h is not ${TASMEE_VERSION} (android/tasmee/build.gradle.kts)")
endif()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Built on its own, this is the whole project; under add_subdirectory it is only the library.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(TASMEE_TOP ON)
else()
  set(TASMEE_TOP OFF)
endif()
option(TASMEE_BUILD_TESTS "Build the C tests and tools" ${TASMEE_TOP})
option(TASMEE_BUILD_SHARED "Also build libtasmee as a shared library (tasmee.dll, libtasmee.so, libtasmee.dylib)" OFF)
option(TASMEE_INSTALL "Install the library, its header and a CMake package" ${TASMEE_TOP})
option(TASMEE_INSTALL_DATA "Install model.tsm and word_spans.json too (share/tasmee)" ON)
option(TASMEE_SANITIZE "Build with AddressSanitizer and UBSan" OFF)

file(GLOB TASMEE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.c)

# libm, where the platform keeps it apart (not Windows, not macOS; a link check, so it holds
# when cross-compiling, where find_library does not look in the target's directories).
include(CheckLibraryExists)
set(TASMEE_LIBM "")
if(NOT WIN32 AND NOT EMSCRIPTEN)
  check_library_exists(m sqrtf "" TASMEE_HAVE_LIBM)
  if(TASMEE_HAVE_LIBM)
    set(TASMEE_LIBM m)
  endif()
endif()

function(tasmee_library name kind)
  add_library(${name} ${kind} ${TASMEE_SOURCES})
  target_include_directories(${name}
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden)
  # The compiler never fuses a multiply and an add on its own: the code says where (tsm_madd in
  # src/tsm_math.h), so the float kernels give the same bits on every CPU of a family.
  if(MSVC)
    # /utf-8: the sources are UTF-8 whatever the machine's code page. With clang-cl the pragma
    # in tsm_math.h does what /fp:precise does for cl.
    target_compile_options(${name} PRIVATE /W3 /utf-8 /fp:precise)
    target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${name} PRIVATE -Wall -Wextra -ffp-contract=off)
    # _DEFAULT_SOURCE: getauxval on Linux/arm64 for the CPU feature check.
    target_compile_definitions(${name} PRIVATE _DEFAULT_SOURCE)
  endif()
  target_link_libraries(${name} PUBLIC ${TASMEE_LIBM})
  if(TASMEE_SANITIZE)
    target_compile_options(${name} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(${name} PUBLIC -fsanitize=address,undefined)
  endif()
endfunction()

tasmee_library(tasmee STATIC)
add_library(tasmee::tasmee ALIAS tasmee)
set(TASMEE_TARGETS tasmee)

if(TASMEE_BUILD_SHARED)
  # Only what tasmee.h declares leaves the library (TSM_API).
  tasmee_library(tasmee_shared SHARED)
  target_compile_definitions(tasmee_shared PUBLIC TSM_SHARED PRIVATE TSM_BUILD)
  set_target_properties(tasmee_shared PROPERTIES OUTPUT_NAME tasmee VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})
  if(WIN32)
    # tasmee.lib is the DLL's import library there.
    set_target_properties(tasmee PROPERTIES OUTPUT_NAME tasmee_static)
  endif()
  add_library(tasmee::tasmee_shared ALIAS tasmee_shared)
  list(APPEND TASMEE_TARGETS tasmee_shared)
endif()

if(TASMEE_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  install(TARGETS ${TASMEE_TARGETS} EXPORT tasmeeTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES include/tasmee.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  # find_package(tasmee) then gives tasmee::tasmee (and tasmee::tasmee_shared).
  install(EXPORT tasmeeTargets NAMESPACE tasmee:: FILE tasmeeConfig.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tasmee)
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/tasmeeConfigVersion.cmake COMPATIBILITY SameMinorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tasmeeConfigVersion.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/tasmee)
  if(TASMEE_INSTALL_DATA)
    install(FILES ../Sources/TasmeeEngine/Model/tasmee/model.tsm ../Sources/TasmeeEngine/Resources/tasmee/word_spans.json
                  ../MODEL_LICENSE.md ../NOTICE
            DESTINATION ${CMAKE_INSTALL_DATADIR}/tasmee)
  endif()
endif()

if(TASMEE_BUILD_TESTS)
  enable_testing()
  # Tests and tools see the internal headers too, so they link the static library. Tests run
  # from the repository root.
  file(GLOB TASMEE_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.c)
  foreach(test_source ${TASMEE_TESTS})
    get_filename_component(test_name ${test_source} NAME_WE)
    add_executable(${test_name} ${test_source})
    target_include_directories(${test_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${test_name} PRIVATE tasmee)
    if(MSVC)
      target_compile_options(${test_name} PRIVATE /utf-8)
      target_compile_definitions(${test_name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..)
  endforeach()
  file(GLOB TASMEE_TOOLS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/*.c)
  foreach(tool_source ${TASMEE_TOOLS})
    get_filename_component(tool_name ${tool_source} NAME_WE)
    add_executable(${tool_name} ${tool_source})
    target_include_directories(${tool_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(${tool_name} PRIVATE tasmee)
    if(MSVC)
      target_compile_options(${tool_name} PRIVATE /utf-8)
      target_compile_definitions(${tool_name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
  endforeach()
endif()
