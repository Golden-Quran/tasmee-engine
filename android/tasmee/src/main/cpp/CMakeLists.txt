# libtasmee: the C engine (c/) and its JNI layer. Built by the Android Gradle plugin for the
# app's ABIs, and for the build machine itself by :tasmee:buildHostJni so the JVM unit tests
# run the same code.
cmake_minimum_required(VERSION 3.18)
project(tasmee_jni C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(TASMEE_C ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../c)
file(GLOB TASMEE_SOURCES CONFIGURE_DEPENDS ${TASMEE_C}/src/*.c)
add_library(tasmee SHARED ${TASMEE_SOURCES} tasmee_jni.c)
target_include_directories(tasmee PRIVATE ${TASMEE_C}/include ${TASMEE_C}/src)
# No fused multiply-add: the same bits on every CPU (see c/src/tsm_math.h).
target_compile_options(tasmee PRIVATE -Wall -Wextra -ffp-contract=off -fvisibility=hidden)
target_compile_definitions(tasmee PRIVATE _DEFAULT_SOURCE)

if(ANDROID)
  target_link_libraries(tasmee PRIVATE m)
  target_link_options(tasmee PRIVATE -Wl,--gc-sections)
  target_compile_options(tasmee PRIVATE -ffunction-sections -fdata-sections)
else()
  find_package(JNI REQUIRED)
  target_include_directories(tasmee PRIVATE ${JNI_INCLUDE_DIRS})
  find_library(MATH_LIBRARY m)
  if(MATH_LIBRARY)
    target_link_libraries(tasmee PRIVATE ${MATH_LIBRARY})
  endif()
endif()
