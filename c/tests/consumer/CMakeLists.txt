# An outside project using an installed tasmee: what the CI builds after `cmake --install`.
#     cmake -S c/tests/consumer -B build-consumer -DCMAKE_PREFIX_PATH=<install prefix>
cmake_minimum_required(VERSION 3.18)
project(tasmee_consumer LANGUAGES C)
find_package(tasmee REQUIRED)
add_executable(consumer consumer.c)
target_link_libraries(consumer PRIVATE tasmee::tasmee)
if(TARGET tasmee::tasmee_shared)
  add_executable(consumer_shared consumer.c)
  target_link_libraries(consumer_shared PRIVATE tasmee::tasmee_shared)
endif()
