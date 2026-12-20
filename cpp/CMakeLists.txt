cmake_minimum_required(VERSION 3.20)
project(aeronav_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AERONAV_BUILD_TESTS "Build GoogleTest unit tests" ON)
option(AERONAV_BUILD_BENCH "Build native micro-benchmark" ON)
option(AERONAV_BUILD_PYTHON "Build the pybind11 extension module" OFF)

# Strict warnings apply to our own targets only (not to FetchContent'd gtest/pybind11).
function(aeronav_enable_warnings target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /WX /permissive-)
  else()
    # -ffp-contract=off keeps floating point bit-identical to the Python reference
    # (no fused multiply-add on targets that have it).
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror -ffp-contract=off)
  endif()
endfunction()

add_library(aeronav_grid STATIC src/grid_astar.cpp)
add_library(aeronav::grid ALIAS aeronav_grid)
target_include_directories(aeronav_grid PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(aeronav_grid PUBLIC cxx_std_17)
aeronav_enable_warnings(aeronav_grid)

if(AERONAV_BUILD_BENCH)
  add_executable(bench_astar bench/bench_astar.cpp)
  target_link_libraries(bench_astar PRIVATE aeronav::grid)
  aeronav_enable_warnings(bench_astar)
endif()

if(AERONAV_BUILD_TESTS)
  include(FetchContent)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  include(GoogleTest)
  add_executable(test_grid_astar tests/test_grid_astar.cpp)
  target_link_libraries(test_grid_astar PRIVATE aeronav::grid GTest::gtest_main)
  aeronav_enable_warnings(test_grid_astar)
  gtest_discover_tests(test_grid_astar)
endif()

if(AERONAV_BUILD_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  if(NOT pybind11_DIR)
    execute_process(
      COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
      OUTPUT_VARIABLE _pybind11_cmakedir
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _pybind11_rc)
    if(_pybind11_rc EQUAL 0)
      set(pybind11_DIR "${_pybind11_cmakedir}" CACHE PATH "pybind11 CMake config dir" FORCE)
    endif()
  endif()
  find_package(pybind11 CONFIG REQUIRED)

  pybind11_add_module(aeronav_core src/bindings.cpp)
  target_link_libraries(aeronav_core PRIVATE aeronav::grid)
  target_compile_definitions(aeronav_core PRIVATE AERONAV_CORE_VERSION="${PROJECT_VERSION}")
  aeronav_enable_warnings(aeronav_core)

  install(TARGETS aeronav_core LIBRARY DESTINATION .)
  install(FILES python/aeronav_core.pyi DESTINATION .)
endif()
