cmake_minimum_required(VERSION 3.18)
project(supermap_kernels LANGUAGES CXX)

# Two builds from one file: colcon (ament_cmake, installs into the workspace's
# Python path) and pip (scikit-build-core sets SKBUILD, installs into the wheel).

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
# OpenMP is optional: without it every kernel runs on one thread.
find_package(OpenMP COMPONENTS CXX)

# Reusable pure C++ kernel library. Python and future ROS/native users
# share implementations instead of translating the same loops twice.
add_library(supermap_kernel_core STATIC src/mask_runs.cpp src/pinhole_projection.cpp src/camera_annotation.cpp)
set_target_properties(supermap_kernel_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(supermap_kernel_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

# The Python package supermap_kernels re-exports this compiled module.
pybind11_add_module(_native src/native.cpp)
target_link_libraries(_native PRIVATE supermap_kernel_core)

# CUDA is an optional, independently selectable numerical backend.
# Default OFF preserves portable ROS and pip builds without a toolkit.
set(SUPERMAP_ENABLE_CUDA "OFF" CACHE STRING "CUDA projection backend: AUTO, ON, or OFF")
set_property(CACHE SUPERMAP_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${SUPERMAP_ENABLE_CUDA}" SUPERMAP_CUDA_MODE)
if(NOT SUPERMAP_CUDA_MODE MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "SUPERMAP_ENABLE_CUDA must be AUTO, ON or OFF")
endif()
set(SUPERMAP_HAS_CUDA OFF)
if(NOT SUPERMAP_CUDA_MODE STREQUAL "OFF")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
      set(SUPERMAP_HAS_CUDA ON)
    endif()
  endif()
  if(SUPERMAP_CUDA_MODE STREQUAL "ON" AND NOT SUPERMAP_HAS_CUDA)
    message(FATAL_ERROR "CUDA backend requested but CUDA compiler/toolkit unavailable")
  endif()
endif()
if(SUPERMAP_HAS_CUDA)
  add_library(supermap_cuda_projection STATIC src/cuda_projection.cu src/cuda_annotation.cu)
  set_target_properties(supermap_cuda_projection PROPERTIES
    POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_link_libraries(supermap_cuda_projection PUBLIC supermap_kernel_core CUDA::cudart)
  target_compile_options(supermap_cuda_projection PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
  target_compile_definitions(_native PRIVATE SUPERMAP_HAS_CUDA=1)
  target_link_libraries(_native PRIVATE supermap_cuda_projection)
endif()
message(STATUS "SuperMap CUDA projection backend: ${SUPERMAP_HAS_CUDA}")

if(OpenMP_CXX_FOUND)
  target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # No fused multiply-add contraction: arithmetic rounds step by step, as
  # NumPy's separate ufuncs do, on every target (FMA is baseline on aarch64).
  target_compile_options(_native PRIVATE -Wall -Wextra -ffp-contract=off)
  target_compile_options(supermap_kernel_core PRIVATE -Wall -Wextra -ffp-contract=off)
endif()

if(SKBUILD)
  install(TARGETS _native LIBRARY DESTINATION ${PROJECT_NAME})
else()
  find_package(ament_cmake REQUIRED)
  find_package(ament_cmake_python REQUIRED)
  ament_python_install_package(${PROJECT_NAME})
  install(TARGETS _native LIBRARY DESTINATION "${PYTHON_INSTALL_DIR}/${PROJECT_NAME}")
  install(TARGETS supermap_kernel_core EXPORT supermap_kernel_core_targets ARCHIVE DESTINATION lib)
  install(DIRECTORY include/ DESTINATION include)
  ament_export_targets(supermap_kernel_core_targets HAS_LIBRARY_TARGET)
  ament_export_include_directories(include)
  if(SUPERMAP_HAS_CUDA)
    install(TARGETS supermap_cuda_projection EXPORT supermap_cuda_projection_targets ARCHIVE DESTINATION lib)
    ament_export_targets(supermap_cuda_projection_targets HAS_LIBRARY_TARGET)
    ament_export_dependencies(CUDAToolkit)
  endif()
  if(BUILD_TESTING)
    enable_testing()
    add_executable(test_mask_runs test/test_mask_runs.cpp)
    target_link_libraries(test_mask_runs PRIVATE supermap_kernel_core)
    add_test(NAME native_mask_runs COMMAND test_mask_runs)
    add_executable(test_pinhole_projection test/test_pinhole_projection.cpp)
    target_link_libraries(test_pinhole_projection PRIVATE supermap_kernel_core)
    add_test(NAME native_pinhole_projection COMMAND test_pinhole_projection)
    add_executable(test_camera_annotation test/test_camera_annotation.cpp)
    target_link_libraries(test_camera_annotation PRIVATE supermap_kernel_core)
    add_test(NAME native_camera_annotation COMMAND test_camera_annotation)
    if(SUPERMAP_HAS_CUDA)
      add_executable(test_cuda_annotation test/test_cuda_annotation.cpp)
      target_link_libraries(test_cuda_annotation PRIVATE supermap_cuda_projection)
      add_test(NAME cuda_camera_annotation COMMAND test_cuda_annotation)
      set_tests_properties(cuda_camera_annotation PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  ament_package()
endif()
