cmake_minimum_required(VERSION 3.24)

set(CMAKE_CUDA_ARCHITECTURES 89)
project(webbiss_cuda LANGUAGES CXX CUDA)
set(CMAKE_BUILD_TYPE Release)

add_executable(webbiss_cuda
  src/main.cpp
  src/csa_ref.cpp
  src/ts.cpp
  src/kernel.cu
)
set_target_properties(webbiss_cuda PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_EXTENSIONS OFF
)
target_include_directories(webbiss_cuda PRIVATE include)

enable_testing()
add_test(NAME selftest_quick COMMAND webbiss_cuda selftest --quick)
