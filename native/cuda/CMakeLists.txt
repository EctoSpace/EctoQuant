cmake_minimum_required(VERSION 3.24)
# Native GPU code only, no PTX fallback. Default to sm_120 (RTX 50 series, CUDA >= 12.8); pass
# -DCMAKE_CUDA_ARCHITECTURES="89-real" (RTX 40, UNTESTED), "86-real" (RTX 30, UNTESTED), or "80-real" (Ampere, UNTESTED)
# when building for other NVIDIA GPUs. Must be set before project(), which otherwise fills in sm_75.
set(CMAKE_CUDA_ARCHITECTURES "120-real" CACHE STRING "CUDA targets")
project(ectoquant_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(CMAKE_CUDA_ARCHITECTURES MATCHES "120" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION} cannot target sm_120; configure with CUDA 12.8+ or pass -DCMAKE_CUDA_ARCHITECTURES=89-real (Ada) / 86-real (Ampere)")
elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
  message(FATAL_ERROR "CUDA ${CMAKE_CUDA_COMPILER_VERSION} is too old; configure with CUDA 12.0 or later")
endif()

if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()
# No fast math anywhere: the plate's sincosf must be the accurate one.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-warn-spills>)

add_library(ecq_cuda_core STATIC src/json.cpp src/sha256.cpp src/ecqf.cpp src/ecpl.cpp src/qlinear.cu src/engine.cu)
target_include_directories(ecq_cuda_core PUBLIC src)
set_target_properties(ecq_cuda_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF POSITION_INDEPENDENT_CODE ON)

add_executable(ecq_cuda tools/ecq_cuda.cu)
target_link_libraries(ecq_cuda PRIVATE ecq_cuda_core)

add_executable(smoke_sm120 tests/smoke_sm120.cu)

# ectoquant.dll: the C ABI of native/src/ectoquant.h on the CUDA engine (ids in, ids out; the host tokenizes).
# The CUDA runtime is linked statically, so the DLL needs only the NVIDIA driver at run time.
add_library(ectoquant SHARED src/capi.cu)
target_include_directories(ectoquant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(ectoquant PRIVATE ecq_cuda_core)
if(WIN32)
  target_sources(ectoquant PRIVATE ectoquant.def)
  target_link_libraries(ectoquant PRIVATE psapi)
endif()
