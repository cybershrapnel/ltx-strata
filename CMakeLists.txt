cmake_minimum_required(VERSION 3.24)
project(ltx_strata LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target RTX 3060 (sm_86) and RTX 4060 Ti (sm_89)
set(CMAKE_CUDA_ARCHITECTURES 86 89)

find_package(CUDAToolkit REQUIRED)

if(MSVC)
    # Each flag in its own quoted genex: unquoted spaces inside a single genex
    # replacement break argument splitting and leak literal fragments to nvcc.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/O2>"
        "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
        "$<$<COMPILE_LANGUAGE:CXX>:/permissive->"
        "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(SOURCES
    src/arena.cu
    src/safetensors.cpp
    src/gguf.cpp
    src/kernels.cu
    src/nvfp4.cpp
    src/dit_block.cpp
    src/dit_scheduler.cu
    src/vae.cpp
    src/audio_vae.cpp
    src/vocoder.cpp
    src/text_projection.cpp
    src/dit_model.cpp
    src/dit_wrapper.cpp
    src/chunk_manager.cu
    src/main.cpp
)

add_executable(ltx-strata ${SOURCES})

target_link_libraries(ltx-strata PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
)