cmake_minimum_required(VERSION 3.24)
project(ltx_strata LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target RTX 3060 (sm_86) and RTX 4060 Ti (sm_89)
set(CMAKE_CUDA_ARCHITECTURES 86 89)

find_package(CUDAToolkit REQUIRED)
# sentencepiece is linked manually below (the vcpkg port ships no CMake config).

if(MSVC)
    # Each flag in its own quoted genex: unquoted spaces inside a single genex
    # replacement break argument splitting and leak literal fragments to nvcc.
    # NOTE: --use_fast_math is NOT global — dit_sampler.cu must stay IEEE-precise
    # (curand logf/sqrtf must match torch's precise versions; fast math shifts
    # logf by 1 ulp — verified 2026-12-24). The pre-7c-2 kernels keep fast math
    # via per-source COMPILE_OPTIONS below so their gated numerics are unchanged.
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/O2>"
        "$<$<COMPILE_LANGUAGE:CXX>:/W4>"
        "$<$<COMPILE_LANGUAGE:CXX>:/permissive->"
        "$<$<COMPILE_LANGUAGE:CXX>:/EHsc>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-O3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>")
    set_source_files_properties(
        src/arena.cu src/kernels.cu src/dit_scheduler.cu src/chunk_manager.cu
        PROPERTIES COMPILE_OPTIONS "--use_fast_math")
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

set(SOURCES
    src/arena.cu
    src/safetensors.cpp
    src/lora.cpp
    src/gguf.cpp
    src/kernels.cu
    src/nvfp4.cpp
    src/dit_block.cpp
    src/dit_scheduler.cu
    src/vae.cpp
    src/audio_vae.cpp
    src/vocoder.cpp
    src/latent_upsampler.cpp
    src/text_projection.cpp
    src/gemma3.cpp
    src/gemma3.cu
    src/gemma4.cpp
    src/gemma4.cu
    src/tokenizer.cpp
    src/flux2.cpp
    src/flux2_te_gpu.cu
    src/flux2_dit_gpu.cu
    src/flux2_te.cpp
    src/flux2_dit.cpp
    src/flux2_vae.cpp
    src/flux2_vae_gpu.cu
    src/flux2_klein.cpp
    src/dit_model.cpp
    src/dit_wrapper.cpp
    src/dit_rng.cpp
    src/dit_sampler.cu
    src/chunk_manager.cu
    src/server.cpp
    src/win_gui.cpp
    src/main.cpp
)

add_executable(ltx-strata ${SOURCES})

target_link_libraries(ltx-strata PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    ws2_32
    shell32
    user32
    gdi32
    comctl32
)

# ---- sentencepiece (vcpkg classic install; port ships no CMake config) ----
# The x64-windows triplet builds abseil SHARED (abseil_dll.dll): sentencepiece.lib
# references most abseil symbols as __imp_ (dllimport) -> need abseil_dll.lib.
# BUT abseil's flags are NOT exported from the shared DLL; sentencepiece.lib's
# error.cc.obj references them as STATIC -> need the static absl_flags_*.lib too.
# Link both: abseil_dll.lib (dllimport strings/hash/str_format) + absl_*.lib (flags).
set(VCPKG_PREFIX "C:/vcpkg/installed/x64-windows")
target_include_directories(ltx-strata PRIVATE ${VCPKG_PREFIX}/include)
target_link_directories(ltx-strata PRIVATE ${VCPKG_PREFIX}/lib)
file(GLOB VCPKG_ABSDLL_LIBS ${VCPKG_PREFIX}/lib/absl_*.lib)
target_link_libraries(ltx-strata PRIVATE sentencepiece libprotobuf abseil_dll ${VCPKG_ABSDLL_LIBS})