cmake_minimum_required(VERSION 3.24)
project(flash_hadamard VERSION 0.5.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

# Multi-architecture selector:
#   -DFLASH_HADAMARD_CUDA_ARCHS="80;86;89;90a;120a;121a;100a;103a"  (universal 8-arch fatbin)
#   -DFLASH_HADAMARD_CUDA_ARCHS="auto"                (detect local GPU)
#   -DFLASH_HADAMARD_CUDA_ARCH="120a"                 (legacy single-arch alias)
if(DEFINED FLASH_HADAMARD_CUDA_ARCHS AND NOT "${FLASH_HADAMARD_CUDA_ARCHS}" STREQUAL "")
    set(_FHAD_ARCH_INPUT "${FLASH_HADAMARD_CUDA_ARCHS}")
elseif(DEFINED FLASH_HADAMARD_CUDA_ARCH AND NOT "${FLASH_HADAMARD_CUDA_ARCH}" STREQUAL "")
    set(_FHAD_ARCH_INPUT "${FLASH_HADAMARD_CUDA_ARCH}")
else()
    set(_FHAD_ARCH_INPUT "auto")
endif()

if("${_FHAD_ARCH_INPUT}" STREQUAL "auto")
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _NVSMI_CAPS
        RESULT_VARIABLE _NVSMI_RC
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    set(FHAD_ENABLED_ARCHS "")
    if(_NVSMI_RC EQUAL 0 AND NOT "${_NVSMI_CAPS}" STREQUAL "")
        string(REPLACE "\n" ";" _CAP_LIST "${_NVSMI_CAPS}")
        foreach(_cap IN LISTS _CAP_LIST)
            string(STRIP "${_cap}" _cap)
            if(_cap STREQUAL "8.0")
                list(APPEND FHAD_ENABLED_ARCHS "80")
            elseif(_cap STREQUAL "8.6")
                list(APPEND FHAD_ENABLED_ARCHS "86")
            elseif(_cap STREQUAL "8.9")
                list(APPEND FHAD_ENABLED_ARCHS "89")
            elseif(_cap STREQUAL "9.0")
                list(APPEND FHAD_ENABLED_ARCHS "90a")
            elseif(_cap STREQUAL "10.0")
                list(APPEND FHAD_ENABLED_ARCHS "100a")
            elseif(_cap STREQUAL "10.3")
                list(APPEND FHAD_ENABLED_ARCHS "103a")
            elseif(_cap STREQUAL "12.0")
                list(APPEND FHAD_ENABLED_ARCHS "120a")
            elseif(_cap STREQUAL "12.1")
                list(APPEND FHAD_ENABLED_ARCHS "121a")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES FHAD_ENABLED_ARCHS)
    endif()
    if("${FHAD_ENABLED_ARCHS}" STREQUAL "")
        set(FHAD_ENABLED_ARCHS "90a")
    endif()
else()
    string(REPLACE "," ";" FHAD_ENABLED_ARCHS "${_FHAD_ARCH_INPUT}")
    list(REMOVE_DUPLICATES FHAD_ENABLED_ARCHS)
endif()

# Guard architecture list against the installed CUDA Toolkit version:
#   - sm_100a / sm_120a require CUDA >= 12.8
#   - sm_121a (GB10)    requires CUDA >= 12.9
#   - sm_103a (B300)    requires CUDA >= 13.0
set(_FHAD_FILTERED_ARCHS "")
foreach(_a IN LISTS FHAD_ENABLED_ARCHS)
    if(_a MATCHES "^103" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
        message(WARNING "flash-hadamard: skipping ${_a} (requires CUDA >= 13.0, found ${CMAKE_CUDA_COMPILER_VERSION})")
        continue()
    elseif(_a MATCHES "^121" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.9")
        message(WARNING "flash-hadamard: skipping ${_a} (requires CUDA >= 12.9, found ${CMAKE_CUDA_COMPILER_VERSION})")
        continue()
    elseif((_a MATCHES "^100" OR _a MATCHES "^120") AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.8")
        message(WARNING "flash-hadamard: skipping ${_a} (requires CUDA >= 12.8, found ${CMAKE_CUDA_COMPILER_VERSION})")
        continue()
    endif()
    list(APPEND _FHAD_FILTERED_ARCHS "${_a}")
endforeach()
if("${_FHAD_FILTERED_ARCHS}" STREQUAL "")
    message(FATAL_ERROR "flash-hadamard: no requested CUDA architectures (${FHAD_ENABLED_ARCHS}) are supported by CUDA ${CMAKE_CUDA_COMPILER_VERSION}")
endif()
set(FHAD_ENABLED_ARCHS "${_FHAD_FILTERED_ARCHS}")

message(STATUS "flash-hadamard enabled CUDA architectures (CUDA ${CMAKE_CUDA_COMPILER_VERSION}): ${FHAD_ENABLED_ARCHS}")

# Compute base architectures (strip trailing 'a'/'f') for common/ and dispatch.cu
set(FHAD_COMMON_ARCHS "")
set(FHAD_ENABLE_DEFS "")
set(_FHAD_REQ_80 OFF)
set(_FHAD_REQ_86 OFF)
set(_FHAD_REQ_89 OFF)
set(_FHAD_REQ_100A OFF)
set(_FHAD_REQ_103A OFF)
set(_FHAD_REQ_120A OFF)
set(_FHAD_REQ_121A OFF)
foreach(_a IN LISTS FHAD_ENABLED_ARCHS)
    string(REGEX REPLACE "[af]$" "" _base "${_a}")
    list(APPEND FHAD_COMMON_ARCHS "${_base}")
    if(_a MATCHES "^80")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM80")
        set(_FHAD_REQ_80 ON)
    elseif(_a MATCHES "^86")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM86" "FHAD_ENABLE_SM80")
        set(_FHAD_REQ_86 ON)
    elseif(_a MATCHES "^89")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM89" "FHAD_ENABLE_SM80")
        set(_FHAD_REQ_89 ON)
    elseif(_a MATCHES "^90")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM90A")
    elseif(_a MATCHES "^120")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM120A")
        set(_FHAD_REQ_120A ON)
    elseif(_a MATCHES "^121")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM121A" "FHAD_ENABLE_SM120A")
        set(_FHAD_REQ_121A ON)
    elseif(_a MATCHES "^100")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM100A")
        set(_FHAD_REQ_100A ON)
    elseif(_a MATCHES "^103")
        list(APPEND FHAD_ENABLE_DEFS "FHAD_ENABLE_SM103A" "FHAD_ENABLE_SM100A")
        set(_FHAD_REQ_103A ON)
    endif()
endforeach()
list(REMOVE_DUPLICATES FHAD_COMMON_ARCHS)
list(REMOVE_DUPLICATES FHAD_ENABLE_DEFS)

# Include paths (portable across x86_64 and aarch64/sbsa)
set(FHAD_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/flash_hadamard"
    "${CMAKE_CURRENT_SOURCE_DIR}/flash_hadamard/kernels"
)
if(DEFINED CUTLASS_INCLUDE_DIR AND EXISTS "${CUTLASS_INCLUDE_DIR}")
    list(APPEND FHAD_INCLUDE_DIRS "${CUTLASS_INCLUDE_DIR}")
elseif(EXISTS "/opt/pytorch/pytorch/third_party/cutlass/include")
    list(APPEND FHAD_INCLUDE_DIRS "/opt/pytorch/pytorch/third_party/cutlass/include")
endif()
foreach(_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${_inc}/cccl")
        list(APPEND FHAD_INCLUDE_DIRS "${_inc}/cccl")
    endif()
endforeach()

set(FHAD_COMMON_CUDA_FLAGS
    -O3
    --expt-relaxed-constexpr
    --expt-extended-lambda
    --ptxas-options=-v
    -lineinfo
    -U__CUDA_NO_HALF_OPERATORS__
    -U__CUDA_NO_HALF_CONVERSIONS__
    -U__CUDA_NO_BFLOAT16_OPERATORS__
    -U__CUDA_NO_BFLOAT16_CONVERSIONS__
    -U__CUDA_NO_BFLOAT162_OPERATORS__
    -U__CUDA_NO_BFLOAT162_CONVERSIONS__
)

function(fhad_add_arch_object target_name dir_name cuda_archs)
    file(GLOB _srcs
        "${CMAKE_CURRENT_SOURCE_DIR}/flash_hadamard/kernels/${dir_name}/*.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/flash_hadamard/kernels/${dir_name}/*.cpp"
    )
    add_library(${target_name} OBJECT ${_srcs})
    set_target_properties(${target_name} PROPERTIES
        CUDA_ARCHITECTURES "${cuda_archs}"
        POSITION_INDEPENDENT_CODE ON
    )
    target_include_directories(${target_name} PRIVATE ${FHAD_INCLUDE_DIRS})
    target_compile_definitions(${target_name} PRIVATE ${FHAD_ENABLE_DEFS})
    target_compile_options(${target_name} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${FHAD_COMMON_CUDA_FLAGS}>
    )
endfunction()

set(FHAD_OBJECT_TARGETS "")

# Always build portable common/ + dispatch.cu for all enabled base architectures
fhad_add_arch_object(fhad_common "common" "${FHAD_COMMON_ARCHS}")
list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_common>)

add_library(fhad_dispatch OBJECT "${CMAKE_CURRENT_SOURCE_DIR}/flash_hadamard/kernels/dispatch.cu")
set_target_properties(fhad_dispatch PROPERTIES
    CUDA_ARCHITECTURES "${FHAD_COMMON_ARCHS}"
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(fhad_dispatch PRIVATE ${FHAD_INCLUDE_DIRS})
target_compile_definitions(fhad_dispatch PRIVATE ${FHAD_ENABLE_DEFS})
target_compile_options(fhad_dispatch PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${FHAD_COMMON_CUDA_FLAGS}>)
list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_dispatch>)

# Per-architecture isolated OBJECT libraries (each compiled ONLY for its own SM!)
if("FHAD_ENABLE_SM80" IN_LIST FHAD_ENABLE_DEFS)
    # Compile shared SM 8.x kernels natively AOT for every requested SM 8.x target
    # (80 on A100/A30, 86 on RTX 3090/A6000/A40/A10, 89 on RTX 4090/L40S/L40/L4)
    set(_FHAD_SM80_TARGETS "")
    if(_FHAD_REQ_80)
        list(APPEND _FHAD_SM80_TARGETS "80")
    endif()
    if(_FHAD_REQ_86)
        list(APPEND _FHAD_SM80_TARGETS "86")
    endif()
    if(_FHAD_REQ_89)
        list(APPEND _FHAD_SM80_TARGETS "89")
    endif()
    fhad_add_arch_object(fhad_sm80 "sm80" "${_FHAD_SM80_TARGETS}")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm80>)
endif()
if("FHAD_ENABLE_SM86" IN_LIST FHAD_ENABLE_DEFS)
    fhad_add_arch_object(fhad_sm86 "sm86" "86")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm86>)
endif()
if("FHAD_ENABLE_SM89" IN_LIST FHAD_ENABLE_DEFS)
    fhad_add_arch_object(fhad_sm89 "sm89" "89")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm89>)
endif()
if("FHAD_ENABLE_SM90A" IN_LIST FHAD_ENABLE_DEFS)
    fhad_add_arch_object(fhad_sm90a "sm90a" "90a")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm90a>)
endif()
if("FHAD_ENABLE_SM120A" IN_LIST FHAD_ENABLE_DEFS)
    # Compile shared sm_120-family kernels natively AOT for every requested SM 12.x target
    # (120a on RTX 5090/PRO 4000-6000, 121a on DGX Spark GB10, or both 120a;121a in universal fatbins)
    set(_FHAD_SM120_TARGETS "")
    if(_FHAD_REQ_120A)
        list(APPEND _FHAD_SM120_TARGETS "120a")
    endif()
    if(_FHAD_REQ_121A)
        list(APPEND _FHAD_SM120_TARGETS "121a")
    endif()
    fhad_add_arch_object(fhad_sm120a "sm120a" "${_FHAD_SM120_TARGETS}")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm120a>)
endif()
if("FHAD_ENABLE_SM121A" IN_LIST FHAD_ENABLE_DEFS)
    fhad_add_arch_object(fhad_sm121a "sm121a" "121a")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm121a>)
endif()
if("FHAD_ENABLE_SM100A" IN_LIST FHAD_ENABLE_DEFS)
    # Compile shared datacenter Blackwell kernels natively AOT for every requested SM 10.x target
    # (100a on B200, 103a on B300, or both 100a;103a in universal fatbins) — zero JIT, zero error 209!
    set(_FHAD_SM100_TARGETS "")
    if(_FHAD_REQ_100A)
        list(APPEND _FHAD_SM100_TARGETS "100a")
    endif()
    if(_FHAD_REQ_103A)
        list(APPEND _FHAD_SM100_TARGETS "103a")
    endif()
    fhad_add_arch_object(fhad_sm100a "sm100a" "${_FHAD_SM100_TARGETS}")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm100a>)
endif()
if("FHAD_ENABLE_SM103A" IN_LIST FHAD_ENABLE_DEFS)
    fhad_add_arch_object(fhad_sm103a "sm103a" "103a")
    list(APPEND FHAD_OBJECT_TARGETS $<TARGET_OBJECTS:fhad_sm103a>)
endif()

add_library(flash_hadamard_kernels STATIC ${FHAD_OBJECT_TARGETS})
set_target_properties(flash_hadamard_kernels PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(flash_hadamard_kernels PUBLIC ${FHAD_INCLUDE_DIRS})
target_link_libraries(flash_hadamard_kernels PUBLIC CUDA::cuda_driver CUDA::cudart)

option(FLASH_HADAMARD_BUILD_TESTS "Build standalone C++/CUDA unit tests" ON)
option(FLASH_HADAMARD_BUILD_BENCHMARKS "Build standalone C++/CUDA micro-benchmarks" ON)

if(FLASH_HADAMARD_BUILD_TESTS)
    add_executable(flash_hadamard_cpp_tests tests/test_hadamard_cpp.cu)
    set_target_properties(flash_hadamard_cpp_tests PROPERTIES CUDA_ARCHITECTURES "${FHAD_COMMON_ARCHS}")
    target_link_libraries(flash_hadamard_cpp_tests PRIVATE flash_hadamard_kernels)
endif()

if(FLASH_HADAMARD_BUILD_BENCHMARKS)
    add_executable(flash_hadamard_microbench micro_benchmarks/bench_hadamard.cu)
    set_target_properties(flash_hadamard_microbench PROPERTIES CUDA_ARCHITECTURES "${FHAD_COMMON_ARCHS}")
    target_link_libraries(flash_hadamard_microbench PRIVATE flash_hadamard_kernels)
endif()
