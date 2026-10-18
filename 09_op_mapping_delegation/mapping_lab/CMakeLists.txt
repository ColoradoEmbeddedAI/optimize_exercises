# Mapping lab firmware: Model M (and variants) on ExecuTorch, with the
# kernel-registration and link options that decide what ends up in Flash.
# The firmware itself is the characterize lab's (load, check against the
# laptop, per-op profile, latency). See README.md.
#
#   cmake --preset stm32 [-DKERNELS=model|all|list] [-DKERNEL_OPS="aten::add.out,..."]
#                        [-DGC_SECTIONS=OFF] [-DOPT_LEVEL=-O2] [-DLINEAR_FIX=OFF] [-DCORTEX_M_LIB=OFF]
#   cmake --build --preset stm32                      # firmware.elf
#   cmake --build --preset stm32 --target flash

cmake_minimum_required(VERSION 3.20)
project(characterize_lab CXX C ASM)

if(NOT DEFINED EXECUTORCH_BUILD_DIR)
    message(FATAL_ERROR "EXECUTORCH_BUILD_DIR must be set. Use: cmake --preset stm32")
endif()
if(NOT EXISTS ${CMAKE_SOURCE_DIR}/generated/model_pte.h)
    message(FATAL_ERROR
        "generated/model_pte.h is missing. Export a build first:\n"
        "  python3 python/export_model.py --precision int8")
endif()

set(EXECUTORCH_SRC_DIR "$ENV{HOME}/executorch")
set(ET_LIB_DIR ${EXECUTORCH_BUILD_DIR})
set(CMSIS_NN_DIR "$ENV{HOME}/executorch/CMSIS-NN" CACHE PATH "CMSIS-NN source checkout")
set(PYTHON_EXECUTABLE "$ENV{HOME}/executorch/et-env/bin/python3" CACHE FILEPATH
    "Python with ExecuTorch installed (runs the kernel-registration codegen)")

if(NOT EXISTS ${ET_LIB_DIR}/backends/cortex_m/libcortex_m_ops_lib.a)
    message(FATAL_ERROR
        "${ET_LIB_DIR} has no Cortex-M backend (backends/cortex_m/libcortex_m_ops_lib.a).\n"
        "Build the cortex-m4-cmsis tree -- see README.md, \"Prerequisites\".")
endif()

# ------------------------------------------------------------------ #
#  Build options                                                       #
# ------------------------------------------------------------------ #
set(CLOCK_MHZ 168 CACHE STRING "Core clock: 168 or 84")
set_property(CACHE CLOCK_MHZ PROPERTY STRINGS 168 84)
set(NOISE none CACHE STRING "Latency-demo noise source: none, tick, burst, dma")
set_property(CACHE NOISE PROPERTY STRINGS none tick burst dma)
option(ARENA_IN_CCM "Put the planned activation arena in CCM RAM" OFF)
set(N_RUNS "" CACHE STRING "Timed runs (empty: 500 for int8, 30 for fp32)")

string(TOUPPER ${NOISE} NOISE_UPPER)
set(FW_DEFINES CLOCK_MHZ=${CLOCK_MHZ} NOISE=NOISE_${NOISE_UPPER})
if(ARENA_IN_CCM)
    list(APPEND FW_DEFINES ARENA_IN_CCM)
endif()
if(N_RUNS)
    list(APPEND FW_DEFINES N_RUNS=${N_RUNS})
endif()
set(EXTRA_DEFINES "" CACHE STRING "Extra preprocessor definitions for firmware.elf (e.g. DEBUG_DUMP)")
list(APPEND FW_DEFINES ${EXTRA_DEFINES})


# ------------------------------------------------------------------ #
#  Selective build: register only the portable kernels the model uses  #
#                                                                      #
#  ExecuTorch's codegen reads the operator table from the .pte         #
#  (gen_oplist --model_file_path, the same thing as the build option   #
#  EXECUTORCH_SELECT_OPS_MODEL) and writes one .cpp that registers     #
#  exactly those kernels. The kernels themselves come from the         #
#  prebuilt libportable_kernels.a; --gc-sections drops the rest.       #
#  generated/model.pte is written by python/export_model.py, so a new  #
#  export regenerates the registration on the next build.              #
# ------------------------------------------------------------------ #
set(KERNELS model CACHE STRING "Portable kernels to register: model (ops in generated/model.pte), all, list")
set_property(CACHE KERNELS PROPERTY STRINGS model all list)
set(KERNEL_OPS "" CACHE STRING "KERNELS=list: comma-separated ops, e.g. aten::add.out,aten::relu.out")
if(KERNELS STREQUAL "model")
    set(OPLIST_ARGS --model_file_path=${CMAKE_SOURCE_DIR}/generated/model.pte)
elseif(KERNELS STREQUAL "all")
    set(OPLIST_ARGS --include_all_operators)
elseif(KERNELS STREQUAL "list")
    if(NOT KERNEL_OPS)
        message(FATAL_ERROR "KERNELS=list needs -DKERNEL_OPS=\"aten::add.out,...\"")
    endif()
    set(OPLIST_ARGS --root_ops=${KERNEL_OPS})
else()
    message(FATAL_ERROR "KERNELS must be model, all or list")
endif()
message(STATUS "Kernel registration: ${KERNELS} ${KERNEL_OPS}")
set(KERNEL_REG_DIR ${CMAKE_BINARY_DIR}/selected_kernels)
set(KERNEL_REG_CPP ${KERNEL_REG_DIR}/RegisterCodegenUnboxedKernelsEverything.cpp)
execute_process(
    COMMAND ${PYTHON_EXECUTABLE} -c "import torchgen, os; print(os.path.dirname(torchgen.__file__))"
    OUTPUT_VARIABLE TORCHGEN_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCHGEN_RESULT)
if(NOT TORCHGEN_RESULT EQUAL 0)
    message(FATAL_ERROR "${PYTHON_EXECUTABLE} can't import torchgen -- is it the ExecuTorch venv?")
endif()
file(MAKE_DIRECTORY ${KERNEL_REG_DIR})
file(CONFIGURE OUTPUT ${KERNEL_REG_DIR}/config.txt CONTENT "${KERNELS} ${KERNEL_OPS}\n")
add_custom_command(
    OUTPUT ${KERNEL_REG_CPP}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${KERNEL_REG_DIR}
    COMMAND ${PYTHON_EXECUTABLE} -m codegen.tools.gen_oplist
        --output_path=${KERNEL_REG_DIR}/selected_operators.yaml
        ${OPLIST_ARGS}
    COMMAND ${PYTHON_EXECUTABLE} -m codegen.gen
        --source-path=codegen --install-dir=${KERNEL_REG_DIR}
        --tags-path=${TORCHGEN_DIR}/packaged/ATen/native/tags.yaml
        --aten-yaml-path=${TORCHGEN_DIR}/packaged/ATen/native/native_functions.yaml
        --op-selection-yaml-path=${KERNEL_REG_DIR}/selected_operators.yaml
        --functions-yaml-path=kernels/portable/functions.yaml
    COMMAND ${CMAKE_COMMAND} -DFILE=${KERNEL_REG_CPP} -P ${CMAKE_SOURCE_DIR}/cmake/fix_empty_registration.cmake
    DEPENDS ${CMAKE_SOURCE_DIR}/generated/model.pte ${KERNEL_REG_DIR}/config.txt
    WORKING_DIRECTORY ${EXECUTORCH_SRC_DIR}/executorch
    COMMENT "Kernel registration (${KERNELS})"
)

# ------------------------------------------------------------------ #
#  Imported ExecuTorch libraries                                       #
# ------------------------------------------------------------------ #
function(et_import name path)
    add_library(${name} STATIC IMPORTED)
    set_target_properties(${name} PROPERTIES IMPORTED_LOCATION ${ET_LIB_DIR}/${path})
endfunction()

et_import(executorch_core              libexecutorch_core.a)
et_import(executorch                   libexecutorch.a)
et_import(portable_kernels             kernels/portable/libportable_kernels.a)
et_import(kernels_util_all_deps        kernels/portable/cpu/util/libkernels_util_all_deps.a)
et_import(cortex_m_ops_lib             backends/cortex_m/libcortex_m_ops_lib.a)
et_import(cortex_m_kernels             backends/cortex_m/libcortex_m_kernels.a)
et_import(extension_data_loader        extension/data_loader/libextension_data_loader.a)
et_import(flatccrt                     third-party/flatcc_ep/lib/libflatccrt.a)

set(ET_INCLUDES
    ${EXECUTORCH_SRC_DIR}
    ${EXECUTORCH_SRC_DIR}/executorch/runtime/core/portable_type/c10
    ${EXECUTORCH_SRC_DIR}/executorch/third-party/flatbuffers/include
    ${ET_LIB_DIR}/third-party/flatcc_ep/include
    ${ET_LIB_DIR}/include
    $ENV{HOME}/executorch/et-env/lib/python3.12/site-packages/torch/include
)

# ------------------------------------------------------------------ #
#  Compiler flags                                                      #
# ------------------------------------------------------------------ #
set(CPU_FLAGS "-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard")
set(OPT_LEVEL "-Os" CACHE STRING
    "Optimization level for what this project compiles: its sources, the kernel registration, and CMSIS-NN (the ExecuTorch libraries are prebuilt at -Os)")
set(CMAKE_C_FLAGS
    "${CPU_FLAGS} ${OPT_LEVEL} -g -ffunction-sections -fdata-sections -mno-unaligned-access -DET_LOG_ENABLED=0"
    CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS
    "${CPU_FLAGS} ${OPT_LEVEL} -g -ffunction-sections -fdata-sections -fno-exceptions -fno-rtti -std=c++17 -mno-unaligned-access -DET_LOG_ENABLED=0"
    CACHE STRING "" FORCE)
set(CMAKE_ASM_FLAGS "${CPU_FLAGS} -g" CACHE STRING "" FORCE)
# The MinSizeRel build type would append its own -Os after OPT_LEVEL.
set(CMAKE_C_FLAGS_MINSIZEREL "-DNDEBUG" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_MINSIZEREL "-DNDEBUG" CACHE STRING "" FORCE)

# CMSIS-NN compiled from source with -munaligned-access, as in the
# quantization lab (see its CMakeLists.txt for why).
add_subdirectory(${CMSIS_NN_DIR} ${CMAKE_BINARY_DIR}/cmsis_nn EXCLUDE_FROM_ALL)
target_compile_options(cmsis-nn PRIVATE -munaligned-access)

# syscalls.c defines memcpy/memset as plain byte loops. At -O2, GCC turns
# such a loop into a call to memcpy/memset -- itself -- which recurses until
# the stack overflows. Forbid that transformation for this one file.
set_source_files_properties(src/syscalls.c PROPERTIES COMPILE_OPTIONS "-fno-tree-loop-distribute-patterns")

option(GC_SECTIONS "Link with --gc-sections (drop unreferenced functions and data)" ON)
set(LINK_OPTIONS -nostartfiles -specs=nano.specs -T${CMAKE_SOURCE_DIR}/stm32f407.ld)
if(GC_SECTIONS)
    list(APPEND LINK_OPTIONS -Wl,--gc-sections)
endif()
option(LINEAR_FIX "Link the fixed int8 linear kernel (src/cortex_m_linear_fix.cpp)" ON)
option(CORTEX_M_LIB "Link the Cortex-M operator library and CMSIS-NN (int8 models need them)" ON)

# ------------------------------------------------------------------ #
#  firmware.elf: Model M inference, profile, latency samples           #
# ------------------------------------------------------------------ #
add_executable(firmware.elf
    startup_stm32f407.s
    src/syscalls.c
    src/board.c
    src/noise.c
    src/main.cpp
    ${KERNEL_REG_CPP}
)
if(CORTEX_M_LIB)
    # from the quantization lab; replaces a buggy upstream kernel
    target_sources(firmware.elf PRIVATE src/cortex_m_avgpool_fix.cpp)
    if(LINEAR_FIX)
        target_sources(firmware.elf PRIVATE src/cortex_m_linear_fix.cpp)   # replaces another; see the file
    endif()
endif()
target_compile_definitions(firmware.elf PRIVATE ${FW_DEFINES} C10_USING_CUSTOM_GENERATED_MACROS)
target_include_directories(firmware.elf PRIVATE
    ${ET_INCLUDES}
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/generated
    ${KERNEL_REG_DIR}
    ${EXECUTORCH_SRC_DIR}/executorch/backends/cortex_m/ops
    ${CMSIS_NN_DIR}/Include
)
set_source_files_properties(${KERNEL_REG_CPP} PROPERTIES COMPILE_OPTIONS "-Wno-deprecated-declarations")

# Op registration happens in static initializers that nothing references
# directly; without --whole-archive the linker drops them and load_method()
# fails with OperatorMissing (0x14). The generated registration is an
# object file of this target, so it's always kept.
if(CORTEX_M_LIB)
    target_link_libraries(firmware.elf PRIVATE
        -Wl,--whole-archive cortex_m_ops_lib -Wl,--no-whole-archive cortex_m_kernels cmsis-nn)
endif()
target_link_libraries(firmware.elf PRIVATE
    portable_kernels
    kernels_util_all_deps
    executorch
    executorch_core
    extension_data_loader
    flatccrt
    c m gcc
)
target_link_options(firmware.elf PRIVATE ${LINK_OPTIONS} -Wl,-Map=${CMAKE_BINARY_DIR}/firmware.map)

# Use the binutils that sit next to the compiler found by the toolchain file
# (CMake sets CMAKE_OBJCOPY from it) rather than whatever is on PATH -- on
# macOS the Arm toolchain often isn't on PATH at all.
get_filename_component(ARM_TOOLCHAIN_BIN "${CMAKE_C_COMPILER}" DIRECTORY)
find_program(ARM_SIZE arm-none-eabi-size HINTS "${ARM_TOOLCHAIN_BIN}" REQUIRED)

foreach(elf firmware)
    add_custom_command(TARGET ${elf}.elf POST_BUILD
        COMMAND ${CMAKE_OBJCOPY} -O binary ${elf}.elf ${elf}.bin
        COMMAND ${ARM_SIZE} ${elf}.elf
        COMMENT "${elf}.bin; size:")
endforeach()

set(OPENOCD_CMD openocd -f interface/stlink.cfg -f target/stm32f4x.cfg -c "transport select hla_swd")
add_custom_target(flash
    COMMAND ${OPENOCD_CMD} -c "program ${CMAKE_BINARY_DIR}/firmware.bin 0x08000000 verify reset exit"
    DEPENDS firmware.elf USES_TERMINAL)
