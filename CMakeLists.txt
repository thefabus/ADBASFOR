# Builds one library per BASFOR variant, BASFOR_<variant>.so: Fortran -> LLVM IR -> Enzyme -> shared library.
#
# Enzyme works on LLVM IR, so the sources are compiled to bitcode with custom commands
# instead of CMake's own Fortran support, which would go straight to object files.
cmake_minimum_required(VERSION 3.22)
project(adbasfor LANGUAGES NONE)

# The defaults fit the Debian packages of apt.llvm.org, as in the Dockerfile, which sets LLVM_VERSION;
# on macOS, CI points LLVM_BIN, FLANG and ENZYME_DIR at Homebrew.
set(LLVM_VERSION "$ENV{LLVM_VERSION}" CACHE STRING "LLVM major version; must match the Enzyme plugin")
if(NOT LLVM_VERSION)
  message(FATAL_ERROR "Set LLVM_VERSION, in the environment or with -DLLVM_VERSION=<major>")
endif()
set(LLVM_BIN /usr/lib/llvm-${LLVM_VERSION}/bin CACHE PATH "Directory of clang, llvm-link and opt")
set(ENZYME_DIR /opt/enzyme CACHE PATH "Directory of the Enzyme plugin LLVMEnzyme-<version>")
find_program(FLANG NAMES flang flang-new HINTS ${LLVM_BIN} REQUIRED)
find_program(CLANG clang HINTS ${LLVM_BIN} REQUIRED)
find_program(LLVM_LINK llvm-link HINTS ${LLVM_BIN} REQUIRED)
find_program(OPT opt HINTS ${LLVM_BIN} REQUIRED)
cmake_path(GET FLANG PARENT_PATH flang_bin)
find_program(FIR_OPT fir-opt HINTS ${flang_bin} ${LLVM_BIN} REQUIRED)
find_file(ENZYME_PLUGIN NAMES LLVMEnzyme-${LLVM_VERSION}.so LLVMEnzyme-${LLVM_VERSION}.dylib
          HINTS ${ENZYME_DIR} REQUIRED)

# clang_flags are of every clang command, which compiles the Enzyme entry point and links the library;
# link_flags of the link only. The model calls no Fortran runtime once its array assignments are
# inlined (step 1 below), so the libraries link none; they need the C library and libm only.
set(clang_flags -fPIC)
set(link_flags -lm)

# The frontend commands below need the intrinsic modules (iso_c_binding), which the driver finds itself.
execute_process(COMMAND ${FLANG} -print-resource-dir OUTPUT_VARIABLE flang_resources
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(GLOB_RECURSE iso_c_binding ${flang_resources}/finclude/iso_c_binding.mod)
if(NOT iso_c_binding)
  message(FATAL_ERROR "No iso_c_binding.mod in ${flang_resources}/finclude")
endif()
list(GET iso_c_binding 0 iso_c_binding)
cmake_path(GET iso_c_binding PARENT_PATH FLANG_MODULES)

# Modules first: each file may only use modules from files before it.
set(model ${CMAKE_SOURCE_DIR}/basfor/model)
set(native ${CMAKE_SOURCE_DIR}/native)
set(fortran_sources
  ${model}/parameters.f90
  ${model}/environment.f90
  ${model}/management.f90
  ${model}/tree.f90
  ${model}/belowgroundres.f90
  ${model}/soil.f90
  ${model}/set_params.f90
  ${native}/reset.f90
  ${model}/BASFOR.f90
  ${native}/basfor_c.f90)

# The Enzyme entry point is the same for every variant.
add_custom_command(
  OUTPUT enzyme_entry.bc
  COMMAND ${CLANG} ${clang_flags} -c -emit-llvm ${native}/adbasfor.cpp -o enzyme_entry.bc
  DEPENDS ${native}/adbasfor.cpp
  VERBATIM)

# add_basfor_variant(<name> [defines...]) builds BASFOR_<name>.so from the model compiled with
# the given preprocessor flags, in its own directory, so that the variants' .mod files stay apart.
function(add_basfor_variant name)
  set(dir ${CMAKE_BINARY_DIR}/${name})
  file(MAKE_DIRECTORY ${dir})
  # 1. Compile the model to LLVM bitcode, unoptimised, in three steps per file: to HLFIR (flang's
  # high-level MLIR), inline its array assignments, on to bitcode.
  # Unoptimised, flang calls its runtime routine _FortranAAssign for array assignments, which Enzyme
  # cannot differentiate. -O1 would inline them, but it also computes x**4 as ((x*x)*x)*x rather than
  # (x*x)**2 as gfortran does, which moves the deciduous sites off the reference (relative
  # differences up to 2e-4), and after LLVM's -O1 passes Enzyme returns NaN gradients. So only the
  # inlining pass runs. The driver can neither stop after HLFIR nor read MLIR, hence the frontend
  # (-fc1) commands.
  set(bitcode)
  set(steps)
  foreach(source ${fortran_sources})
    cmake_path(GET source STEM stem)
    list(APPEND bitcode ${dir}/${stem}.bc)
    list(APPEND steps
      COMMAND ${FLANG} -fc1 -emit-hlfir -fintrinsic-modules-path ${FLANG_MODULES}
              -cpp ${ARGN} -fdefault-real-8 ${source} -o ${stem}.hlfir.mlir
      COMMAND ${FIR_OPT} --inline-hlfir-assign ${stem}.hlfir.mlir -o ${stem}.mlir
      COMMAND ${FLANG} -fc1 -emit-llvm-bc -mrelocation-model pic -pic-level 2 ${stem}.mlir -o ${stem}.bc)
  endforeach()
  add_custom_command(
    OUTPUT ${bitcode}
    ${steps}
    DEPENDS ${fortran_sources}
    WORKING_DIRECTORY ${dir}
    VERBATIM)

  # 2. Link it with the Enzyme entry point into one module, so Enzyme sees the whole program.
  add_custom_command(
    OUTPUT ${dir}/merged.bc
    COMMAND ${LLVM_LINK} ${bitcode} ${CMAKE_BINARY_DIR}/enzyme_entry.bc -o ${dir}/merged.bc
    DEPENDS ${bitcode} ${CMAKE_BINARY_DIR}/enzyme_entry.bc
    VERBATIM)
  add_custom_command(
    OUTPUT ${dir}/simplified.bc
    COMMAND ${OPT} -passes=instcombine,dce ${dir}/merged.bc -o ${dir}/simplified.bc
    DEPENDS ${dir}/merged.bc
    VERBATIM)

  # 3. Generate the gradient code.
  # BASFOR keeps its state in module variables. Without -enzyme-global-activity, Enzyme silently
  # drops the derivative of every load from a global it has not created a shadow for yet.
  add_custom_command(
    OUTPUT ${dir}/gradient.bc
    COMMAND ${OPT} -load=${ENZYME_PLUGIN} -load-pass-plugin=${ENZYME_PLUGIN}
            -passes=enzyme -enzyme-global-activity ${dir}/simplified.bc -o ${dir}/gradient.bc
    DEPENDS ${dir}/simplified.bc ${ENZYME_PLUGIN}
    VERBATIM)

  # 4. Optimise and link the shared library.
  set(library ${dir}/BASFOR_${name}.so)
  add_custom_command(
    OUTPUT ${library}
    COMMAND ${CLANG} ${clang_flags} -shared -O3 -o ${library} ${dir}/gradient.bc ${link_flags}
    DEPENDS ${dir}/gradient.bc
    VERBATIM)

  add_custom_target(basfor_${name} ALL DEPENDS ${library})
  install(PROGRAMS ${library} DESTINATION adbasfor/lib)
endfunction()

# The variant is chosen at compile time: -Ddeciduous adds phenology and an initial reserve pool.
add_basfor_variant(coniferous)
add_basfor_variant(deciduous -Ddeciduous)
