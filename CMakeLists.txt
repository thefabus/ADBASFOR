# Builds one library per BASFOR variant, BASFOR_<variant>.so: Fortran -> LLVM IR -> Enzyme -> shared library.
#
# Enzyme works on LLVM IR, so the sources are compiled to bitcode with custom commands
# instead of CMake's own Fortran support, which would go straight to object files.
cmake_minimum_required(VERSION 3.22)
project(adbasfor LANGUAGES NONE)

set(LLVM_VERSION 16 CACHE STRING "LLVM major version; must match the Enzyme plugin")
set(LLVM_BIN /usr/lib/llvm-${LLVM_VERSION}/bin CACHE PATH "Directory of the LLVM tools")
find_program(FLANG flang-new HINTS ${LLVM_BIN} REQUIRED)
find_program(CLANGXX clang++ HINTS ${LLVM_BIN} REQUIRED)
find_program(LLVM_LINK llvm-link HINTS ${LLVM_BIN} REQUIRED)
find_program(OPT opt HINTS ${LLVM_BIN} REQUIRED)
find_file(ENZYME_PLUGIN LLVMEnzyme-${LLVM_VERSION}.so HINTS /opt/enzyme REQUIRED)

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
  COMMAND ${CLANGXX} -fPIC -c -emit-llvm ${native}/adbasfor.cpp -o enzyme_entry.bc
  DEPENDS ${native}/adbasfor.cpp
  VERBATIM)

# add_basfor_variant(<name> [defines...]) builds BASFOR_<name>.so from the model compiled with
# the given preprocessor flags, in its own directory, so that the variants' .mod files stay apart.
function(add_basfor_variant name)
  set(dir ${CMAKE_BINARY_DIR}/${name})
  file(MAKE_DIRECTORY ${dir})
  set(bitcode)
  foreach(source ${fortran_sources})
    cmake_path(GET source STEM stem)
    list(APPEND bitcode ${dir}/${stem}.bc)
  endforeach()

  # 1. Compile the model to LLVM bitcode.
  add_custom_command(
    OUTPUT ${bitcode}
    COMMAND ${FLANG} -fPIC -O0 -g -cpp ${ARGN} -fdefault-real-8 -c -emit-llvm ${fortran_sources}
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
    COMMAND ${FLANG} -shared -O3 -o ${library} ${dir}/gradient.bc -L${LLVM_BIN}/../lib
    DEPENDS ${dir}/gradient.bc
    VERBATIM)

  add_custom_target(basfor_${name} ALL DEPENDS ${library})
  install(PROGRAMS ${library} DESTINATION adbasfor/lib)
endfunction()

# The variant is chosen at compile time: -Ddeciduous adds phenology and an initial reserve pool.
add_basfor_variant(coniferous)
add_basfor_variant(deciduous -Ddeciduous)
