# Builds BASFOR_conif.so: Fortran -> LLVM IR -> Enzyme -> shared library.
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

foreach(source ${fortran_sources})
  cmake_path(GET source STEM name)
  list(APPEND fortran_bitcode ${name}.bc)
endforeach()

# 1. Compile the model and the Enzyme entry point to LLVM bitcode.
add_custom_command(
  OUTPUT ${fortran_bitcode}
  COMMAND ${FLANG} -fPIC -O0 -g -cpp -fdefault-real-8 -c -emit-llvm ${fortran_sources}
  DEPENDS ${fortran_sources}
  VERBATIM)
add_custom_command(
  OUTPUT enzyme_entry.bc
  COMMAND ${CLANGXX} -fPIC -c -emit-llvm ${native}/adbasfor.cpp -o enzyme_entry.bc
  DEPENDS ${native}/adbasfor.cpp
  VERBATIM)

# 2. Link everything into one module, so Enzyme sees the whole program.
add_custom_command(
  OUTPUT merged.bc
  COMMAND ${LLVM_LINK} ${fortran_bitcode} enzyme_entry.bc -o merged.bc
  DEPENDS ${fortran_bitcode} enzyme_entry.bc
  VERBATIM)
add_custom_command(
  OUTPUT simplified.bc
  COMMAND ${OPT} -passes=instcombine,dce merged.bc -o simplified.bc
  DEPENDS merged.bc
  VERBATIM)

# 3. Generate the gradient code.
# BASFOR keeps its state in module variables. Without -enzyme-global-activity, Enzyme silently
# drops the derivative of every load from a global it has not created a shadow for yet.
add_custom_command(
  OUTPUT gradient.bc
  COMMAND ${OPT} -load=${ENZYME_PLUGIN} -load-pass-plugin=${ENZYME_PLUGIN}
          -passes=enzyme -enzyme-global-activity simplified.bc -o gradient.bc
  DEPENDS simplified.bc ${ENZYME_PLUGIN}
  VERBATIM)

# 4. Optimise and link the shared library.
add_custom_command(
  OUTPUT BASFOR_conif.so
  COMMAND ${FLANG} -shared -O3 -o BASFOR_conif.so gradient.bc -L${LLVM_BIN}/../lib
  DEPENDS gradient.bc
  VERBATIM)

add_custom_target(basfor_conif ALL DEPENDS BASFOR_conif.so)
install(PROGRAMS ${CMAKE_BINARY_DIR}/BASFOR_conif.so DESTINATION adbasfor/lib)
