# ExecuTorch's codegen writes an uncompilable file (#include "" and an empty
# kernel table) when the model uses no portable ops at all, e.g. an int8
# model whose every op became a cortex_m:: op. Replace it with a stub.
#   cmake -DFILE=<RegisterCodegenUnboxedKernelsEverything.cpp> -P fix_empty_registration.cmake
file(READ ${FILE} content)
string(FIND "${content}" "#include \"\"" pos)
if(NOT pos EQUAL -1)
    file(WRITE ${FILE} "// The model uses no portable kernels: nothing to register.\n")
endif()
