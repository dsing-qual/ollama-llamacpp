set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR arm64)

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_C_COMPILER_TARGET arm64-pc-windows-msvc)
set(CMAKE_CXX_COMPILER_TARGET arm64-pc-windows-msvc)
set(CMAKE_ASM_COMPILER_TARGET arm64-pc-windows-msvc)

set(CMAKE_C_FLAGS_INIT "-march=armv8.7-a -fvectorize -ffp-model=fast -fno-finite-math-only")
set(CMAKE_CXX_FLAGS_INIT "${CMAKE_C_FLAGS_INIT}")
