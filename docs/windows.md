# The Windows wheel

No Enzyme package exists for Windows, and LLVM plugins work poorly there, so the Windows wheel is cross-compiled on Linux, in the Dockerfile stage `windows-build`, with the same flang, Enzyme, clang and lld as the Linux wheels. Only the target and the C runtime differ; CMakeLists.txt keeps all platform differences in one block of flags.

1. flang compiles the model to LLVM IR for `x86_64-w64-windows-gnu`, with the intrinsic modules (`iso_c_binding`) of the Windows flang runtime from conda-forge (`flang-rt_win-64`, pinned by checksum; only its `.mod` files are used). They differ from the Linux ones: `c_long` has 4 bytes on Windows.
2. Enzyme differentiates the IR as on Linux; the plugin does not care about the target.
3. clang links the DLLs with lld against the MinGW-w64 C runtime for the Universal CRT and compiler-rt from [llvm-mingw](https://github.com/mstorsjo/llvm-mingw) (pinned by checksum; its compilers are not used).

After the inlining of array assignments (CMakeLists.txt, step 1), the model calls no Fortran runtime on any platform, only `malloc`, `free`, `memcpy`, `memset` and a few functions of libm. So the DLLs import from the Universal CRT (`api-ms-win-crt-*.dll`, part of Windows 10 and later) and from `kernel32.dll`, which the MinGW-w64 start-up code uses. The Dockerfile fails the build if a DLL imports anything else.

## What is in the wheel, and licences

- The DLLs: the model and its derivative, compiled from this repository; the DLL start-up code of the MinGW-w64 runtime (ZPL 2.1, parts public domain or BSD-style); `__chkstk` from compiler-rt (Apache-2.0 with LLVM exception). The MinGW-w64 licence asks binary distributions to reproduce its notice, so the wheel carries `adbasfor/lib/COPYING.MinGW-w64-runtime.txt`.
- Nothing from Microsoft: the build downloads neither the Microsoft C runtime nor the Windows SDK, and the Universal CRT is linked dynamically, from Windows itself.
- flang-rt_win-64 (Apache-2.0 with LLVM exception) is only read at build time.

## Tested

- CI: the job `windows-wheel` installs the wheel on `windows-latest` and runs the tests; the reference tests skip, as they need gfortran and R.
- On Linux under Wine 8 (Python 3.12, numpy 1.26), the tests pass without torch and jax. Against the Linux wheel, the output and gradients of the four sites agree to about 1e-11 relative to their largest value for the coniferous sites and 1e-8 to 1e-7 for the deciduous ones (the phenology amplifies the differences of the C libraries' `exp`, `log` and `pow`).
