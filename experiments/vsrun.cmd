@echo off
REM Run a command inside the MSVC x64 developer environment (needed for gsplat JIT / pytorch3d build).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set DISTUTILS_USE_SDK=1
set TORCH_CUDA_ARCH_LIST=8.9
REM CUDA 13 CCCL headers require the standard-conforming MSVC preprocessor
set "NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor"
%*
