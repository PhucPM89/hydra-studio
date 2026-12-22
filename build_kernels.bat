@echo off
setlocal
cd /d "%~dp0"

set "VCVARS="
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if exist "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"

if "%VCVARS%"=="" (
    echo [ERROR] Visual Studio 2022 C++ Build Tools ^(vcvars64.bat^) not found.
    exit /b 1
)

call "%VCVARS%" >nul

echo [1/2] Building HYDRA v11.4 VQ512+FP16KV engine ^(qwen4_moe_hydra_v8.dll^)...
cl /O2 /arch:AVX2 /openmp /EHsc /std:c++17 /LD "%~dp0kernels\qwen4_moe_hydra_v8.cpp" ^
   /Fo:"%~dp0kernels\qwen4_moe_hydra_v8.obj" ^
   /Fe:"%~dp0kernels\qwen4_moe_hydra_v8.dll"
if errorlevel 1 exit /b 1

echo [2/2] Building HYDRA v7.3 lossless AD-Q4_K_M engine ^(qwen4_moe_hydra.dll^)...
cl /O2 /arch:AVX2 /openmp /EHsc /std:c++17 /LD "%~dp0kernels\qwen4_moe_hydra.cpp" ^
   /Fo:"%~dp0kernels\qwen4_moe_hydra.obj" ^
   /Fe:"%~dp0kernels\qwen4_moe_hydra.dll"
if errorlevel 1 exit /b 1

echo [OK] Built HYDRA engine DLLs successfully!
