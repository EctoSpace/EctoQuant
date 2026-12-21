@echo off
rem Builds native\cuda with CUDA 13.0 (pinned: CUDA_PATH may still name an older toolkit that cannot target sm_120)
rem and the newest Visual Studio C++ toolset found by vswhere. Output: native\cuda\build\
rem GPU targets: ECTOQUANT_CUDA_ARCHS (e.g. 80-real;86-real;89-real;120-real), default 120-real. The list is passed on
rem every run, so unsetting the variable returns to 120-real instead of keeping the value cached in CMakeCache.txt.
setlocal
set "HERE=%~dp0"
set "NVCC=%CUDA_PATH_V13_0%\bin\nvcc.exe"
if not exist "%NVCC%" (
  echo CUDA 13.0 not found: CUDA_PATH_V13_0 is unset or has no bin\nvcc.exe
  exit /b 1
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo vswhere.exe not found; install Visual Studio 2022 with the C++ workload
  exit /b 1
)
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo no Visual Studio installation with the x64 C++ tools
  exit /b 1
)
rem vcvars64.bat looks for vswhere.exe on PATH and prints "'vswhere.exe' is not recognized" when it is missing.
for %%d in ("%VSWHERE%") do set "PATH=%%~dpd;%PATH%"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "CUDA_PATH=%CUDA_PATH_V13_0%"
set "PATH=%CUDA_PATH_V13_0%\bin;%PATH%"
set "ARCHS=120-real"
if defined ECTOQUANT_CUDA_ARCHS set "ARCHS=%ECTOQUANT_CUDA_ARCHS%"
echo [ectoquant] configuring native\cuda for CMAKE_CUDA_ARCHITECTURES=%ARCHS%
cmake -S "%HERE%." -B "%HERE%build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="%NVCC:\=/%" "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" || exit /b 1
cmake --build "%HERE%build" || exit /b 1
endlocal
