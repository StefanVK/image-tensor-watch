@echo off
rem Builds build\demo_torch.exe with MSVC against libtorch.
rem LIBTORCH: a libtorch directory (include\, lib\) -- a pip torch package directory works too.
rem If unset, it is taken from the "torch" module of the python on PATH.
setlocal
cd /d "%~dp0"
rem Skip when build\demo_torch.exe is newer than the source (compiling against libtorch is slow).
if not exist build\demo_torch.exe goto needbuild
powershell -NoProfile -Command "exit [int]((Get-Item demo_torch.cpp).LastWriteTime -gt (Get-Item build\demo_torch.exe).LastWriteTime)"
if not errorlevel 1 (
  echo build\demo_torch.exe is up to date
  exit /b 0
)
:needbuild
if defined LIBTORCH goto havetorch
for /f "usebackq tokens=*" %%i in (`python -c "import torch,os;print(os.path.dirname(torch.__file__))"`) do set "LIBTORCH=%%i"
if not defined LIBTORCH (
  echo LIBTORCH not set and no python with torch found
  exit /b 1
)
:havetorch
where cl >nul 2>nul
if not errorlevel 1 goto build
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
  echo Visual Studio with C++ tools not found
  exit /b 1
)
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
:build
if not exist build mkdir build
rem libtorch release builds need the release CRT (/MD).
cl /nologo /Zi /Od /MD /EHsc /std:c++17 /permissive- /Zc:__cplusplus /wd4067 /wd4624 /wd4251 /wd4275 ^
  /I"%LIBTORCH%\include" /I"%LIBTORCH%\include\torch\csrc\api\include" ^
  /Fo:build\ /Fd:build\ demo_torch.cpp /Fe:build\demo_torch.exe ^
  /link /DEBUG:FULL /LIBPATH:"%LIBTORCH%\lib" c10.lib torch_cpu.lib
if errorlevel 1 exit /b 1
echo %LIBTORCH%> build\libtorch_dir.txt
