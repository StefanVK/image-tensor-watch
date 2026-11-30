@echo off
rem Builds build\demo.exe with MSVC (finds Visual Studio through vswhere if cl is not on PATH).
setlocal
cd /d "%~dp0"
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
cl /nologo /Zi /Od /EHsc /std:c++17 /Fo:build\ /Fd:build\ demo.cpp /Fe:build\demo.exe /link /DEBUG:FULL
