@echo off
REM ltx-strata: configure + build + smoke-run (MSVC via vcvars, CUDA 12.9 conda toolkit, NMake generator)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64 || exit /b 1
set "CMAKE_EXE=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
"%CMAKE_EXE%" -S C:\Users\shrap\ltx-strata -B C:\Users\shrap\ltx-strata\build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DCMAKE_CUDA_COMPILER=C:\cuda129\Library\bin\nvcc.exe -DCUDAToolkit_ROOT=C:\cuda129\Library || exit /b 2
echo === CONFIGURE OK ===
"%CMAKE_EXE%" --build C:\Users\shrap\ltx-strata\build || exit /b 3
echo === BUILD OK ===
REM stage runtime DLLs next to the exe so the smoke run (and the app) can load them
copy /Y C:\vcpkg\installed\x64-windows\bin\abseil_dll.dll C:\Users\shrap\ltx-strata\build\ >nul 2>&1
copy /Y C:\vcpkg\installed\x64-windows\bin\libprotobuf.dll C:\Users\shrap\ltx-strata\build\ >nul 2>&1
C:\Users\shrap\ltx-strata\build\ltx-strata.exe --help
echo === RUN EXIT: %errorlevel% ===