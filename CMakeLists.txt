cmake_minimum_required(VERSION 3.16)
project(YoloXCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_CUDA_EP "Enable CUDA Execution Provider if available" ON)

set(PROJECT_DEPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

# Prefer project-relative dependencies for easier setup/packaging, while
# still allowing users/CI to override via -DOpenCV_DIR / -DONNXRUNTIME_DIR.
if(NOT OpenCV_DIR AND EXISTS "${PROJECT_DEPS_DIR}/opencv/build/OpenCVConfig.cmake")
  set(OpenCV_DIR "${PROJECT_DEPS_DIR}/opencv/build" CACHE PATH "OpenCV config directory")
endif()

if(NOT ONNXRUNTIME_DIR)
  file(GLOB _ORT_CANDIDATES "${PROJECT_DEPS_DIR}/onnxruntime-win-x64-*")
  list(SORT _ORT_CANDIDATES)
  list(REVERSE _ORT_CANDIDATES)
  foreach(_cand IN LISTS _ORT_CANDIDATES)
    if(EXISTS "${_cand}/include/onnxruntime_cxx_api.h" AND EXISTS "${_cand}/lib/onnxruntime.lib")
      set(ONNXRUNTIME_DIR "${_cand}" CACHE PATH "ONNX Runtime root directory")
      break()
    endif()
  endforeach()
endif()

find_package(OpenCV REQUIRED)
find_package(yaml-cpp REQUIRED)

# Set ONNXRUNTIME_DIR manually if auto-detection can't find headers/libs:
# cmake -DONNXRUNTIME_DIR="D:/3rdparty/onnxruntime-win-x64-gpu-1.24.4" ..
if(NOT ONNXRUNTIME_DIR)
  message(FATAL_ERROR "Cannot find ONNX Runtime. Please set ONNXRUNTIME_DIR to your ONNX Runtime root.")
endif()

set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_DIR}/include")
set(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_DIR}/lib")

add_executable(yolox_cpp
  src/main.cpp
)

target_include_directories(yolox_cpp PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_directories(yolox_cpp PRIVATE
  ${ONNXRUNTIME_LIB_DIR}
)

target_link_libraries(yolox_cpp PRIVATE
  ${OpenCV_LIBS}
  onnxruntime
)

# Prefer the imported target so include directories are propagated correctly.
if(TARGET yaml-cpp::yaml-cpp)
  target_link_libraries(yolox_cpp PRIVATE yaml-cpp::yaml-cpp)
elseif(TARGET yaml-cpp)
  target_link_libraries(yolox_cpp PRIVATE yaml-cpp)
endif()

if(USE_CUDA_EP)
  target_compile_definitions(yolox_cpp PRIVATE USE_CUDA_EP=1)
endif()

# -----------------------------------------------------------------------------
# CUDA runtime on Windows (optional)
# CMake cannot change the user's global PATH; instead we can:
# 1) POST_BUILD copy cudart/cublas DLLs next to the exe (works from any cwd)
# 2) VS_DEBUGGER_ENVIRONMENT so F5 in Visual Studio prepends CUDA bin to PATH
#
# Requires NVIDIA CUDA Toolkit installed and CUDA_PATH set (installer usually sets it).
# Override: cmake -DCUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.5" ...
# -----------------------------------------------------------------------------
if(WIN32 AND USE_CUDA_EP)
  option(COPY_CUDA_RUNTIME_TO_OUTPUT
    "Copy CUDA runtime DLLs (cudart, cublas, ...) from CUDA toolkit bin to exe output dir"
    ON)

  if(DEFINED CUDA_PATH AND NOT CUDA_PATH STREQUAL "")
    set(_CUDA_ROOT "${CUDA_PATH}")
  elseif(DEFINED ENV{CUDA_PATH} AND NOT "$ENV{CUDA_PATH}" STREQUAL "")
    set(_CUDA_ROOT "$ENV{CUDA_PATH}")
  else()
    set(_CUDA_ROOT "")
  endif()

  if(_CUDA_ROOT)
    file(TO_CMAKE_PATH "${_CUDA_ROOT}" _CUDA_ROOT)
    set(_CUDA_BIN "${_CUDA_ROOT}/bin")
  endif()

  if(COPY_CUDA_RUNTIME_TO_OUTPUT AND _CUDA_ROOT AND EXISTS "${_CUDA_BIN}")
    message(STATUS "CUDA runtime copy: ${_CUDA_BIN} -> output dir")
    file(GLOB _CUDA_RUNTIME_DLLS
      "${_CUDA_BIN}/cudart64_*.dll"
      "${_CUDA_BIN}/cublas64_*.dll"
      "${_CUDA_BIN}/cublasLt64_*.dll")
    foreach(_dll IN LISTS _CUDA_RUNTIME_DLLS)
      add_custom_command(TARGET yolox_cpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" $<TARGET_FILE_DIR:yolox_cpp>
        VERBATIM)
    endforeach()
  elseif(COPY_CUDA_RUNTIME_TO_OUTPUT)
    message(STATUS "COPY_CUDA_RUNTIME_TO_OUTPUT is ON but CUDA_PATH is unset or bin missing; skipping CUDA DLL copy.")
  endif()

  if(MSVC AND _CUDA_ROOT AND EXISTS "${_CUDA_BIN}")
    file(TO_NATIVE_PATH "${_CUDA_BIN}" _cuda_bin_native)
    # $<TARGET_FILE_DIR:yolox_cpp> works with multi-config (Release/Debug) VS outputs
    set_property(TARGET yolox_cpp PROPERTY VS_DEBUGGER_ENVIRONMENT
      "PATH=${_cuda_bin_native};$<TARGET_FILE_DIR:yolox_cpp>;%PATH%")
  endif()
endif()
