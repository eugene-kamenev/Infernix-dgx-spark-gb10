find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# CUDA runtime is exposed as a single interface target so every component links the
# same runtime flavour. On Windows the static runtime is used so the apps do not ship
# cudart*.dll; elsewhere it is shared.
add_library(infernix_cuda_runtime INTERFACE)
if(WIN32)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  target_link_libraries(infernix_cuda_runtime INTERFACE CUDA::cudart_static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  target_link_libraries(infernix_cuda_runtime INTERFACE CUDA::cudart)
endif()

# FFmpeg: the prebuilt Windows vcpkg tree has no CMake package config, so resolve it from
# VCPKG_ROOT/VCPKG_TARGET_TRIPLET via the local module (which also exposes FFMPEG_VCPKG_TREE
# for DLL/zlib staging). Other hosts use system FFmpeg via pkg-config.
if(WIN32)
  list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
  if(DEFINED ENV{VCPKG_ROOT} AND DEFINED ENV{VCPKG_TARGET_TRIPLET})
    file(TO_CMAKE_PATH "$ENV{VCPKG_ROOT}/installed/$ENV{VCPKG_TARGET_TRIPLET}" _infernix_vcpkg_tree)
    list(APPEND CMAKE_PREFIX_PATH "${_infernix_vcpkg_tree}")
  endif()
  find_package(FFMPEG REQUIRED)
  add_library(infernix_ffmpeg_dependencies INTERFACE)
  target_include_directories(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(infernix_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARIES})
  set(INFERNIX_FFMPEG_TARGET infernix_ffmpeg_dependencies)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
  set(INFERNIX_FFMPEG_TARGET PkgConfig::FFMPEG)
endif()

# libjpeg(-turbo) decodes JPEG images as Pillow does (media decoding). The codec is
# repository-pinned rather than host-discovered: the checked-in libjpeg-turbo 2.1.5 headers and
# the aarch64 static archive under third_party/libjpeg-turbo are the only accepted implementation,
# so a clean checkout needs no distribution development package and decoded pixels cannot drift
# with a host libjpeg. FFmpeg still needs the system libjpeg.so.8 at runtime, which stays separate.
set(INFERNIX_LIBJPEG_ROOT "${PROJECT_SOURCE_DIR}/third_party/libjpeg-turbo/usr")
set(INFERNIX_LIBJPEG_LIBDIR "${INFERNIX_LIBJPEG_ROOT}/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  if(NOT EXISTS "${INFERNIX_LIBJPEG_LIBDIR}/libjpeg.a")
    message(FATAL_ERROR
      "Infernix is a DGX Spark (aarch64) port: the repository-pinned libjpeg-turbo archive is "
      "missing at '${INFERNIX_LIBJPEG_LIBDIR}/libjpeg.a'")
  endif()
  # Seeded before find_package so FindJPEG adopts the pinned copy instead of searching the host,
  # and forced so a stale or host-derived cache entry from an earlier configure cannot win.
  set(JPEG_INCLUDE_DIR "${INFERNIX_LIBJPEG_ROOT}/include" CACHE PATH "" FORCE)
  set(JPEG_LIBRARY_RELEASE "${INFERNIX_LIBJPEG_LIBDIR}/libjpeg.a" CACHE FILEPATH "" FORCE)
else()
  # Windows ARM64 (N1X-class) uses the configured vcpkg/host libjpeg-turbo; the pinned archive is
  # Linux aarch64 only.
  message(STATUS "Using the configured host libjpeg-turbo for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
endif()
find_package(JPEG REQUIRED)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" AND JPEG_VERSION AND NOT JPEG_VERSION VERSION_EQUAL 80)
  message(WARNING "Host libjpeg reports API version ${JPEG_VERSION}; the pinned copy is libjpeg-turbo 2.1.5 (API 80)")
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(infernix::json INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)
add_library(infernix::toml INTERFACE IMPORTED GLOBAL)
target_include_directories(infernix::toml INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)

# Source base for the custom-template frontend; consumers will link it explicitly.
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

# CPU grammar source base; consumers will link it explicitly.
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)

if(INFERNIX_BUILD_PRODUCT_SUPPORT)
  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
  if(WIN32)
    find_package(CURL 7.85 REQUIRED)
    set(INFERNIX_CURL_TARGET CURL::libcurl)
    if(TARGET CURL::libcurl_shared)
      set(_curl_real CURL::libcurl_shared)
    else()
      set(_curl_real CURL::libcurl_static)
    endif()
    if(TARGET ${_curl_real})
      file(GLOB _curl_dlls "${FFMPEG_VCPKG_TREE}/bin/*.dll")
      if(_curl_dlls)
        set_target_properties(${_curl_real} PROPERTIES
          IMPORTED_LINK_DEPENDENT_LIBRARIES "${_curl_dlls}")
      endif()
    endif()
  else()
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
    set(INFERNIX_CURL_TARGET PkgConfig::LIBCURL)
  endif()
  add_library(infernix::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(infernix::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
