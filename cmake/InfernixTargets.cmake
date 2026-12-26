# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(infernix_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src)
endfunction()

function(infernix_cuda_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --threads=4>)
endfunction()

function(infernix_cuda_non_rdc_archive target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --threads=4>)
endfunction()

# A Windows executable whose narrow argv, environment and file APIs are UTF-8
# (apps/utf8_code_page.manifest: the process ANSI code page is UTF-8, Windows 10 1903+).
function(infernix_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${PROJECT_SOURCE_DIR}/apps/utf8_code_page.manifest)
  endif()
endfunction()

# Collect the FFmpeg/libjpeg/libcurl runtime DLLs from the vcpkg bin tree.
function(infernix_runtime_dll_list out_var)
  set(_list "")
  if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
    foreach(_infernix_dll_glob
      "avutil-*.dll" "avcodec-*.dll" "avformat-*.dll" "swscale-*.dll"
      "swresample-*.dll" "libcurl*.dll" "z.dll" "libz.dll" "jpeg62.dll")
      file(GLOB _infernix_dlls CONFIGURE_DEPENDS "${FFMPEG_VCPKG_TREE}/bin/${_infernix_dll_glob}")
      list(APPEND _list ${_infernix_dlls})
    endforeach()
    list(REMOVE_DUPLICATES _list)
  endif()
  set(${out_var} "${_list}" PARENT_SCOPE)
endfunction()

function(infernix_stage_runtime_dlls target)
  infernix_runtime_dll_list(_infernix_rt_dlls)
  if(NOT _infernix_rt_dlls)
    if(WIN32 AND DEFINED FFMPEG_VCPKG_TREE)
      message(WARNING "infernix: no runtime DLLs found under ${FFMPEG_VCPKG_TREE}/bin; skipping staging for ${target}")
    endif()
    return()
  endif()
  get_property(_infernix_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
  if(_infernix_multi_config)
    set(_infernix_app_dir "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
  else()
    set(_infernix_app_dir "${CMAKE_CURRENT_BINARY_DIR}")
  endif()
  string(MD5 _infernix_dir_key "${CMAKE_CURRENT_BINARY_DIR}")
  string(SUBSTRING "${_infernix_dir_key}" 0 12 _infernix_dir_key)
  set(_infernix_stage infernix_stage_runtime_dlls_${_infernix_dir_key})
  if(NOT TARGET ${_infernix_stage})
    add_custom_target(${_infernix_stage}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${_infernix_app_dir}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_infernix_rt_dlls} "${_infernix_app_dir}"
      COMMENT "Staging runtime DLLs (ffmpeg/curl) in ${CMAKE_CURRENT_BINARY_DIR}"
      VERBATIM)
  endif()
  add_dependencies(${target} ${_infernix_stage})
endfunction()

function(infernix_stage_test_runtime_dlls anchor_target)
  if(NOT WIN32 OR NOT DEFINED FFMPEG_VCPKG_TREE)
    return()
  endif()
  infernix_runtime_dll_list(_infernix_test_rt_dlls)
  if(NOT _infernix_test_rt_dlls)
    return()
  endif()
  add_custom_target(infernix_stage_test_runtime_dlls ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${anchor_target}>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_infernix_test_rt_dlls}
            "$<TARGET_FILE_DIR:${anchor_target}>"
    COMMENT "Staging runtime DLLs (ffmpeg/curl) next to test executables")
  get_directory_property(_infernix_test_targets BUILDSYSTEM_TARGETS)
  foreach(_infernix_test_target IN LISTS _infernix_test_targets)
    get_target_property(_infernix_test_type ${_infernix_test_target} TYPE)
    if(_infernix_test_type STREQUAL "EXECUTABLE")
      add_dependencies(${_infernix_test_target} infernix_stage_test_runtime_dlls)
    endif()
  endforeach()
endfunction()
