# The Hy4.1 Flash text frontend. CPU only. The frontend and strict_tools tests bring a made-up tokenizer; the others
# compare with the model's own and skip (77) without INFERNIX_HY4_FIXTURES (tests/hy4_flash_fixtures.h).
infernix_add_test(infernix_hy4_flash_tokenizer_golden_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden.cpp"
  LIBRARIES infernix_text infernix::json)

# The host sources the frontend tests use, compiled apart from infernix_model_runtime: linking that
# library device-links every model's kernels, and none of these tests runs one.
set(hy4_flash_frontend "${PROJECT_SOURCE_DIR}/src/models/hy4_flash/frontend")
add_library(infernix_hy4_flash_frontend_test_support STATIC
  "${hy4_flash_frontend}/constraints.cpp"
  "${hy4_flash_frontend}/frontend.cpp"
  "${hy4_flash_frontend}/output_session.cpp"
  "${hy4_flash_frontend}/prompt.cpp"
  "${hy4_flash_frontend}/python_json.cpp"
  "${hy4_flash_frontend}/resources.cpp"
  "${hy4_flash_frontend}/strict_tools.cpp"
  "${hy4_flash_frontend}/tool_calls.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/output_text.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/qwen3_5/frontend/reasoning_loop.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/engine/public_types.cpp"
)
infernix_internal_includes(infernix_hy4_flash_frontend_test_support)
target_include_directories(infernix_hy4_flash_frontend_test_support PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/cpp)
target_include_directories(infernix_hy4_flash_frontend_test_support SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/xgrammar/3rdparty/picojson)
target_link_libraries(infernix_hy4_flash_frontend_test_support
  PUBLIC infernix_grammar infernix_xgrammar infernix_text infernix::json CUDA::nvtx3)

foreach(name frontend strict_tools prompt_golden output_session constraints)
  infernix_add_test(infernix_hy4_flash_${name}_test
    SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_${name}.cpp"
    LIBRARIES infernix_hy4_flash_frontend_test_support)
endforeach()
set_tests_properties(infernix_hy4_flash_tokenizer_golden_test infernix_hy4_flash_prompt_golden_test
  infernix_hy4_flash_output_session_test infernix_hy4_flash_constraints_test
  PROPERTIES SKIP_RETURN_CODE 77)

# infernix-serve over a scripted model (stub_server/): the real HTTP server, Engine, frontend, sampler and
# engine_program.cpp with only the computation replaced, for tests/server/hy4_flash_live.py. It loads the
# artifact's first layer. The directory comes first so that its two headers replace the ones in src/.
if(INFERNIX_BUILD_APPS)
set(hy4_flash_stub "${CMAKE_CURRENT_LIST_DIR}/stub_server")
add_executable(infernix_hy4_flash_stub_serve EXCLUDE_FROM_ALL
  "${PROJECT_SOURCE_DIR}/apps/serve/main.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/engine/engine.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/engine/hy4_flash_instance.cpp"
  "${PROJECT_SOURCE_DIR}/src/models/hy4_flash/program/engine_program.cpp"
  "${hy4_flash_stub}/scripted_program.cpp")
add_dependencies(infernix_hy4_flash_stub_serve infernix_build_id_stamp)
target_include_directories(infernix_hy4_flash_stub_serve BEFORE PRIVATE "${hy4_flash_stub}/scripted" "${hy4_flash_stub}/first_layers")
infernix_internal_includes(infernix_hy4_flash_stub_serve)
target_include_directories(infernix_hy4_flash_stub_serve PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix_hy4_flash_stub_serve PRIVATE
  infernix_serve infernix_engine infernix_model_runtime infernix_cuda_runtime infernix_product_config infernix_product_logging
  infernix::json)

# The real server and the real model, cut to its first layers (INFERNIX_HY4_LAYERS): its text means nothing, but
# equal state gives equal tokens.
add_executable(infernix_hy4_flash_cut_serve EXCLUDE_FROM_ALL
  "${PROJECT_SOURCE_DIR}/apps/serve/main.cpp"
  "${PROJECT_SOURCE_DIR}/src/runtime/engine/hy4_flash_instance.cpp")
add_dependencies(infernix_hy4_flash_cut_serve infernix_build_id_stamp)
target_include_directories(infernix_hy4_flash_cut_serve BEFORE PRIVATE "${hy4_flash_stub}/first_layers")
infernix_internal_includes(infernix_hy4_flash_cut_serve)
target_include_directories(infernix_hy4_flash_cut_serve PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(infernix_hy4_flash_cut_serve PRIVATE
  infernix_serve infernix_engine infernix_model_runtime infernix_cuda_runtime infernix_product_config infernix_product_logging)
endif()
