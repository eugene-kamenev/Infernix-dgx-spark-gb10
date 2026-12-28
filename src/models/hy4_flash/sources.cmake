# Hy4.1 Flash (HYV4FlashForCausalLM / model type hy4_flash): config and loader join infernix_model_loading,
# execution and the Program infernix_model_runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/matrices.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/dfly/checkpoint.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dfly/companion.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dfly/costs.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dfly/drafter.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dfly/length.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/engram.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/state.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/conversations.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/engine_program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/scoring.cpp"
)
