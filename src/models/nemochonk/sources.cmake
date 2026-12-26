# NemoChonk (Mistral 5 Nano, NemoChonkForCausalLM / model type nemochonk_text): its own model
# architecture. Config, loader, and tokenizer resources join infernix_model_loading; execution,
# frontend constraints/sessions, and the Program join infernix_model_runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/resources.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/execution/parameters.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/expert_cache.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/forward.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/lossless.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/decode.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/dflash2.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/execution/vision_tower.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/fast_paths.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/vmm_kv_pool.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/program/program.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/image.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/constraints.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
)
