# Hy4.1 Flash (HYV4Flash): the text frontend - tokenizer resources, chat format, output session,
# grammars. CPU only. The tokenizer resources join infernix_model_loading, the rest the runtime.
target_sources(infernix_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/resources.cpp"
)

target_sources(infernix_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/frontend/constraints.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/frontend.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/output_session.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/prompt.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/python_json.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/strict_tools.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/frontend/tool_calls.cpp"
)
