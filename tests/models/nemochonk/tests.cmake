# NemoChonk dynamic VMM KV pool geometry and water-filling budget properties.
infernix_add_test(infernix_nemochonk_vmm_kv_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vmm_kv.cpp"
  LIBRARIES infernix_model_runtime)

# NemoChonk fast-path selection and reproducible-route contract.
infernix_add_test(infernix_nemochonk_fast_paths_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fast_paths.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)

# The NemoChonk prefill forward on the real artifact (finite outputs; the last column's argmax).
infernix_add_test(infernix_nemochonk_forward_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_forward_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_nemochonk_forward_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The decode step on the real artifact: the seeded state (prefill) then one decode token against
# the full prefill's last column (the same argmax).
infernix_add_test(infernix_nemochonk_decode_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_decode_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_nemochonk_decode_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# The Tekken tokenizer against mistral-common's ids (generate_tokenizer_golden.py).
infernix_add_test(infernix_nemochonk_tokenizer_golden_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tokenizer_golden_real.cpp"
  LIBRARIES infernix_text infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_nemochonk_tokenizer_golden_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The Mistral V15 chat encoding against mistral-common's ids (generate_prompt_golden.py).
infernix_add_test(infernix_nemochonk_prompt_golden_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_golden.cpp"
  LIBRARIES infernix_model_runtime infernix::json
  NEEDS_SOURCE_DIR)
set_tests_properties(infernix_nemochonk_prompt_golden_test PROPERTIES SKIP_RETURN_CODE 77)

# The NemoChonk frontend over the real Tekken resources: PromptInput -> Mistral V15 ids,
# vision img_first ordering, and xgrammar constrained decoding / tool_choice enforcement.
infernix_add_test(infernix_nemochonk_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend_real.cpp"
  LIBRARIES infernix_model_runtime infernix_media_decode)
set_tests_properties(infernix_nemochonk_frontend_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The NemoChonk output session: channels, stops, the thinking budget and Mistral tool calls.
infernix_add_test(infernix_nemochonk_output_session_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_output_session.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_nemochonk_output_session_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The NemoChonk Program on the real artifact: plan/bind/prefill/decode/commit/finish driven
# directly as the EngineCore drives it, with the output session decoding the sampled tokens.
infernix_add_test(infernix_nemochonk_program_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_nemochonk_program_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# NemoChonk through the public Engine: construction, prepare, submit, wait.
infernix_add_test(infernix_nemochonk_engine_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES infernix_engine infernix_model_runtime)
set_tests_properties(infernix_nemochonk_engine_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# NemoChonk Pixtral + patch_merge vision tower, Mistral V15 token grid, and prefix-cache isolation.
infernix_add_test(infernix_nemochonk_vision_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES infernix_model_runtime infernix_media_decode)
set_tests_properties(infernix_nemochonk_vision_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 3600)

# Repeated pauses during prefill, replay and decode: admission accounting, saved frontier and
# greedy output against an unpaused run.
infernix_add_test(infernix_nemochonk_pause_resume_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pause_resume_real.cpp"
  LIBRARIES infernix_model_runtime)
set_tests_properties(infernix_nemochonk_pause_resume_real_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE LABELS "gpu;real" TIMEOUT 600)
