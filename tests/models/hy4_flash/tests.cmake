# The Engram hash against the converter's fixture (CPU only).
infernix_add_test(infernix_hy4_flash_engram_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_rows.cpp"
  LIBRARIES infernix_model_runtime
  NEEDS_SOURCE_DIR)
# What a start refuses from an artifact's directory alone (host only).
infernix_add_test(infernix_hy4_flash_load_rules_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_load_rules.cpp"
  LIBRARIES infernix_model_runtime
  NEEDS_SOURCE_DIR)
# The converter's own files, loaded operand by operand; without model files.
infernix_add_op_test(infernix_hy4_flash_converted_files_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_converted_files.cpp"
  LIBRARIES infernix_model_runtime
  NEEDS_SOURCE_DIR)
infernix_add_test(infernix_hy4_flash_engine_options_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_options.cpp"
  LIBRARIES infernix_engine infernix_model_runtime infernix_cuda_runtime infernix::json)
infernix_add_test(infernix_hy4_flash_memory_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_memory_plan.cpp"
  LIBRARIES infernix_model_runtime)
infernix_add_test(infernix_hy4_flash_engram_reads_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_reads.cpp"
  LIBRARIES infernix_model_runtime infernix_cuda_runtime)
set_tests_properties(infernix_hy4_flash_engram_reads_test PROPERTIES SKIP_RETURN_CODE 77)
# The prefix cache's bookkeeping (host only).
infernix_add_test(infernix_hy4_flash_conversations_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_conversations.cpp"
  LIBRARIES infernix_model_runtime)
# What a drafted round counts and teaches (host only).
infernix_add_test(infernix_hy4_flash_drafted_round_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_drafted_round.cpp"
  LIBRARIES infernix_model_runtime)
# Prompts that opt out of it: the real EngineProgram over held_prompts/, whose headers come first.
infernix_add_test(infernix_hy4_flash_prefix_opt_out_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_opt_out.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/hy4_flash/program/engine_program.cpp"
  LIBRARIES infernix_model_runtime infernix_cuda_runtime infernix::json)
target_include_directories(infernix_hy4_flash_prefix_opt_out_test BEFORE PRIVATE "${CMAKE_CURRENT_LIST_DIR}/held_prompts")
set_tests_properties(infernix_hy4_flash_prefix_opt_out_test PROPERTIES SKIP_RETURN_CODE 77)
# Equal bits however a row is read, on the first layers of the converted model (INFERNIX_HY4_ARTIFACT names it).
infernix_add_test(infernix_hy4_flash_program_bits_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_program_bits.cpp"
  LIBRARIES infernix_model_runtime infernix_cuda_runtime)
set_tests_properties(infernix_hy4_flash_program_bits_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
# DFly2.1's drafter: length policy and drafted rounds.
infernix_add_op_test(infernix_hy4_flash_drafter_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_drafter.cpp"
  LIBRARIES infernix_model_runtime infernix::json)
# Scoring's head and log-probabilities on a synthetic head.
infernix_add_op_test(infernix_hy4_flash_scoring_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_scoring.cpp"
  LIBRARIES infernix_model_runtime infernix_linear_test_support)
# The law of a narrowed draw, against FP64.
infernix_add_op_test(infernix_hy4_flash_draw_law_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_draw_law.cpp"
  LIBRARIES infernix_model_runtime)
# Scoring on the whole model (INFERNIX_HY4_ARTIFACT names it; about 100 GB of memory), so not part of `ctest -L hy4_flash`.
infernix_add_test(infernix_hy4_flash_engine_score_real_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_score_real.cpp"
  LIBRARIES infernix_engine)
