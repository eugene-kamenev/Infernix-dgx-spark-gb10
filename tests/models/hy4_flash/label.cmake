# `ctest -L hy4_flash` selects every Hy4.1 Flash test. Included after the suite-wide label loop, which sets LABELS
# anew. Set INFERNIX_HY4_FIXTURES, INFERNIX_HY4_ARTIFACT and INFERNIX_HY4_STRICT=1 (tests/hy4_flash_fixtures.h) for a run that counts.
foreach(name
    hy4_flash_tokenizer_golden hy4_flash_prompt_golden hy4_flash_output_session hy4_flash_constraints hy4_flash_frontend hy4_flash_strict_tools
    hy4_flash_engram_rows hy4_flash_engram_reads hy4_flash_engine_options hy4_flash_load_rules hy4_flash_converted_files
    hy4_flash_memory_plan hy4_flash_conversations hy4_flash_prefix_opt_out hy4_flash_program_bits
    hy4_flash_drafted_round hy4_flash_drafter hy4_flash_draw_law hy4_flash_scoring
    group_index group_index_golden latent_attention latent_attention_golden ihc ihc_golden
    drafted_block engram_gate engram_gate_golden latent_experts latent_moe_fixture latent_router latent_router_golden
    linear_hy4_flash)
  set_property(TEST infernix_${name}_test APPEND PROPERTY LABELS hy4_flash)
endforeach()
