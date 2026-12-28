# Hy4.1 Flash's latent attention: cache rows, sliding and grouped attention with a sink, gated output.
target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/latent_attention.cu")
