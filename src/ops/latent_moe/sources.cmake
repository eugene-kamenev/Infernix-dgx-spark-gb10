# Hy4.1 Flash's latent mixture of experts: resident NVFP4 experts with a clamped SwiGLU.
target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/latent_experts.cu"
  "${CMAKE_CURRENT_LIST_DIR}/latent_router.cu")
