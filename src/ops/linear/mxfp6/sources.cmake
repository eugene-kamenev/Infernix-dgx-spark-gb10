target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/mxfp6_format.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/mxfp6_kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/mxfp6_dispatch.cpp"
)
