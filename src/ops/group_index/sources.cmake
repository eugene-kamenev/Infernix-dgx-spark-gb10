# Hy4.1 Flash's compressed indexer: gated 4-token group keys, scoring and exact selection
# (include/infernix/ops/group_index.h).
target_sources(infernix_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/group_index.cu"
  "${CMAKE_CURRENT_LIST_DIR}/group_topk.cu")
