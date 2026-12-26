// infernix::ops - the device copies of the VQ2 KV-cache codebook.
#include "ops/kv_cache/append/vq2_kernel.cuh"
#include "ops/kv_cache/vq2_codec.cuh"

namespace infernix::ops {

// The encoder and the decoders stage this table into shared memory.
__device__ std::int8_t g_kv_cache_vq2_codebook[kKVCacheVq2Patterns * 8] = {
#include "ops/kv_cache/vq2_codebook.inc"
};

// The encoder's operands (DR-501): pattern indices, magnitudes, and sign masks in scan order.
__device__ __align__(16) KVCacheVq2EncoderTables g_kv_cache_vq2_encoder = kKVCacheVq2EncoderTables;

} // namespace infernix::ops
