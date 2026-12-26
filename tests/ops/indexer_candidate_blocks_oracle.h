// DeepSeek-V4.1 indexer candidate-block selection against an exact oracle (ds41_ref.py
// select_candidate_blocks):
//
//   block_score[b] = max over the reachable positions of the block of scores[d]   (-inf if none)
//   block_score[last] = +inf, last = floor((lens[t] - 1) / block_size)
//   kept[b] = b in the top min(topk_blocks, nb) blocks by (score desc, index asc) &&
//             block_score[b] > -inf
//
// Layouts: scores FP32 [clen, T] (d + clen*t); lens I32 [T]; out U8 [ceil(clen/block_size), T].

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace infernix::ops::test {

inline std::vector<std::uint8_t> indexer_candidate_blocks_oracle(
    const std::vector<float>& scores, const std::vector<std::int32_t>& lens, int clen, int columns,
    int topk_blocks, int block_size) {
    const int nb = (clen + block_size - 1) / block_size;
    std::vector<std::uint8_t> out(static_cast<std::size_t>(nb) * columns, 0);
    for (int t = 0; t < columns; ++t) {
        const int len = lens[static_cast<std::size_t>(t)];
        const int last = len == 0 ? -1 : (len - 1) / block_size;
        std::vector<double> bs(static_cast<std::size_t>(nb), -INFINITY);
        for (int b = 0; b < nb; ++b) {
            if (b == last) {
                bs[static_cast<std::size_t>(b)] = INFINITY;
                continue;
            }
            double m = -INFINITY;
            for (int i = 0; i < block_size; ++i) {
                const int d = b * block_size + i;
                if (d < clen && d < len)
                    m = std::fmax(m, static_cast<double>(
                                         scores[static_cast<std::size_t>(d) +
                                                static_cast<std::size_t>(clen) * t]));
            }
            bs[static_cast<std::size_t>(b)] = m;
        }
        std::vector<int> idx(static_cast<std::size_t>(nb));
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (bs[static_cast<std::size_t>(a)] != bs[static_cast<std::size_t>(b)])
                return bs[static_cast<std::size_t>(a)] > bs[static_cast<std::size_t>(b)];
            return a < b;
        });
        const int picks = topk_blocks < nb ? topk_blocks : nb;
        for (int i = 0; i < picks; ++i) {
            const int b = idx[static_cast<std::size_t>(i)];
            if (bs[static_cast<std::size_t>(b)] > -INFINITY)
                out[static_cast<std::size_t>(b) + static_cast<std::size_t>(nb) * t] = 1;
        }
    }
    return out;
}

}  // namespace infernix::ops::test
