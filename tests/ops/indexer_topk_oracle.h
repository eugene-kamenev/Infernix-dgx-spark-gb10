// DeepSeek-V4.1 indexer top-k selection against an exact oracle (ds41_ref.py Layer.indexer):
//
//   masked[d] = scores[d]  if d < lens[t] and (no block mask or blocks[d/8, t] != 0), else -inf
//   select the topk positions by (masked score desc, position asc)   // ties: lower position
//   sort the selected positions ascending
//   out[j, t] = (position < lens[t]) ? position + offset : -1
//
// Layouts: scores FP32 [clen, T] (d + clen*t); lens I32 [T]; blocks U8 [ceil(clen/8), T]
// (optional); out I32 [topk, T] (j + topk*t).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

namespace infernix::ops::test {

inline std::vector<std::int32_t> indexer_topk_oracle(const std::vector<float>& scores,
                                                     const std::vector<std::int32_t>& lens,
                                                     const std::vector<std::uint8_t>* blocks,
                                                     int clen, int columns, int topk, int offset,
                                                     int nb) {
    std::vector<std::int32_t> out(static_cast<std::size_t>(topk) * columns, 0);
    for (int t = 0; t < columns; ++t) {
        std::vector<double> v(static_cast<std::size_t>(clen), -INFINITY);
        for (int d = 0; d < clen; ++d) {
            const bool reachable = d < lens[static_cast<std::size_t>(t)];
            const bool kept = blocks == nullptr ||
                              (*blocks)[static_cast<std::size_t>(d >> 3) +
                                        static_cast<std::size_t>(nb) * t] != 0;
            if (reachable && kept) v[static_cast<std::size_t>(d)] = scores[static_cast<std::size_t>(d) + static_cast<std::size_t>(clen) * t];
        }
        std::vector<int> idx(static_cast<std::size_t>(clen));
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) {
            if (v[static_cast<std::size_t>(a)] != v[static_cast<std::size_t>(b)])
                return v[static_cast<std::size_t>(a)] > v[static_cast<std::size_t>(b)];
            return a < b;
        });
        std::vector<int> sel(idx.begin(), idx.begin() + topk);
        std::sort(sel.begin(), sel.end());
        for (int j = 0; j < topk; ++j)
            out[static_cast<std::size_t>(j) + static_cast<std::size_t>(topk) * t] =
                sel[static_cast<std::size_t>(j)] < lens[static_cast<std::size_t>(t)]
                    ? sel[static_cast<std::size_t>(j)] + offset
                    : -1;
    }
    return out;
}

}  // namespace infernix::ops::test
