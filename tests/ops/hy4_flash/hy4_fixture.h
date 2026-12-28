// Minimal reader for the Hy4.1 golden fixtures (safetensors subset). Depends only on nlohmann/json (third_party).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
namespace hy4_fixture {
struct Tensor {
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<char> bytes;
    int64_t size() const { int64_t n = 1; for (auto d : shape) n *= d; return n; }
    template <class T> const T* as() const {
        const size_t w = dtype == "F64" || dtype == "I64" ? 8 : dtype == "U8" ? 1 : 4;
        if (sizeof(T) != w) throw std::runtime_error("fixture dtype is " + dtype);
        return reinterpret_cast<const T*>(bytes.data());
    }
};
using Fixture = std::map<std::string, Tensor>;
inline Fixture load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open fixture " + path);
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    std::string h(n, '\0');
    f.read(h.data(), static_cast<std::streamsize>(n));
    Fixture out;
    const nlohmann::json header = nlohmann::json::parse(h); // named: items() keeps a reference to it
    for (const auto& [k, v] : header.items()) {
        if (k == "__metadata__") continue;
        Tensor t{v["dtype"], v["shape"].get<std::vector<int64_t>>(), {}};
        const int64_t a = v["data_offsets"][0], b = v["data_offsets"][1];
        t.bytes.resize(static_cast<size_t>(b - a));
        f.seekg(static_cast<std::streamoff>(8 + n) + a);
        f.read(t.bytes.data(), b - a);
        if (!f) throw std::runtime_error("short fixture " + path);
        out.emplace(k, std::move(t));
    }
    return out;
}
// Largest error of rounding a value of magnitude |x| to BF16 (8 significant bits); 2^-134 for zero and subnormals.
inline double bf16_half_step(double x) {
    const double a = std::abs(x);
    return a < 0x1p-126 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(a) - 8);
}
// Largest |actual - expected| / tolerance. Pass when <= 1. bf16_result adds half a BF16 step for a rounded output.
// The tolerance tensor may be the full shape or have a trailing dimension of 1.
template <class T>
double worst_ratio(const T* actual, const Tensor& expected, const Tensor& tol, bool bf16_result = false) {
    const double *e = expected.as<double>(), *t = tol.as<double>();
    const int64_t n = expected.size(), per = n / tol.size();
    double worst = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double tol_i = t[i / per];  // the rounded value is within tol_i of e, so take the step at the largest magnitude it can have
        const double r = std::abs(static_cast<double>(actual[i]) - e[i]) / (tol_i + (bf16_result ? bf16_half_step(std::abs(e[i]) + tol_i) : 0));
        if (!(r <= worst)) worst = std::isnan(r) ? HUGE_VAL : r;  // a NaN kept as it is would give way to the next value
    }
    return worst;
}
}  // namespace hy4_fixture
