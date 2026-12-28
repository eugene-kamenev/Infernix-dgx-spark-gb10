#pragma once

// Minimal safetensors reader for the Hy4.1 Flash golden fixtures (F32, F64, I32, BF16). Test-only.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::test {

class SafetensorsFixture {
public:
    struct Entry {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::uint64_t begin = 0, end = 0;
        [[nodiscard]] std::size_t numel() const {
            std::size_t n = 1;
            for (const auto extent : shape) { n *= static_cast<std::size_t>(extent); }
            return n;
        }
    };

    explicit SafetensorsFixture(const std::string& path) : file_(path, std::ios::binary) {
        if (!file_) { throw std::runtime_error("cannot open fixture " + path); }
        std::uint64_t bytes = 0;
        file_.read(reinterpret_cast<char*>(&bytes), 8);
        header_.resize(bytes);
        file_.read(header_.data(), static_cast<std::streamsize>(bytes));
        if (!file_) { throw std::runtime_error("truncated fixture " + path); }
        data_ = 8 + bytes;
    }

    // The header is flat: "name":{"dtype":"F32","shape":[..],"data_offsets":[a,b]}.
    [[nodiscard]] Entry entry(const std::string& name) const {
        const auto at = header_.find('"' + name + '"');
        if (at == std::string::npos) { throw std::runtime_error("fixture has no tensor " + name); }
        const auto stop         = header_.find('}', at);
        const std::string block = header_.substr(at + name.size() + 2, stop - at - name.size() - 2);
        Entry e;
        const auto dtype = block.find('"', block.find(':', block.find("\"dtype\"")));
        e.dtype          = block.substr(dtype + 1, block.find('"', dtype + 1) - dtype - 1);
        const auto list  = [&](const char* key) {
            const auto open = block.find('[', block.find(key));
            std::vector<std::int64_t> out;
            for (std::size_t p = open + 1; block[p] != ']';) {
                if (block[p] == ',' || block[p] == ' ') { ++p; continue; }
                std::size_t used = 0;
                out.push_back(std::stoll(block.substr(p), &used));
                p += used;
            }
            return out;
        };
        e.shape            = list("\"shape\"");
        const auto offsets = list("\"data_offsets\"");
        e.begin            = static_cast<std::uint64_t>(offsets.at(0));
        e.end              = static_cast<std::uint64_t>(offsets.at(1));
        return e;
    }

    [[nodiscard]] std::vector<double> values(const std::string& name) {
        const Entry e = entry(name);
        std::vector<std::uint8_t> raw(e.end - e.begin);
        file_.clear();
        file_.seekg(static_cast<std::streamoff>(data_ + e.begin));
        file_.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        if (!file_) { throw std::runtime_error("truncated tensor " + name); }
        std::vector<double> out(e.numel());
        const auto widen = [&]<class T>(T) {
            if (raw.size() != out.size() * sizeof(T)) { throw std::runtime_error("bad extent of " + name); }
            for (std::size_t i = 0; i < out.size(); ++i) {
                T v;
                std::memcpy(&v, raw.data() + i * sizeof(T), sizeof(T));
                out[i] = static_cast<double>(v);
            }
        };
        if (e.dtype == "F32") {
            widen(float{});
        } else if (e.dtype == "F64") {
            widen(double{});
        } else if (e.dtype == "I32") {
            widen(std::int32_t{});
        } else if (e.dtype == "BF16") {
            for (std::size_t i = 0; i < out.size(); ++i) {
                std::uint16_t half;
                std::memcpy(&half, raw.data() + 2 * i, 2);
                const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
                float v;
                std::memcpy(&v, &bits, 4);
                out[i] = v;
            }
        } else {
            throw std::runtime_error("unsupported fixture dtype " + e.dtype);
        }
        return out;
    }

private:
    std::ifstream file_;
    std::string header_;
    std::uint64_t data_ = 0;
};

// Largest error of rounding a value to BF16 (8 significant bits) when its magnitude may reach |x|.
inline double bf16_half_step(double x) {
    const double a = std::fabs(x);
    return a < 0x1p-126 ? 0x1p-134 : std::ldexp(1.0, std::ilogb(a) - 8);
}

} // namespace infernix::test
