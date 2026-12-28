#pragma once

// Reads one tensor at a time from a safetensors file.

#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::test::latent {

class SafeTensors { // reads one tensor at a time
public:
    explicit SafeTensors(const std::string& path) : file_(path, std::ios::binary), path_(path) {
        std::uint64_t n = 0;
        if (!file_.read(reinterpret_cast<char*>(&n), 8)) { throw std::runtime_error("cannot read " + path); }
        std::string text(n, '\0');
        file_.read(text.data(), static_cast<std::streamsize>(n));
        header_ = nlohmann::json::parse(text);
        base_   = 8 + n;
    }
    template <class T> std::vector<T> get(const std::string& name) {
        if (!header_.contains(name)) { throw std::runtime_error(path_ + " has no " + name); }
        const auto& range     = header_[name]["data_offsets"];
        const std::size_t a   = range[0], b = range[1];
        std::vector<T> v((b - a) / sizeof(T));
        file_.seekg(static_cast<std::streamoff>(base_ + a));
        if (!file_.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(b - a))) { throw std::runtime_error("short read: " + name); }
        return v;
    }

private:
    std::ifstream file_;
    std::string path_;
    nlohmann::json header_;
    std::size_t base_ = 0;
};

} // namespace infernix::test::latent
