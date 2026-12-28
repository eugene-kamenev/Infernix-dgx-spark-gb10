#include "models/hy4_flash/frontend/python_json.h"

#include <nlohmann/json.hpp>

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace infernix::models::hy4_flash::frontend {
namespace {

constexpr std::size_t kMaximumDepth = 512;

// repr(float): the shortest round-trip digits, in exponent form below 1e-4 and from 1e16.
std::string python_float(double value) {
    if (std::isinf(value)) { return value < 0 ? "-Infinity" : "Infinity"; }
    std::array<char, 64> buffer{};
    const auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::scientific);
    const std::string_view scientific(buffer.data(), static_cast<std::size_t>(end.ptr - buffer.data()));
    const std::size_t e = scientific.find('e');
    int exponent        = 0;
    const char* digits  = scientific.data() + e + 1;
    if (*digits == '+') { ++digits; }
    std::from_chars(digits, scientific.data() + scientific.size(), exponent);
    if (value != 0.0 && (exponent < -4 || exponent >= 16)) { return std::string(scientific); }
    const auto fixed = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value, std::chars_format::fixed);
    std::string out(buffer.data(), fixed.ptr);
    if (out.find('.') == std::string::npos) { out += ".0"; }
    return out;
}

// Builds the tree from nlohmann's SAX events, which hand a number too large for 64 bits over with
// its own spelling.
class Builder final : public nlohmann::json_sax<nlohmann::json> {
public:
    PythonJson root;

    bool null() override { return put({}); }
    bool boolean(bool value) override {
        PythonJson v{.kind = PythonJson::Kind::Boolean};
        v.boolean = value;
        return put(std::move(v));
    }
    bool number_integer(number_integer_t value) override { return integer(std::to_string(value)); }
    bool number_unsigned(number_unsigned_t value) override { return integer(std::to_string(value)); }
    bool number_float(number_float_t value, const string_t& spelling) override {
        if (spelling.find_first_of(".eE") == std::string::npos) { return integer(spelling); }
        PythonJson v{.kind = PythonJson::Kind::Float};
        v.text = python_float(value);
        return put(std::move(v));
    }
    bool string(string_t& value) override {
        PythonJson v{.kind = PythonJson::Kind::String};
        v.text = std::move(value);
        return put(std::move(v));
    }
    bool binary(binary_t&) override { return false; }
    bool start_object(std::size_t) override { return open(PythonJson::Kind::Object); }
    bool start_array(std::size_t) override { return open(PythonJson::Kind::Array); }
    bool key(string_t& value) override {
        stack_.back().key = std::move(value);
        return true;
    }
    bool end_object() override { return close(); }
    bool end_array() override { return close(); }
    bool parse_error(std::size_t position, const std::string&, const nlohmann::detail::exception& error) override {
        // 406: a float beyond double, which Python reads as infinity. Reported, not guessed.
        throw std::invalid_argument(error.id == 406 ? "a number is out of range"
                                                    : "invalid JSON at byte " + std::to_string(position));
    }

private:
    struct Frame {
        PythonJson value;
        std::string key;
        std::unordered_map<std::string, std::size_t> positions;
    };
    std::vector<Frame> stack_;

    bool integer(std::string digits) {
        PythonJson v{.kind = PythonJson::Kind::Integer};
        v.text = std::move(digits);
        return put(std::move(v));
    }
    bool open(PythonJson::Kind kind) {
        if (stack_.size() >= kMaximumDepth) { throw std::invalid_argument("JSON is nested too deeply"); }
        stack_.push_back({.value = {.kind = kind}});
        return true;
    }
    bool close() {
        PythonJson value = std::move(stack_.back().value);
        stack_.pop_back();
        return put(std::move(value));
    }
    bool put(PythonJson value) {
        if (stack_.empty()) {
            root = std::move(value);
            return true;
        }
        Frame& frame = stack_.back();
        if (frame.value.kind == PythonJson::Kind::Array) {
            frame.value.items.push_back(std::move(value));
            return true;
        }
        const auto [position, added] = frame.positions.try_emplace(frame.key, frame.value.members.size());
        if (added) {
            frame.value.members.emplace_back(std::move(frame.key), std::move(value));
        } else {
            frame.value.members[position->second].second = std::move(value);
        }
        return true;
    }
};

void dump_string(std::string& out, std::string_view text) {
    out += '"';
    for (const char byte : text) {
        switch (byte) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        default:
            if (static_cast<unsigned char>(byte) < 0x20) {
                constexpr std::string_view hex = "0123456789abcdef";
                out += "\\u00";
                out += hex[static_cast<unsigned char>(byte) >> 4];
                out += hex[static_cast<unsigned char>(byte) & 15];
            } else {
                out += byte;
            }
        }
    }
    out += '"';
}

} // namespace

const PythonJson* PythonJson::find(std::string_view key) const noexcept {
    for (const auto& [name, value] : members) {
        if (name == key) { return &value; }
    }
    return nullptr;
}

bool PythonJson::truthy() const noexcept {
    switch (kind) {
    case Kind::Null: return false;
    case Kind::Boolean: return boolean;
    case Kind::Integer: return text != "0";
    case Kind::Float: return text != "0.0" && text != "-0.0";
    case Kind::String: return !text.empty();
    case Kind::Array: return !items.empty();
    case Kind::Object: return !members.empty();
    }
    return false;
}

void PythonJson::dump(std::string& out) const {
    switch (kind) {
    case Kind::Null: out += "null"; return;
    case Kind::Boolean: out += boolean ? "true" : "false"; return;
    case Kind::Integer:
    case Kind::Float: out += text; return;
    case Kind::String: dump_string(out, text); return;
    case Kind::Array:
        out += '[';
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (i != 0) { out += ", "; }
            items[i].dump(out);
        }
        out += ']';
        return;
    case Kind::Object:
        out += '{';
        for (std::size_t i = 0; i < members.size(); ++i) {
            if (i != 0) { out += ", "; }
            dump_string(out, members[i].first);
            out += ": ";
            members[i].second.dump(out);
        }
        out += '}';
        return;
    }
}

PythonJson parse_python_json(std::string_view text) {
    Builder builder;
    if (!nlohmann::json::sax_parse(text, &builder)) { throw std::invalid_argument("invalid JSON"); }
    return std::move(builder.root);
}

} // namespace infernix::models::hy4_flash::frontend
