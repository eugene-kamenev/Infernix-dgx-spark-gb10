#include "media/decode/decode.h"
#include "media/decode/resize.h"
#include "fixtures/media/jpeg.h"
#include "fixtures/media/video_extra.h"
#include "fixtures/media/video_png.h"

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Neroued/ninfer#20: this 300x200 yuvj420p JPEG selected an swscale SIMD path that overwrote a
// width-tight RGB24 destination. Keep the exact public reproducer so the test does not depend on
// an encoder or external files.
constexpr std::string_view issue_20_jpeg_base64 = R"jpeg(
/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAx
NDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIy
MjIyMjIyMjL/wAARCADIASwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUF
BAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVW
V1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi
4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAEC
AxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm
Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq
8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDFooor7E+RCiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooA7TQtC0290W3uLi23yvu3NvYZwxHY+1aP/AAjGj/8APn/5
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
z/nP/IyxH+Of/pTP0rAf7rS/wx/JBRRRXmnWFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABRRRQAUUUUAFFFFABXDeM/+QxD/
ANe6/wDoTV3NcN4z/wCQxD/17r/6E1fXcE/8jZf4ZHicQf7k/VHOUUUV+yHwoUUUUAFFFFABRRRQAUUUUAFFFFAHeeHdQsoNBto5
ry3jcbsq8oBHzHsTWr/aunf8/wDa/wDf5f8AGvLqK+HxfA+HxOIqV3Vac23surufQUeIatKlGmoLRJfceo/2rp3/AD/2v/f5f8aP
7V07/n/tf+/y/wCNeXUVz/8AEP8ADf8AP6X3I1/1lq/8+197PUf7V07/AJ/7X/v8v+NH9q6d/wA/9r/3+X/GvLqKP+If4b/n9L7k
H+stX/n2vvZ6j/aunf8AP/a/9/l/xo/tXTv+f+1/7/L/AI15dRR/xD/Df8/pfcg/1lq/8+197PUf7V07/n/tf+/y/wCNH9q6d/z/
ANr/AN/l/wAa8uoo/wCIf4b/AJ/S+5B/rLV/59r72eo/2rp3/P8A2v8A3+X/ABo/tXTv+f8Atf8Av8v+NeXUUf8AEP8ADf8AP6X3
IP8AWWr/AM+197PUf7V07/n/ALX/AL/L/jR/aunf8/8Aa/8Af5f8a8uoo/4h/hv+f0vuQf6y1f8An2vvZ6j/AGrp3/P/AGv/AH+X
/Gj+1dO/5/7X/v8AL/jXl1FH/EP8N/z+l9yD/WWr/wA+197PUf7V07/n/tf+/wAv+NH9q6d/z/2v/f5f8a8uoo/4h/hv+f0vuQf6
y1f+fa+9nqP9q6d/z/2v/f5f8aP7V07/AJ/7X/v8v+NeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1dO/wCf+1/7/L/jR/aunf8AP/a/
9/l/xry6ij/iH+G/5/S+5B/rLV/59r72eo/2rp3/AD/2v/f5f8aP7V07/n/tf+/y/wCNeXUUf8Q/w3/P6X3IP9Zav/Ptfez1H+1d
O/5/7X/v8v8AjXGeLbiG51WJ4Jo5VEABaNgwzubjisGivUyfhOjlmJWJhUcnZqzS6nHjs6qYuj7KUUgooor6w8YKKKKACiiigAoo
ooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAK
KKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKA
CiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiiigAooooAKKKKACiii
gD//2Q==
)jpeg";

std::vector<std::uint8_t> decode_base64(std::string_view encoded) {
    std::array<int, 256> values;
    values.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i) {
        values[static_cast<unsigned char>(alphabet[i])] = static_cast<int>(i);
    }

    std::vector<std::uint8_t> out;
    out.reserve(encoded.size() * 3 / 4);
    unsigned accumulator = 0;
    int bits             = 0;
    for (const unsigned char byte : encoded) {
        if (std::isspace(byte)) { continue; }
        if (byte == '=') { break; }
        const int value = values[byte];
        if (value < 0) { throw std::runtime_error("invalid base64 fixture"); }
        accumulator = (accumulator << 6U) | static_cast<unsigned>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>(accumulator >> bits));
            accumulator &= (1U << bits) - 1U;
        }
    }
    return out;
}

void expect_pixel(const infernix::media::decode::Image& image, int x, int y,
                  std::array<int, 3> expected, int tolerance) {
    const std::size_t offset = (static_cast<std::size_t>(y) * image.width + x) * 3;
    for (int channel = 0; channel < 3; ++channel) {
        const int actual = image.rgb[offset + static_cast<std::size_t>(channel)];
        if (actual < expected[static_cast<std::size_t>(channel)] - tolerance ||
            actual > expected[static_cast<std::size_t>(channel)] + tolerance) {
            throw std::runtime_error("decoded JPEG pixel mismatch");
        }
    }
}

void test_issue_20_unaligned_jpeg() {
    const std::vector<std::uint8_t> encoded     = decode_base64(issue_20_jpeg_base64);
    const infernix::media::decode::ImageInfo info = infernix::media::decode::inspect_image(encoded, {});
    const infernix::media::decode::Image image    = infernix::media::decode::decode_image(encoded, {});
    if (info.width != image.width || info.height != image.height || image.width != 300 ||
        image.height != 200 || image.rgb.size() != 300U * 200U * 3U) {
        throw std::runtime_error("decoded JPEG dimensions mismatch");
    }

    constexpr std::array<int, 3> blue   = {29, 120, 199};
    constexpr std::array<int, 3> yellow = {255, 200, 1};
    expect_pixel(image, 0, 0, blue, 3);
    expect_pixel(image, 299, 0, blue, 3);
    expect_pixel(image, 0, 199, blue, 3);
    expect_pixel(image, 299, 199, blue, 3);
    expect_pixel(image, 150, 100, yellow, 4);

    const infernix::media::decode::VideoInfo video_info =
        infernix::media::decode::inspect_video(encoded, {}, 2.0, 4, 16);
    const infernix::media::decode::Video video =
        infernix::media::decode::decode_video(encoded, {}, 2.0, 4, 16);
    if (video_info.width != video.width || video_info.height != video.height ||
        video_info.sampled_frames != static_cast<int>(video.frames.size()) ||
        video_info.indices != video.indices) {
        throw std::runtime_error("inspected video geometry differs from decoded video");
    }
}

// Pillow's pixels (libjpeg islow IDCT, fancy upsampling): every fixture byte-exact, through both
// the probe and the decoder.
void expect_image(std::span<const std::uint8_t> encoded, int width, int height,
                  std::span<const std::uint8_t> expected, std::string_view name) {
    const auto info  = infernix::media::decode::inspect_image(encoded, {});
    const auto image = infernix::media::decode::decode_image(encoded, {});
    if (info.width != width || info.height != height || image.width != width ||
        image.height != height || image.rgb.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + ": JPEG geometry mismatch");
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (image.rgb[i] != expected[i]) {
            throw std::runtime_error(std::string(name) + ": JPEG RGB mismatch at byte " +
                                     std::to_string(i));
        }
    }
}

void test_jpeg_references() {
    for (const auto& fixture : jpeg_fixtures::cases) {
        const auto encoded  = decode_base64(fixture.encoded);
        const auto expected = decode_base64(fixture.rgb);
        expect_image(encoded, fixture.width, fixture.height, expected, fixture.name);
    }
}

// EXIF orientations 1..8 against ImageOps.exif_transpose().
void test_jpeg_orientation() {
    const auto& fixture = jpeg_fixtures::cases[2];
    const auto encoded  = decode_base64(fixture.encoded);
    for (int orientation = 1; orientation <= 8; ++orientation) {
        // EXIF IFD0 with one SHORT Orientation entry, little endian.
        std::array<std::uint8_t, 36> exif = {
            0xff, 0xe1, 0x00, 0x22, 'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42, 0, 8, 0, 0, 0,
            1,    0,    0x12, 0x01, 3,   0,   1,   0,   0, 0, 1,   0,   0,  0, 0, 0, 0, 0};
        exif[28]      = static_cast<std::uint8_t>(orientation);
        auto oriented = encoded;
        oriented.insert(oriented.begin() + 2, exif.begin(), exif.end());
        const auto expected = decode_base64(jpeg_fixtures::orientation_rgb[orientation - 1]);
        const bool swap     = orientation >= 5;
        expect_image(oriented, swap ? fixture.height : fixture.width,
                     swap ? fixture.width : fixture.height, expected,
                     "EXIF orientation " + std::to_string(orientation));
    }
}

// FFmpeg (the video path) interpolates chroma to every column, so the last column of an odd-width
// 4:2:0 frame keeps its colour.
void test_ffmpeg_odd_width() {
    const auto& fixture = jpeg_fixtures::cases[0];
    const auto encoded  = decode_base64(fixture.encoded);
    const auto video    = infernix::media::decode::decode_video(encoded, {}, 2.0, 1, 1);
    if (video.frames.size() != 1 || video.width != fixture.width ||
        video.height != fixture.height) {
        throw std::runtime_error("odd-width JPEG video geometry mismatch");
    }
    for (int y = 0; y < fixture.height; ++y) {
        expect_pixel(video.frames[0], fixture.width - 1, y, {29, 120, 199}, 3);
    }
}

void expect_error(std::span<const std::uint8_t> encoded,
                  const infernix::media::decode::Policy& policy,
                  infernix::media::decode::ErrorKind kind) {
    for (const bool inspect : {false, true}) {
        try {
            if (inspect) {
                (void)infernix::media::decode::inspect_image(encoded, policy);
            } else {
                (void)infernix::media::decode::decode_image(encoded, policy);
            }
        } catch (const infernix::media::decode::Error& error) {
            if (error.kind() == kind) { continue; }
            throw std::runtime_error("incorrect media error category");
        }
        throw std::runtime_error("invalid or over-budget JPEG was accepted");
    }
}

// Truncation (Pillow rejects it; libjpeg alone would pad the image), budgets, and cancellation
// through the checkpoint, after which the decoder is still usable.
void test_jpeg_errors() {
    using namespace infernix::media::decode;
    const auto& fixture = jpeg_fixtures::cases[0];
    const auto encoded  = decode_base64(fixture.encoded);
    expect_error(std::span(encoded).first(encoded.size() - 2), {}, ErrorKind::InvalidInput);
    expect_error(std::span(encoded).first(encoded.size() - 16), {}, ErrorKind::InvalidInput);
    expect_error(std::span(encoded).first(8), {}, ErrorKind::InvalidInput);
    expect_error(encoded, {.max_bytes = encoded.size() - 1}, ErrorKind::BudgetExceeded);
    expect_error(
        encoded,
        {.max_decoded_pixels = static_cast<std::uint64_t>(fixture.width) * fixture.height - 1},
        ErrorKind::BudgetExceeded);

    struct Cancelled {};

    for (const bool inspect : {false, true}) {
        int checkpoints = 0;
        Policy policy{.checkpoint = [&] {
            if (++checkpoints == 3) { throw Cancelled{}; }
        }};
        try {
            if (inspect) {
                (void)inspect_image(encoded, policy);
            } else {
                (void)decode_image(encoded, policy);
            }
            throw std::runtime_error("JPEG cancellation was ignored");
        } catch (const Cancelled&) {}
    }
    expect_image(encoded, fixture.width, fixture.height, decode_base64(fixture.rgb), fixture.name);
}

// FFmpeg's swscaler reports the yuvj420p input of every JPEG-coded video frame. With a handler
// installed the line reaches it whole, without FFmpeg's "[name @ address]" prefix or line break,
// instead of stderr; clearing the handler hands back the one installed.
void test_library_log_routing() {
    namespace decode = infernix::media::decode;

    struct CapturedLine {
        decode::LibraryLogSeverity severity;
        std::string source;
        std::string message;
    };

    std::vector<CapturedLine> lines;
    const decode::LibraryLogHandler previous =
        decode::set_library_log_handler([&](const decode::LibraryLogLine& line) {
            lines.push_back({line.severity, std::string(line.source), std::string(line.message)});
        });
    if (previous) {
        throw std::runtime_error("an FFmpeg log handler was installed before the test");
    }
    try {
        // JPEG images decode through libjpeg; the same bytes as a video go through FFmpeg.
        (void)decode::decode_video(decode_base64(issue_20_jpeg_base64), {}, 2.0, 1, 1);
    } catch (...) {
        (void)decode::set_library_log_handler({});
        throw;
    }
    if (!decode::set_library_log_handler({})) {
        throw std::runtime_error(
            "clearing the FFmpeg log handler did not return the installed one");
    }

    bool deprecated_format = false;
    for (const CapturedLine& line : lines) {
        if (line.message.empty() || line.message.find_first_of("\r\n") != std::string::npos ||
            line.message.front() == '[') {
            throw std::runtime_error("FFmpeg log line is not one bare line: " + line.message);
        }
        deprecated_format =
            deprecated_format ||
            (line.severity == decode::LibraryLogSeverity::Warning && line.source == "swscaler" &&
             line.message == "deprecated pixel format used, make sure you did set range "
                             "correctly");
    }
    if (!deprecated_format) {
        throw std::runtime_error(
            "the swscaler deprecated-format warning did not reach the handler");
    }
}


// Candidates RX-81: 32x32 FFV1 Matroska, five pictures at 2 fps with a 3.5 s PCM track (ffmpeg testsrc and
// anullsrc, bitexact), so the container outlasts its video: a 2 fps plan of seven indices (0-6) whose last two the
// decoder never reaches. The scan keeps five, and both paths return those five indices, not the seven planned.
constexpr std::string_view short_video_long_audio_base64 = R"mkv(
GkXfo6NChoEBQveBAULygQRC84EIQoKIbWF0cm9za2FCh4EEQoWBAhhTgGcBAAAAAAAb5RFNm3TAv4SqYZRETbuLU6uEFUmpZlOs
gaFNu4tTq4QWVK5rU6yBzE27jFOrhBJUw2dTrIIBrk27jFOrhBxTu2tTrIIbyewBAAAAAAAAUwAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAFUmpZqa/hCMXE+Eq
17GDD0JATYCETGF2ZldBhExhdmZEiYhAq1gAAAAAABZUrmtA3L+EzKtz2q4BAAAAAAAAgNeBAXPFiAAAAAAAAAABnIEAIrWcg3Vu
ZIiBAIaGVl9GRlYxg4EBI+ODhB3NZQDglLCBILqBIJqBAlWwiFWxgQBVuYECVe6BAOwBAAAAAAAAAgAAY6KqVhnoM+w9/PJqwG9D
uU1uAmZ0y1KluUIFAQ6oKQpHtr6iP+JyOgy4sgOJrgEAAAAAAABE14ECc8WIAAAAAAAAAAKcgQAitZyDdW5kiIEAho1BX1BDTS9J
TlQvTElUg4EC4ZGfgQG1iECPQAAAAAAAYmSBCFXugQASVMNnQIu/hKGWvElzc7JjwItjxYgAAAAAAAAAAWfIoUWjiERVUkFUSU9O
RIeTMDA6MDA6MDIuNTAwMDAwMDAwAHNzzWPAi2PFiAAAAAAAAAACZ8iYRaOHRU5DT0RFUkSHi0xhdmMgcGNtX3U4Z8ihRaOIRFVS
QVRJT05Eh5MwMDowMDowMy41MDAwMDAwMDAAH0O2dVmEv4TiUe3+54EAo0KYgQAAgPwVgPAADjKAAOsYxAenOYAD6ev3K8fqv5x4
AHz/QADznKW4LK74AHy+MEkxglJcAB6AAHXD1/7Z+yB9rpV9QYeD1tVAAHpD6XmP0AA6f4QAHxkH8F+pEweBzwO8FeB8AABfAIWt
M+493oAAAcZQAB1jGID05zAJylleAB8/wAD6Uf8MMMsMMAAHywAHpCEAAOv0lYycKMnB8VQAD5W5cAAHnAAB6yB8IHGsh8AAekH1
RWMAB5gEPX37yAPwAHz9oAHyAfPzn7H189+P/8AAAGYAcqUYh5wck4AD4yAAOsoAA6xjEAjGMQAH0+v9K8f/H648AD58n/19f/4A
HyAA+Mn4F6AAEoAEUAAEoAAlAB4DgADVVJwAEayuqGtAAFU+Y2ABYAB8pAABUCTCvMYH8Pl8AAqgAZJjPQACoAA919jAAGcjjjkr
J5PSVk5/6316++t///9f/////////4ABzAAEp5YAAQgABLACIAAuSQABG5YLQACqAAVT4AAqgAFUBpgAfOZJDjgAHykUIAHx3AAC
mAAWag8fDgAHxllliYAB6APYNHxukbp0GXDIUsAAANkAbOzGVBC/PQAFxlAAHWMYgEYxiA50leAB8/gAH0o+oYYZYYYAAPlz8///
PH18GZgACUAHAAEh6bQT0bIAAW1gcACuAf4RgAFU+Y2ABZIIPwJMK8xgfY+XwACoABdGM9AAKoADyYF4AAZAAfKOOOSsvJ6SsnP/
W++vn1v///r7/////////wABKAAJQABKCIAAlkAAOqwADcgc7aAQAD5gAFUAAqnwABVAAKoDQAD5xySHHAH+RQgAfHcAAKYABVAl
Cyjg/I440AAPOwyB3H0kgXNBYAD5WgkDh4AAANYAwBW7X6NEBIIAAICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAo0JPgQH0AHyVgPHqUpAPTnMBytan49fSGMYxjEfSvtGMaxjAAD5foB7WtNwv91+/jCrjCtXe4+wu/uz0
oft6q8o4+H160fsfp8x6vv+EPqj/BHxSMXhfhfhPhPAAAFUADU7oiT3egD1DDCEMMMI+jjjCOFhYRAxxxxxxxAAfD8H/R/yyy0yy
SAAe7fsEEMg/z41xxng+XvxbeD4gAIKH8IGjsnsPsT1VY34EHrr7ZB8D59r7D2/OfQenz3y//wAAWgCFCXdKnByTh8QcN9nOYDla
1AKyjE+31+JZZJJJJB8se6SOOeOOMAD3+H/+H+L4vi8AD4APFfgfY8AAlAJ2+4JgBDmgIAAjVmhEHuX2N1LLLP2fL64ysRwJwQ9g
XjwAC5MbAAAVEjjtK6ZLn33H4qqzP//jfjVVbP//jfEqq2f//E+JVVwAHiW4A4CUGCPwABdAABvXAVcw4ARbS46mmmmAA+UjnDw0
MAexYvwAGYBw6X3HHGAB8JKAz9Afx+T2up8NLRhpNwAAwQAXWiN4EL89H3OUgCUIQAfnOYDXQiOKKKKKIAD4fB8V9JZZaZZZQAPd
w////Pfj4GFFRRdhVQCAAHVRMCgAFtMUVoPsxr7qBgYGgzhjYGFeOBOD4Li0dgAZdnZAACrDH3S2ZIsVZ9wn5/n//4P4P+///B+D
/v//wfg/8AA67tgOOp5oAAdJQHWQYA8mBAPBA6gwYMEAD50ssOG+AAKo9Q4XgAGYOzhdAAK4YjAAfahi4+TDQeHi8qgvNFR92iYc
eAAAuwA82Wuwo0I6gQPoAHyVgPHilKAN3vcBjOcny9e6OOOc5zHur4TnO8pSAA+H6Ad5zjcR/dfj4xDxiGru8e4W+uzsovtrV1Sy
8vXrR9S+lzHa9f4Q96X8EelMyeJ+J+I+I8AAAFUAe3baUj3egDxDDCEMMMI+jjjCOLi4pAx55555pgAPZ+D/o/5Mmm2migAD1b6g
gikH9Vx3GjPB9e+lt4PKAAgo3wgafJ4j3H9Vcb6CD118sg8x6e18B5fnPcPD572f/4AAAFsAOrbkdJwck4eUPDvMIQAIRjEAjGMT
3/XwmmlllllHqx5pZZaZaUAA93i//i/i/E+TwAPcA6V+AuAObVu2btv2GYpx88dA8k88887gAAqgAZJhXltlY2BhDRGE++2G3DJG
AAFgACowrzHfJ8/uNV8/r5/jVfP6+f41fl/8vx/wALrfdaMoQBq+bKRFhQYB5qKJ56gQAPfHjxwZMmjAAKiuqAaFricEbjoB+m20
Zn0PM/Pe2fw4psOLeAAAtADnpsVSEL89LzWtQCkoxAenOYDXRtVVVVNNIAHp+Dzo7q66766qgAPRx////Pfb4CDpItrOkB/zTEAA
UYsIAAKQEbDhwoUL6AAVAACourS2ys7Iuh72U9FIu26IAAJgAXJlYl+fJ8/4v/P18/i/5+vv4v+//fxP4AD2onnHMIBANwAD1gpn
nkCQixYkSSBAA9MWL0wqikD0QAAqqCcBnPuJKA6AfKdKOJx6mFC+i5hOaJj4tERzwAAAsgDcj4Jto0QEggQAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICjQjqBBdwAfJWA8dsYwAvrWgFt72ez16JZZZZZaj0V6q1rilKA
Ae79AOd71uL/vfb4xfxi3u5x3hb67OTP7a1cU8/P160fE/pcxyvH+EPTP+CPLQzeL+L+K+K8AABUAGcAA3s93oA7QwwhDBBAP4oo
gij4+OQMuXLrrqqAA9H4P+j/mzZtG2ywADzb4ggjkH8qo/Cm8H174W/B2QAEGT8IGnydY8yvVXG+Ag9e92Qdo8Pa9Q7vznoHZ895
v/8AAFoAdD+bbZwck57ouL9ZzmAThCAD85yPD9eKeeeeeecdzHYnntq1rAAezx//x/x/jfG8B3Hh/gJYaNV8lVAIPjhsCQABqIwA
ANA61NOzIvrgABVE0arSw0s9uDrLbM6nPVsQ7rMss///B9/B//g4/wf/4OL8P/8OL4AEzqkZ7rQGYAB0gwQCAAIkgEAdiqoGyuIA
/VdUWPPAIlpZFwAPZLLTJVVAO0SOAAFWcz4HOfozdR05KMOPGAAAsQARsie8EL89LvWtQCspSAdpSgDPRltttttlgAHm+Dzo7r77
877rgAPJz////PfT4HJRRw2yszEEnOAACUAOmIZQRscfjIxMAABUroZy8uMrHbxAkWBecAAfKSTDPYxEO15ZZ5//j9H8f/8fE+P/
+eJ8//54ngALOaQu30zAAL4AAkA1lCWYAADQJSOoOjQhAPgABUUE5cPNsQCRMWmgAHljjjgoABTTq4DxDuD6Jx4mPH8Pdg+aNj2t
GxzwAAC3ADiBJQOjQkmBB9AAfJWA8dNa0ArzewFO94eb14p555555x4q8k881U1rAAez9AN+c5uO/ufT4x3xjnu3xzhb67NzT7a1
bVNPT160e1Ppcxuu3+EPHT+CO7U0eP+P+O+O8AAAVQBMvXQ+Pd6AOkMMIQwQQBBDDCEMnJySBnz58+fOuAA8n4P+j/o0aNWjQoAN
u9oIJJB/KqfhTeD697Lfg5oAH+Z8IGnyco7zfVXG9gg9c9WQc47Pa8g6vzniHR894P/8AABaAEQp536cHJOeqPj/GtKAFJSkA7Sl
DpfXUtttttttHOxyrbLMLLLAAPN5P/5P5PyPkeA6js/wPRoyGblgIBNQKKJs6sLOAcgwW1loZlk+fDIxdoONhhI3cAAqgAPdgXmE
esbCwf//f///w//+D///8P//g///+H//wf//+A/n2bAn2ggEJwAAJFmj9lgkAB86mmJkut4ADOSJNMBzcMMAAPPUc9kR5wHo2NAA
CrWZ7DXOz7VP0458OPGAAAC1AM8UqQgQvz0uV73AL1rUBq1rAL9I06dPPPLIADwfB30dVWrVs1amgAHe4////PfD4GNIPrCH0RN8
F2xwi9ABjECRPGNhYF5ZPR6Y17tXr164B3V60fuV0AAVAAHoxrzHxMbCwVVqrViSSSS/nVaq1YSSSSS+dVqrVgpJJJL51WqtWCl/
/+ATyxwGG8UIAB1UgcQgAEbjidLK9aPHpgwAO6srDKtWrVQBza66gAeGw7assUAPaQjA5Bx2uXJ8/sHzSt9LSs1UAADBABVRyPWj
RASCCACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgKNBsIIMAICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA
gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgBxTu2uXv4TUOXjXu4+zgQC3iveBAfGCAj/wgQk=)mkv";

// A processor's size for the frames (VideoFit): they come resized, as resizing them afterwards gives them, and the pixel limit
// counts them so. A clip that ends before its planned frames, or whose count was an estimate, has the size of the frames kept.
void test_video_fit() {
    namespace md    = infernix::media::decode;
    const auto fail = [](const std::string& what) { throw std::runtime_error("video fit: " + what); };
    const auto same = [&](const std::string& what, const std::vector<std::uint8_t>& clip, double fps, int least, int most, auto&& size) {
        const md::Video plain = md::decode_video(clip, {}, fps, least, most);
        int asked             = 0;
        const md::VideoFit fit{.size   = [&](int frames, const md::ImageInfo& first) { asked = frames; return size(frames, first); },
                               .resize = [](md::Image& frame, const md::ImageInfo& to) {
                                   if (frame.width != to.width || frame.height != to.height) { frame = md::resize_bicubic(frame, to.width, to.height, {}); }
                               }};
        const int kept            = static_cast<int>(plain.frames.size());
        const md::ImageInfo wants = size(kept, {plain.width, plain.height});
        const md::Video fitted    = md::decode_video(clip, {}, fps, least, most, &fit);
        if (asked != kept) { fail(what + ": the size was taken for " + std::to_string(asked) + " frames, not " + std::to_string(kept)); }
        if (fitted.frames.size() != plain.frames.size() || fitted.indices != plain.indices || fitted.timestamps != plain.timestamps ||
            fitted.width != plain.width || fitted.height != plain.height) {
            fail(what + ": other frames than without it");
        }
        for (std::size_t i = 0; i < fitted.frames.size(); ++i) {
            const md::Image after = md::resize_bicubic(plain.frames[i], wants.width, wants.height, {});
            if (fitted.frames[i].width != wants.width || fitted.frames[i].height != wants.height || fitted.frames[i].rgb != after.rgb) {
                fail(what + ": frame " + std::to_string(i) + " is not the resized one");
            }
        }
        // The limit holds the kept pixels, or the source's where a fit made a frame larger, for the decode and the probe.
        std::uint64_t pixels = 0;
        for (const md::Image& frame : plain.frames) {
            pixels += static_cast<std::uint64_t>(std::min(frame.width * frame.height, wants.width * wants.height));
        }
        const md::VideoFit probe{.size = size, .resize = {}};
        for (const bool enough : {true, false}) {
            md::Policy policy;
            policy.max_decoded_video_pixels = enough ? pixels : pixels - 1;
            for (const bool decode : {true, false}) {
                bool taken = true;
                try {
                    if (decode) {
                        (void)md::decode_video(clip, policy, fps, least, most, &fit);
                    } else if (md::inspect_video(clip, policy, fps, least, most, &probe).sampled_frames != kept) {
                        fail(what + ": the probe counts other frames");
                    }
                } catch (const md::Error& error) {
                    if (error.kind() != md::ErrorKind::BudgetExceeded) { throw; }
                    taken = false;
                }
                if (taken != enough) { fail(what + (enough ? ": refused at its own size" : ": one pixel too many was taken")); }
            }
        }
    };
    const auto fixed     = [](int, const md::ImageInfo&) { return md::ImageInfo{8, 8}; };
    const auto by_number = [](int frames, const md::ImageInfo& first) { return md::ImageInfo{first.width / 2, 4 * frames}; };
    const auto larger    = [](int, const md::ImageInfo& first) { return md::ImageInfo{first.width + 8, first.height + 6}; };
    same("mixed resolutions", decode_base64(video_extra_fixtures::mixed_resolution_mp4), 1.0, 2, 2, fixed);
    same("a size above the source's", decode_base64(short_video_long_audio_base64), 2.0, 2, 768, larger);
    same("five of seven planned frames", decode_base64(short_video_long_audio_base64), 2.0, 2, 768, by_number);
    same("an estimated count", decode_base64(video_png_fixtures::vfr_mkv), 2.0, 4, 768, by_number);
    // A size the estimate's many frames cannot have and the real ones can: only the real count is judged.
    same("a size refused for the estimate", decode_base64(video_png_fixtures::vfr_mkv), 2.0, 4, 768, [](int frames, const md::ImageInfo&) {
        if (frames > 5) { throw std::invalid_argument("too many frames for any size"); }
        return md::ImageInfo{8, 8};
    });
}

} // namespace

int main() {
    try {
        test_issue_20_unaligned_jpeg();
        test_jpeg_references();
        test_jpeg_orientation();
        test_ffmpeg_odd_width();
        test_jpeg_errors();
        test_library_log_routing();
        test_video_fit();
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
