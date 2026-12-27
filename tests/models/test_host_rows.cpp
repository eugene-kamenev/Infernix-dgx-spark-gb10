// A picture's rows wait in page-locked memory where the process may lock it, and fall back to
// ordinary pageable memory when page-locking is refused (IC-D342).
#include "models/host_rows.h"

#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() {
    int failures = 0;

    // Zero size is refused.
    bool zero_refused = false;
    try {
        const infernix::models::HostRows empty(0);
        (void)empty;
    } catch (const std::invalid_argument&) { zero_refused = true; }
    if (!zero_refused) {
        std::cerr << "FAIL: zero-byte HostRows was not refused\n";
        ++failures;
    }

    // Forced page-lock refusal falls back cleanly to writable ordinary memory.
    infernix::models::testing::set_host_rows_force_pageable(true);
    {
        constexpr std::size_t kBytes = 1ULL << 20;
        const infernix::models::HostRows rows(kBytes);
        if (rows.page_locked() || rows.data() == nullptr || rows.size() != kBytes) {
            std::cerr << "FAIL: refused page-lock did not fall back to ordinary memory\n";
            ++failures;
        } else {
            std::memset(rows.data(), 0x5A, kBytes);
            if (static_cast<const unsigned char*>(rows.data())[kBytes - 1] != 0x5A) {
                std::cerr << "FAIL: fallback pageable memory not writable\n";
                ++failures;
            }
        }
    }
    infernix::models::testing::set_host_rows_force_pageable(false);

    // Normal allocation succeeds (page-locked when a CUDA context allows it, or pageable fallback).
    {
        constexpr std::size_t kBytes = 4096;
        const infernix::models::HostRows rows(kBytes);
        if (rows.data() == nullptr || rows.size() != kBytes) {
            std::cerr << "FAIL: normal HostRows allocation returned null\n";
            ++failures;
        } else {
            std::memset(rows.data(), 0xA5, kBytes);
        }
    }

    if (failures == 0) { std::cout << "HostRows fallback checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
